//! Headless morphology assay. Marching tetrahedra over the union of tapered
//! links yields shared vertices by lattice-edge identity, including cell diagonals.
use crate::development::Graph;
use std::collections::BTreeMap;
#[derive(Default, Debug)]
pub struct Hull {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
}
fn distance(p: [f64; 3], g: &Graph) -> f64 {
    g.nodes
        .iter()
        .map(|n| {
            let a = n.parent.map(|i| &g.nodes[i as usize]).unwrap_or(n);
            let delta = std::array::from_fn::<_, 3, _>(|d| n.rest[d] - a.rest[d]);
            let offset = std::array::from_fn::<_, 3, _>(|d| p[d] - a.rest[d]);
            let axis2 = delta.iter().map(|x| x * x).sum::<f64>();
            let t = if axis2 == 0. {
                0.
            } else {
                (offset.iter().zip(delta).map(|(x, y)| x * y).sum::<f64>() / axis2).clamp(0., 1.)
            };
            let d2 = offset
                .iter()
                .zip(delta)
                .map(|(x, y)| (x - t * y).powi(2))
                .sum::<f64>();
            libm::sqrt(d2) - (a.radius_m * (1. - t) + n.radius_m * t)
        })
        .fold(f64::INFINITY, f64::min)
}
pub fn triangulate(g: &Graph, res: usize) -> Result<Hull, &'static str> {
    if !(8..=96).contains(&res) || g.nodes.is_empty() {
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
    let h = (0..3).map(|d| high[d] - low[d]).fold(0., f64::max) / (res - 4) as f64;
    let at = |i: usize| {
        let ijk = [i % res, (i / res) % res, i / (res * res)];
        std::array::from_fn(|d| low[d] + (ijk[d] as f64 - 1.793) * h)
    };
    let field = (0..res * res * res)
        .map(|i| distance(at(i), g))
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
                if cube.iter().all(|i| field[*i] < 0.) || cube.iter().all(|i| field[*i] >= 0.) {
                    continue;
                }
                for tet in split {
                    let v = tet.map(|c| cube[c]);
                    let mut inside = [0; 4];
                    let mut outside = [0; 4];
                    let (mut ni, mut no) = (0, 0);
                    for i in v {
                        if field[i] < 0. {
                            inside[ni] = i;
                            ni += 1
                        } else {
                            outside[no] = i;
                            no += 1
                        }
                    }
                    let mut edge = |a: usize, b: usize| {
                        let (a, b) = (a.min(b), a.max(b));
                        *cache.entry((a, b)).or_insert_with(|| {
                            let t = field[a] / (field[a] - field[b]);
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
                    // A negative corner lies strictly inside the linear tetrahedral
                    // isosurface. Direct each face away from this point.
                    for tri in &mut hull.triangles[first..] {
                        let [a, b, c] = tri.map(|i| hull.vertices[i]);
                        let interior = at(inside[0]);
                        let u = std::array::from_fn::<_, 3, _>(|d| b[d] - a[d]);
                        let v = std::array::from_fn::<_, 3, _>(|d| c[d] - a[d]);
                        let normal = [
                            u[1] * v[2] - u[2] * v[1],
                            u[2] * v[0] - u[0] * v[2],
                            u[0] * v[1] - u[1] * v[0],
                        ];
                        if (0..3)
                            .map(|d| normal[d] * (interior[d] - a[d]))
                            .sum::<f64>()
                            > 0.
                        {
                            tri.swap(1, 2);
                        }
                    }
                }
            }
        }
    }
    Ok(hull)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::{basal, develop};
    #[test]
    fn radial_and_bilateral_hulls_have_one_closed_surface() {
        for order in [-5000, 14500] {
            let mut genome = basal(false);
            genome.loci[0].weights[6] = 5500;
            genome.loci[0].weights[7] = order;
            let h = triangulate(&develop(&genome, 1., 0.), 34).unwrap();
            assert!(h.vertices.len() > 500);
            let mut incidences = BTreeMap::new();
            let mut adj = vec![Vec::new(); h.vertices.len()];
            for t in h.triangles {
                for k in 0..3 {
                    let a = t[k];
                    let b = t[(k + 1) % 3];
                    let (i, j) = (a.min(b), a.max(b));
                    let count = incidences.entry((i, j)).or_insert((0u8, 0i32));
                    count.0 += 1;
                    count.1 += if a < b { 1 } else { -1 };
                    adj[a].push(b);
                    adj[b].push(a);
                }
            }
            assert!(incidences.values().all(|(n, w)| *n == 2 && *w == 0));
            let mut seen = vec![false; adj.len()];
            let mut stack = vec![0];
            while let Some(a) = stack.pop() {
                if std::mem::replace(&mut seen[a], true) {
                    continue;
                }
                stack.extend(&adj[a]);
            }
            assert!(seen.iter().all(|s| *s));
        }
    }
}
