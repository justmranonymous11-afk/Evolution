//! Frequency-16 icosphere. The finite volumes use one third of each adjacent
//! spherical triangle's area. Geometry is immutable and shared by all worlds.
use std::collections::BTreeMap;
use std::sync::OnceLock;
pub const CELLS: usize = 2562;
pub const RADIUS: f64 = 80.;
pub type V = [f64; 3];
pub fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V, k: f64) -> V {
    [a[0] * k, a[1] * k, a[2] * k]
}
pub fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn unit(a: V) -> V {
    scale(a, 1. / libm::sqrt(dot(a, a)))
}
pub fn rotate(p: V, axis: V, angle: f64) -> V {
    let c = libm::cos(angle);
    let s = libm::sin(angle);
    add(
        add(scale(p, c), scale(cross(axis, p), s)),
        scale(axis, dot(axis, p) * (1. - c)),
    )
}
pub struct Mesh {
    pub pos: Vec<V>,
    pub neighbors: Vec<Vec<usize>>,
    pub weight: Vec<i64>,
    pub band: Vec<usize>,
}
pub const BANDS: usize = 12;
pub fn mesh() -> &'static Mesh {
    static M: OnceLock<Mesh> = OnceLock::new();
    M.get_or_init(build)
}
fn build() -> Mesh {
    let g = (1. + libm::sqrt(5.)) / 2.;
    let mut pos: Vec<V> = [
        [-1., g, 0.],
        [1., g, 0.],
        [-1., -g, 0.],
        [1., -g, 0.],
        [0., -1., g],
        [0., 1., g],
        [0., -1., -g],
        [0., 1., -g],
        [g, 0., -1.],
        [g, 0., 1.],
        [-g, 0., -1.],
        [-g, 0., 1.],
    ]
    .into_iter()
    .map(unit)
    .collect();
    let mut faces = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..4 {
        let mut cache = BTreeMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let mut mid = |i: usize, j: usize| {
                *cache.entry((i.min(j), i.max(j))).or_insert_with(|| {
                    let ix = pos.len();
                    pos.push(unit(add(pos[i], pos[j])));
                    ix
                })
            };
            let ab = mid(a, b);
            let bc = mid(b, c);
            let ca = mid(c, a);
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        }
        faces = next;
    }
    let mut neighbors = vec![Vec::new(); pos.len()];
    let mut area = vec![0.; pos.len()];
    for [a, b, c] in faces {
        let (u, v, w) = (pos[a], pos[b], pos[c]);
        let spherical = 2.
            * libm::atan2(
                dot(u, cross(v, w)).abs(),
                1. + dot(u, v) + dot(v, w) + dot(w, u),
            );
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            neighbors[i].extend([j, k]);
            area[i] += spherical * RADIUS * RADIUS / 3.;
        }
    }
    for n in &mut neighbors {
        n.sort_unstable();
        n.dedup()
    }
    let weight = area
        .into_iter()
        .map(|a| libm::round(a * 55_508.) as i64)
        .collect();
    let band = pos
        .iter()
        .map(|p| (((p[2] + 1.) * 0.5 * BANDS as f64) as usize).min(BANDS - 1))
        .collect();
    Mesh {
        pos,
        neighbors,
        weight,
        band,
    }
}
