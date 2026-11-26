//! Continuous developmental parameters are shared by every propagule.
use protocol::{draw, GeneLocus, Genome};
use serde::{Deserialize, Serialize};

pub const MAX_NODES: usize = 32;
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub rest: [f64; 3],
    pub axis: [f64; 3],
    pub parent: Option<u8>,
    pub radius_m: f64,
    pub level: u8,
    pub voltage: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub webs: Vec<[u8; 3]>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Expression {
    pub photo: f64,
    pub chemo: f64,
    pub gut: f64,
    pub muscle: f64,
    pub neural: f64,
    pub structure: f64,
    pub developmental_drive: f64,
    pub symmetry: usize,
    pub angle: f64,
    pub taper: f64,
    pub web: f64,
    pub mineral: f64,
    pub cuticle: f64,
    pub adhesion: f64,
    pub invagination: f64,
}
// Weight lanes are quantitative regulatory coefficients, not body classes.
pub fn basal(vent: bool) -> Genome {
    let photo = if vent { 1400 } else { 21500 };
    let chemo = if vent { 21500 } else { 1400 };
    Genome {
        loci: vec![
            GeneLocus {
                innovation: 0,
                weights: [photo, chemo, -900, -1200, -1200, 8600, -3200, -4000],
            },
            GeneLocus {
                innovation: 1,
                weights: [0, 0, 0, -3600, 0, -3000, 0, 0],
            },
        ],
    }
}
/// Distinct loci contribute to the same quantitative axes; duplicates retain homology.
pub fn express(g: &Genome) -> Expression {
    let mut z = [[0.; 8]; 2];
    for l in &g.loci {
        for (j, &v) in l.weights.iter().enumerate() {
            z[(l.innovation & 1) as usize][j] += f64::from(v) / 16384.;
        }
    }
    let mut tissue = [0.; 6];
    let mut sum = 0.;
    for (v, x) in tissue.iter_mut().zip(z[0]) {
        *v = f64::max(0., x);
        sum += *v;
    }
    if sum == 0. {
        tissue[5] = 1.;
        sum = 1.;
    }
    for x in &mut tissue {
        *x /= sum;
    }
    let order = libm::round((2.5 + 1.7 * z[0][7] + 0.5 * z[1][1]).clamp(1., 7.)) as usize;
    Expression {
        photo: tissue[0],
        chemo: tissue[1],
        gut: tissue[2],
        muscle: tissue[3],
        neural: tissue[4],
        structure: tissue[5],
        developmental_drive: z[0][6] + 0.15 * z[1][0] + 0.18 * z[0][4],
        symmetry: [1, 2, 3, 4, 5, 6, 8][order - 1],
        angle: 0.92 + 0.52 * libm::tanh(z[1][0]),
        taper: 0.70 + 0.15 * libm::tanh(z[1][2]),
        web: libm::tanh(z[1][3]).max(0.),
        mineral: 0.5 + 0.5 * libm::tanh(z[1][4]),
        cuticle: 0.49 + 0.49 * libm::tanh(z[1][5]),
        adhesion: libm::tanh(z[1][6]).max(0.),
        invagination: libm::tanh(z[1][7]).max(0.),
    }
}
pub fn mutate(g: &mut Genome, seed: u64, tick: u64, child: u64, rate: f64) -> bool {
    if g.loci.is_empty()
        || (draw(seed, tick, child, 1) >> 11) as f64 * (1. / 9007199254740992.) >= rate
    {
        return false;
    }
    let r = draw(seed, tick, child, 2);
    let lane = ((r >> 24) as usize) % 8;
    let which = (r as usize) % g.loci.len();
    // A coupled pair of cis-regulatory changes can affect multiple tissues.
    let q = ((r >> 40) as i16 as i32) / 3;
    let w = &mut g.loci[which].weights;
    w[lane] = w[lane].saturating_add(q as i16);
    let second = (lane + 3) % 8;
    w[second] = w[second].saturating_add((q / 4) as i16);
    true
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(x: [f64; 3]) -> [f64; 3] {
    let n = libm::sqrt(x.iter().map(|v| v * v).sum());
    x.map(|v| v / n)
}
/// Breadth-first local budding around each parent's axis. A full whorl is either
/// affordable within the cap or omitted, preserving rotational symmetry.
pub fn develop(g: &Genome, light: f64, stress: f64) -> Graph {
    let e = express(g);
    let root = Node {
        rest: [0.; 3],
        axis: [0., 0., 1.],
        parent: None,
        radius_m: 0.005,
        level: 0,
        voltage: -0.7,
    };
    let mut graph = Graph {
        nodes: vec![root],
        webs: Vec::new(),
    };
    let mut i = 0;
    while i < graph.nodes.len() {
        let p = graph.nodes[i];
        let drive =
            e.developmental_drive + 0.04 * light.clamp(0., 1.) + 0.03 * stress.clamp(0., 1.)
                - f64::from(p.level) * 0.4;
        let k = e.symmetry;
        if drive > 0.0 && graph.nodes.len() + k <= MAX_NODES && p.level < 8 {
            let reference = if p.axis[2].abs() < 0.85 {
                [0., 0., 1.]
            } else {
                [0., 1., 0.]
            };
            let x = normalize(cross(reference, p.axis));
            let y = cross(p.axis, x);
            let first = graph.nodes.len();
            for j in 0..k {
                let phi = std::f64::consts::TAU * j as f64 / k as f64;
                let a = e.angle;
                let axis = std::array::from_fn(|d| {
                    p.axis[d] * libm::cos(a)
                        + libm::sin(a) * (libm::cos(phi) * x[d] + libm::sin(phi) * y[d])
                });
                let rest = std::array::from_fn(|d| p.rest[d] + 3. * p.radius_m * axis[d]);
                graph.nodes.push(Node {
                    rest,
                    axis,
                    parent: Some(i as u8),
                    radius_m: p.radius_m * e.taper,
                    level: p.level + 1,
                    voltage: -0.7 + 0.15 * drive.min(1.),
                });
            }
            if k > 2 && e.web > 0.1 {
                for j in 0..k {
                    graph
                        .webs
                        .push([i as u8, (first + j) as u8, (first + (j + 1) % k) as u8]);
                }
            }
        }
        i += 1;
    }
    graph
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zygotes_and_tissues() {
        for vent in [true, false] {
            let g = basal(vent);
            assert_eq!(develop(&g, 1., 0.).nodes.len(), 1);
            let e = express(&g);
            assert!(
                (e.photo + e.chemo + e.gut + e.muscle + e.neural + e.structure - 1.).abs() < 1e-14
            )
        }
    }
    #[test]
    fn radial_and_branch_graphs() {
        let mut g = basal(false);
        g.loci[0].weights[6] = 5500;
        g.loci[0].weights[7] = 14500;
        let graph = develop(&g, 0., 0.);
        assert_eq!(graph.nodes.len(), 5);
        let mut centroid = [0.; 2];
        for n in &graph.nodes[1..] {
            for (c, &x) in centroid.iter_mut().zip(&n.rest) {
                *c += x;
            }
            assert_eq!(n.parent, Some(0));
        }
        assert!(centroid.iter().all(|v| v.abs() < 1e-12));
        g.loci[0].weights[6] = 30000;
        g.loci[0].weights[7] = -5000;
        let graph = develop(&g, 1., 0.);
        assert!(graph.nodes.len() >= 15 && graph.nodes.len() <= 32);
        for (i, n) in graph.nodes.iter().enumerate().skip(1) {
            assert!(usize::from(n.parent.unwrap()) < i);
            assert!(n.rest.iter().all(|x| x.is_finite()));
        }
    }
}
