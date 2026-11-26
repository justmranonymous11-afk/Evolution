//! Model-frame mechanics. Internal impulses always act in equal and opposite pairs.
use crate::development::Graph;
use serde::{Deserialize, Serialize};
pub const DT: f64 = 1. / 32.;
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Mechanics {
    pub pos: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    mass: Vec<f64>,
    lengths: Vec<f64>,
}
impl Mechanics {
    pub fn append(&mut self, graph: &Graph, offset: [f64; 3]) {
        let index = self.pos.len();
        let node = graph.nodes[index];
        let (position, velocity, length) = match node.parent {
            Some(p) => {
                let p = usize::from(p);
                let delta =
                    std::array::from_fn::<_, 3, _>(|d| node.rest[d] - graph.nodes[p].rest[d]);
                (
                    std::array::from_fn(|d| self.pos[p][d] + delta[d]),
                    self.velocity[p],
                    libm::sqrt(delta.iter().map(|v| v * v).sum()),
                )
            }
            None => (offset, [0.; 3], 0.),
        };
        self.pos.push(position);
        self.velocity.push(velocity);
        self.mass.push(
            1000.
                * (4. / 3.)
                * std::f64::consts::PI
                * node.radius_m
                * node.radius_m
                * node.radius_m,
        );
        self.lengths.push(length);
    }
    pub fn center(&self) -> [f64; 3] {
        let total: f64 = self.mass.iter().sum();
        if total == 0. {
            return [0.; 3];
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
    /// One XPBD iteration per substep. Per-node directional linear drag is
    /// integrated implicitly, using the local skeleton tangent as a body axis.
    pub fn step(&mut self, g: &Graph, stroke: f64, viscosity: f64, current: [f64; 3]) {
        let h = DT / 4.;
        for _ in 0..4 {
            let old: Vec<_> = self.pos.clone();
            for (i, p) in self.pos.iter_mut().enumerate() {
                let n = &g.nodes[i];
                let radius = n.radius_m;
                let rel = std::array::from_fn::<_, 3, _>(|d| self.velocity[i][d] - current[d]);
                let dot = rel.iter().zip(n.axis).map(|(x, y)| x * y).sum::<f64>();
                let k = 6. * std::f64::consts::PI * radius * viscosity * h / self.mass[i];
                for d in 0..3 {
                    let vpar = dot * n.axis[d];
                    let vel = current[d] + vpar / (1. + k) + (rel[d] - vpar) / (1. + 2. * k);
                    p[d] += h * vel;
                }
            }
            for i in 1..self.pos.len() {
                let parent = usize::from(g.nodes[i].parent.unwrap());
                let dx = std::array::from_fn::<_, 3, _>(|d| self.pos[i][d] - self.pos[parent][d]);
                let l = libm::sqrt(dx.iter().map(|x| x * x).sum());
                if l < 1e-15 {
                    continue;
                }
                let direction = if g.nodes[i].level % 2 == 0 { -1. } else { 1. };
                let rest = self.lengths[i] * (1. + direction * 0.12 * stroke.clamp(-1., 1.));
                let w1 = 1. / self.mass[i];
                let w2 = 1. / self.mass[parent];
                let dl = (l - rest) / (w1 + w2 + 1e-7 / (h * h));
                for d in 0..3 {
                    let correction = dl * dx[d] / l;
                    self.pos[i][d] -= w1 * correction;
                    self.pos[parent][d] += w2 * correction;
                }
            }
            for (i, p) in self.pos.iter().enumerate() {
                self.velocity[i] = std::array::from_fn(|d| (p[d] - old[i][d]) / h);
            }
        }
    }
}
pub fn buoyancy(density: f64, volume: f64, submerged: f64, g: f64) -> f64 {
    density * volume * submerged.clamp(0., 1.) * g
}
pub fn water_loss(k: f64, area: f64, rh: f64, cuticle: f64, dt: f64) -> f64 {
    k * area * (1. - rh.clamp(0., 1.)) * (1. - cuticle.clamp(0., 0.98)) * dt
}

/// Impulse needed to maintain a sticking contact for one step. Beyond the
/// tensile limit the joint releases. No catch-up impulse is applied on release.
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
    if gap > 0. || adhesion <= 0. || m1 <= 0. || m2 <= 0. || dt <= 0. {
        return None;
    }
    let impulse = (v2 - v1) / (1. / m1 + 1. / m2);
    (impulse.abs() <= max_n * adhesion * dt).then_some(impulse)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::{basal, develop};
    #[test]
    fn inertial_com_and_rest() {
        let mut genome = basal(false);
        genome.loci[0].weights[6] = 8000;
        let graph = develop(&genome, 1., 0.);
        let mut m = Mechanics::default();
        for _ in &graph.nodes {
            m.append(&graph, [0.; 3]);
        }
        let start = m.center();
        for t in 0..256 {
            m.step(&graph, libm::sin(t as f64 * 0.1), 0., [0.; 3]);
        }
        let end = m.center();
        assert!(start.iter().zip(end).all(|(a, b)| (a - b).abs() < 1e-9));
        let mut resting = Mechanics::default();
        for _ in &graph.nodes {
            resting.append(&graph, [0.; 3]);
        }
        for _ in 0..32 {
            resting.step(&graph, 0., 0.001, [0.; 3]);
        }
        assert!(start
            .iter()
            .zip(resting.center())
            .all(|(a, b)| (a - b).abs() < 1e-10))
    }
    #[test]
    fn sticking_contact_is_momentum_neutral_and_breaks() {
        let (a, b) = (0.6, 0.4);
        let j = grip_impulse(a, b, 1., 0., 0., 1., 9., DT).unwrap();
        assert!((a * (1. + j / a) + b * (-j / b) - a).abs() < 1e-12);
        assert!(grip_impulse(a, b, 1., 0., 0., 1., 7., DT).is_none());
        assert!(grip_impulse(a, b, 1., 0., 0.002, 1., 9., DT).is_none());
    }
    #[test]
    fn immersion_and_evaporation() {
        assert!((buoyancy(1000., 1e-3, 0.5, 9.81) - 4.905).abs() < 1e-10);
        let exposed = water_loss(1e-3, 0.01, 0.5, 0., DT);
        assert!((exposed - 1.5625e-7).abs() < 1e-16);
        assert!((water_loss(1e-3, 0.01, 0.5, 0.98, DT) / exposed - 0.02).abs() < 1e-9);
    }
}
