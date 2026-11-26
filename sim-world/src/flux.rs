//! First-order donor-cell transport of an inorganic nutrient pulse.
//! Each field entry partitions the ledger's tracer inventory. Integer fluxes
//! below one micromole per ecology step are unresolved.
use serde::{Deserialize, Serialize};
use sim_geo::mesh::{mesh, CELLS};
use std::sync::OnceLock;
pub const STRATA: usize = 5;
const SCALE: i64 = 1 << 20;
struct Face {
    to: usize,
    fraction: i64,
}
fn faces() -> &'static Vec<Vec<Face>> {
    static F: OnceLock<Vec<Vec<Face>>> = OnceLock::new();
    F.get_or_init(|| {
        let m = mesh();
        let mut cells = Vec::with_capacity(CELLS * STRATA);
        for z in 0..STRATA {
            for i in 0..CELLS {
                let mut row = Vec::new();
                let p = m.pos[i];
                for &j in &m.neighbors[i] {
                    let q = m.pos[j];
                    let chord = libm::sqrt(
                        (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2),
                    );
                    let conductance = 0.0025 / chord;
                    let east = (-p[1] * q[0] + p[0] * q[1]) / chord;
                    // Symmetric face conductance divided by the source control-volume area.
                    let fraction =
                        (conductance + east.max(0.) * 0.008) * 1_500_000. / m.weight[i] as f64;
                    row.push(Face {
                        to: z * CELLS + j,
                        fraction: (fraction * SCALE as f64) as i64,
                    });
                }
                if z > 0 {
                    row.push(Face {
                        to: (z - 1) * CELLS + i,
                        fraction: SCALE / 128,
                    })
                }
                if z + 1 < STRATA {
                    row.push(Face {
                        to: (z + 1) * CELLS + i,
                        fraction: SCALE / 64,
                    })
                }
                assert!(row.iter().map(|f| f.fraction).sum::<i64>() <= SCALE / 2);
                cells.push(row);
            }
        }
        cells
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Field {
    pub amounts: Vec<i64>,
    active: Vec<usize>,
    pub transported: i64,
}
impl Field {
    pub fn pulse(cell: usize, n: i64) -> Self {
        assert!(cell < CELLS * STRATA && n >= 0);
        let mut amounts = vec![0; CELLS * STRATA];
        amounts[cell] = n;
        Self {
            amounts,
            active: vec![cell],
            transported: 0,
        }
    }
    pub fn mass(&self) -> i128 {
        self.amounts.iter().map(|n| *n as i128).sum()
    }
    pub fn step(&mut self) {
        if self.active.is_empty() {
            return;
        }
        let faces = faces();
        let mut changes = Vec::new();
        let mut revisit = Vec::new();
        for &i in &self.active {
            let n = self.amounts[i];
            let mut sent = 0;
            for f in &faces[i] {
                let flux = ((n as i128 * f.fraction as i128) / SCALE as i128) as i64;
                if flux > 0 {
                    sent += flux;
                    changes.push((f.to, flux));
                    revisit.push(f.to)
                }
            }
            if sent > 0 {
                changes.push((i, -sent));
                revisit.push(i);
                self.transported += sent
            }
        }
        for (i, d) in changes {
            self.amounts[i] += d;
            debug_assert!(self.amounts[i] >= 0)
        }
        revisit.sort_unstable();
        revisit.dedup();
        self.active = revisit;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spherical_pulse() {
        let mut f = Field::pulse(0, 4096);
        for _ in 0..100 {
            f.step();
            assert_eq!(f.mass(), 4096);
            assert!(f.amounts.iter().all(|n| *n >= 0))
        }
        assert!(f.amounts[..CELLS].iter().filter(|n| **n > 0).count() > 7);
        assert!(f.amounts[CELLS..].iter().sum::<i64>() > 0);
        assert!(f.transported > 4096)
    }
}
