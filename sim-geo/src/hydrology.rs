use crate::mesh::{mesh, CELLS};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
/// h = base_um + residual_umol/wetted_umol_per_um. Area is quantized once.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SeaSolution {
    pub base_um: i64,
    pub residual_umol: i64,
    pub wetted_umol_per_um: i64,
}
impl SeaSolution {
    pub fn metres(&self) -> f64 {
        (self.base_um as f64 + self.residual_umol as f64 / self.wetted_umol_per_um.max(1) as f64)
            * 1e-6
    }
}
#[derive(Clone, Copy)]
pub struct WaterLedger {
    pub ocean_umol: i64,
}
pub struct Hypsometry<'a> {
    pub bed_um: &'a [i32],
    pub umol_per_um: &'a [i64],
}
pub fn solve_sea_level(
    water: &WaterLedger,
    hypsometry: &Hypsometry<'_>,
) -> Result<SeaSolution, &'static str> {
    let h = hypsometry;
    let v = water.ocean_umol;
    if v < 0
        || h.bed_um.is_empty()
        || h.bed_um.len() != h.umol_per_um.len()
        || h.umol_per_um.iter().any(|&a| a <= 0)
    {
        return Err("invalid hypsometry");
    }
    let mut lo = i64::from(*h.bed_um.iter().min().unwrap());
    // Flooding all terrain then adding v/total_area is a guaranteed upper bound.
    let total: i128 = h.umol_per_um.iter().map(|&a| i128::from(a)).sum();
    let mut hi =
        i64::try_from(i128::from(*h.bed_um.iter().max().unwrap()) + i128::from(v) / total + 1)
            .map_err(|_| "height overflow")?;
    let volume = |level: i64| {
        h.bed_um
            .iter()
            .zip(h.umol_per_um)
            .map(|(&z, &a)| (i128::from(level) - i128::from(z)).max(0) * i128::from(a))
            .sum::<i128>()
    };
    while i128::from(hi) - i128::from(lo) > 1 {
        let m = (i128::from(lo) + (i128::from(hi) - i128::from(lo)) / 2) as i64;
        if volume(m) <= i128::from(v) {
            lo = m
        } else {
            hi = m
        }
    }
    let area: i128 = h
        .bed_um
        .iter()
        .zip(h.umol_per_um)
        .filter(|(z, _)| i64::from(**z) <= lo)
        .map(|(_, &a)| i128::from(a))
        .sum();
    Ok(SeaSolution {
        base_um: lo,
        residual_umol: (i128::from(v) - volume(lo)) as i64,
        wetted_umol_per_um: i64::try_from(area).map_err(|_| "area overflow")?,
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Drainage {
    pub parent: Vec<u16>,
    pub order: Vec<u16>,
}
impl Drainage {
    /// Seed all connected ocean cells. Closed dry basins use the deepest cell as
    /// the terminal lake. Insertion order is a deterministic flat tie-breaker.
    pub fn route(bed: &[i32], sea_um: i64) -> Self {
        let mesh = mesh();
        let mut parent = vec![u16::MAX; CELLS];
        let mut order = Vec::with_capacity(CELLS);
        let mut heap = BinaryHeap::new();
        for (i, &h) in bed.iter().enumerate() {
            if i64::from(h) <= sea_um {
                parent[i] = i as u16;
                heap.push(Reverse((h, i)))
            }
        }
        if heap.is_empty() {
            let (i, &h) = bed
                .iter()
                .enumerate()
                .min_by_key(|&(i, h)| (*h, i))
                .unwrap();
            parent[i] = i as u16;
            heap.push(Reverse((h, i)))
        }
        while let Some(Reverse((h, i))) = heap.pop() {
            order.push(i as u16);
            for &j in &mesh.neighbors[i] {
                if parent[j] == u16::MAX {
                    parent[j] = i as u16;
                    heap.push(Reverse((bed[j].max(h), j)))
                }
            }
        }
        Self { parent, order }
    }
    pub fn accumulate(&self, source: &[i64]) -> Result<Vec<i64>, &'static str> {
        if source.len() != self.parent.len() || source.iter().any(|&q| q < 0) {
            return Err("invalid runoff source");
        }
        let mut q = source.to_vec();
        for &ix in self.order.iter().rev() {
            let i = usize::from(ix);
            let j = usize::from(self.parent[i]);
            if i != j {
                q[j] = q[j].checked_add(q[i]).ok_or("runoff overflow")?
            }
        }
        Ok(q)
    }
}
pub fn saturation_pa(t: f64) -> f64 {
    611.2 * libm::exp(2.5e6 / 461.5 * (1. / 273.15 - 1. / t))
}
pub fn albedo(t: f64) -> f64 {
    0.28 + 0.34 / (1. + libm::exp((t - 267.) / 2.))
}
pub fn radiation(solar: f64, t: f64, emissivity: f64) -> f64 {
    solar * (1. - albedo(t)) - emissivity * 5.670374419e-8 * t * t * t * t
}
pub fn rain_weight(slope: f64) -> f64 {
    libm::exp((4. * slope).clamp(-3., 3.))
}
/// Prefix moments of the hypsometric curve. Inverting one affine interval is
/// exactly equivalent to volume bisection, including surfaces crossing a shelf.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeCurve {
    bed: Vec<i32>,
    weights: Vec<i64>,
    moment: Vec<i128>,
    breakpoints: Vec<i128>,
}
impl VolumeCurve {
    pub fn new(z: &[i32], a: &[i64]) -> Self {
        let mut entries: Vec<_> = z.iter().copied().zip(a.iter().copied()).collect();
        entries.sort_unstable_by_key(|e| e.0);
        let mut c = Self {
            bed: vec![],
            weights: vec![],
            moment: vec![],
            breakpoints: vec![],
        };
        let (mut sum, mut moment) = (0i64, 0i128);
        for (h, w) in entries {
            sum += w;
            moment += i128::from(h) * i128::from(w);
            c.bed.push(h);
            c.weights.push(sum);
            c.moment.push(moment);
            c.breakpoints.push(i128::from(h) * i128::from(sum) - moment)
        }
        c
    }
    pub fn solve_sea_level(&self, w: WaterLedger) -> Result<SeaSolution, &'static str> {
        if w.ocean_umol < 0 {
            return Err("negative volume");
        }
        let v = i128::from(w.ocean_umol);
        let k = self.breakpoints.partition_point(|x| *x <= v) - 1;
        let a = i128::from(self.weights[k]);
        let q = v + self.moment[k];
        Ok(SeaSolution {
            base_um: i64::try_from(q.div_euclid(a)).map_err(|_| "height overflow")?,
            residual_umol: q.rem_euclid(a) as i64,
            wetted_umol_per_um: a as i64,
        })
    }
}
