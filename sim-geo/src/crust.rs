use crate::mesh::{cross, dot, mesh, rotate, scale, sub, unit, CELLS, RADIUS, V};
use protocol::draw;
use serde::{Deserialize, Serialize};
const PLATES: usize = 7;
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Plate {
    pub center: V,
    pub axis: V,
    pub radians_per_year: f64,
    pub shelf_cos: f64,
}
const TAU: f64 = std::f64::consts::TAU;
fn random(seed: u64, id: u64, channel: u64) -> f64 {
    (draw(seed, 0, id, channel) >> 11) as f64 / (1u64 << 53) as f64
}
pub fn initial_plates(seed: u64) -> [Plate; PLATES] {
    std::array::from_fn(|i| {
        let z = 2. * (i as f64 + 0.5) / PLATES as f64 - 1.;
        let lon = i as f64 * 2.3999632297 + random(seed, 0, 0) * TAU;
        let r = libm::sqrt(1. - z * z);
        let c = [r * libm::cos(lon), r * libm::sin(lon), z];
        let angle = random(seed, i as u64, 1) * TAU;
        let za = 2. * random(seed, i as u64, 2) - 1.;
        let ar = libm::sqrt(1. - za * za);
        Plate {
            center: c,
            axis: [ar * libm::cos(angle), ar * libm::sin(angle), za],
            radians_per_year: (0.012 + 0.025 * random(seed, i as u64, 3)) / RADIUS * 20000. / 1e3,
            shelf_cos: 0.89 + 0.04 * random(seed, i as u64, 4),
        }
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Crust {
    pub plates: [Plate; PLATES],
    pub bed_um: Vec<i32>,
    pub age_kyr: Vec<u32>,
    pub owner: Vec<u8>,
    pub continental: Vec<bool>,
    pub vent: Vec<bool>,
    pub convergent: Vec<bool>,
    pub spreading: Vec<bool>,
    pub rain_gain: Vec<f64>,
}
impl Crust {
    pub fn initial(seed: u64) -> Self {
        let mut rock = Self {
            plates: initial_plates(seed),
            bed_um: Vec::new(),
            age_kyr: vec![0; CELLS],
            owner: Vec::new(),
            continental: Vec::new(),
            vent: Vec::new(),
            convergent: Vec::new(),
            spreading: Vec::new(),
            rain_gain: Vec::new(),
        };
        rock.update(0);
        rock
    }
    pub fn advance(&self, accel: u32) -> Self {
        let mut next = self.clone();
        for plate in &mut next.plates {
            plate.center = unit(rotate(
                plate.center,
                plate.axis,
                plate.radians_per_year * f64::from(accel) / 20000.,
            ))
        }
        next.update(accel);
        next
    }
    fn update(&mut self, years: u32) {
        let m = mesh();
        let mut bed = Vec::with_capacity(CELLS);
        let mut owners = Vec::with_capacity(CELLS);
        let mut continents = Vec::with_capacity(CELLS);
        let mut vents = Vec::with_capacity(CELLS);
        let mut convergence = Vec::with_capacity(CELLS);
        let mut rifting = Vec::with_capacity(CELLS);
        for (i, &p) in m.pos.iter().enumerate() {
            let mut ranking = [(f64::NEG_INFINITY, 0usize); 2];
            for (id, plate) in self.plates.iter().enumerate() {
                let d = dot(p, plate.center);
                if d > ranking[0].0 {
                    ranking[1] = ranking[0];
                    ranking[0] = (d, id)
                } else if d > ranking[1].0 {
                    ranking[1] = (d, id)
                }
            }
            let [(d, k), (e, j)] = ranking;
            let plate = self.plates[k];
            let other = self.plates[j];
            let tangent = unit(sub(other.center, plate.center));
            let velocity = |pl: Plate| scale(cross(pl.axis, p), pl.radians_per_year);
            let vr = dot(sub(velocity(other), velocity(plate)), tangent);
            let near = libm::exp(-((d - e) / 0.08) * ((d - e) / 0.08));
            let convergent = near > 0.4 && vr < 0.;
            let ridge = near > 0.6 && vr > 0.;
            // Oceanic lithosphere resets where material separates; the age field is
            // Eulerian with explicit replacement when the occupying plate changes.
            let replaced = self.owner.get(i).is_some_and(|&id| usize::from(id) != k);
            self.age_kyr[i] = if ridge || replaced {
                0
            } else {
                self.age_kyr[i].saturating_add(years / 1000)
            };
            let continental = 0.5 * (1. + libm::tanh((d - plate.shelf_cos) / 0.052));
            let thermal = libm::sqrt(f64::from(self.age_kyr[i]) / 1000.).min(15.);
            let uplift = near * (-vr * 170.).clamp(0., 4.);
            let spreading = near * (vr * 130.).clamp(0., 2.);
            let rough = 1.4 * libm::sin(5. * p[0] + 3. * p[2]) * libm::cos(6. * p[1] - p[2]);
            let z = -13. - 0.18 * thermal + 22. * continental + uplift + spreading + rough;
            bed.push(libm::round(z * 1e6) as i32);
            owners.push(k as u8);
            continents.push(continental >= 0.5);
            vents.push(ridge);
            convergence.push(convergent);
            rifting.push(ridge);
        }
        self.bed_um = bed;
        self.owner = owners;
        self.continental = continents;
        self.vent = vents;
        self.convergent = convergence;
        self.spreading = rifting;
        self.rain_gain = (0..CELLS)
            .map(|i| {
                let p = m.pos[i];
                let east = cross([0., 0., 1.], p);
                let j = *m.neighbors[i]
                    .iter()
                    .min_by(|&&a, &&b| {
                        dot(sub(m.pos[a], p), east).total_cmp(&dot(sub(m.pos[b], p), east))
                    })
                    .unwrap();
                let dist = RADIUS * libm::sqrt(dot(sub(p, m.pos[j]), sub(p, m.pos[j])));
                crate::hydrology::rain_weight(
                    f64::from(self.bed_um[i] - self.bed_um[j]) * 1e-6 / dist,
                )
            })
            .collect();
    }
    pub fn nearest(&self, p: V) -> usize {
        mesh()
            .pos
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| dot(**a, p).total_cmp(&dot(**b, p)))
            .unwrap()
            .0
    }
}
