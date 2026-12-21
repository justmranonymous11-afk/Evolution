//! Ground-contact dynamics and terrestrial water/gas exchange. The contact
//! reduction describes two foot groups supporting a moving internal mass;
//! horizontal COM momentum changes exclusively through the contact impulses.
use crate::{
    development::Expression,
    mechanics::{water_loss, DT},
    Organism, CHEMICAL_ENERGY_UJ, RESPIRATORY_YIELD_UJ,
};
use protocol::{
    chemistry::{Ledger, Pool, Species},
    DeathCause, DAY,
};
use serde::{Deserialize, Serialize};

const KG_PER_WATER_UMOL: f64 = 18.01528e-9;
const BODY_WATER_CAP: i64 = 72_000;
const SKIN_CONDUCTANCE: f64 = 0.002;
pub(crate) const INITIAL_WATER: i64 = BODY_WATER_CAP;
pub(crate) const INITIAL_ORGANIC: i64 = 2400;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContactGait {
    pub center_m: f64,
    pub speed_ms: f64,
    pub separation_m: f64,
    pub foot_positions_m: [f64; 2],
    pub length_m: f64,
    pub phase: f64,
    pub normal_n: [f64; 2],
    pub contact_impulse_ns: f64,
    relative_m: [f64; 3],
    relative_v: [f64; 3],
}
impl ContactGait {
    fn relative(len: f64, shift: f64) -> [f64; 3] {
        // Mass fractions of the two distal foot groups and sliding trunk are
        // 1/8, 1/8, 3/4. Subtracting their centroid isolates internal shape.
        let trunk = shift * len / 2.;
        let offset = 0.75 * trunk;
        [-len / 2. - offset, len / 2. - offset, trunk - offset]
    }
    pub fn new(length_m: f64) -> Self {
        Self {
            center_m: 0.,
            speed_ms: 0.,
            separation_m: length_m,
            foot_positions_m: [-length_m / 2., length_m / 2.],
            length_m,
            phase: 0.,
            normal_n: [0.; 2],
            contact_impulse_ns: 0.,
            relative_m: Self::relative(length_m, 0.),
            relative_v: [0.; 3],
        }
    }
    /// Advance two continuously coupled oscillator modes in quadrature. A
    /// contracting muscle changes internal shape and the ground distributes
    /// normal reactions by moment equilibrium about the COM.
    pub fn step(&mut self, amplitude: f64, mass_kg: f64, mu: f64, gravity: f64) -> i64 {
        let h = DT;
        let omega = std::f64::consts::TAU * 1.2;
        self.phase = (self.phase + omega * h) % std::f64::consts::TAU;
        let len = self.length_m * (1. + 0.24 * amplitude * libm::sin(self.phase));
        let shift = 0.75 * amplitude * libm::cos(self.phase);
        let q = Self::relative(len, shift);
        let w = std::array::from_fn::<_, 3, _>(|i| (q[i] - self.relative_m[i]) / h);
        let support = (q[1] / (q[1] - q[0])).clamp(0., 1.);
        let normals = [
            mass_kg * gravity * support,
            mass_kg * gravity * (1. - support),
        ];
        let previous = self.speed_ms;
        let mut speed = previous;
        if mu > 0. && gravity > 0. {
            // Implicit Coulomb friction, linear within a small slip-velocity
            // interval. The monotone scalar equation has a unique solution.
            let mut lo = previous - mu * gravity * h;
            let mut hi = previous + mu * gravity * h;
            for _ in 0..40 {
                let trial = (lo + hi) * 0.5;
                let impulse = h
                    * mu
                    * (0..2)
                        .map(|i| normals[i] * ((trial + w[i]) / 1e-5).clamp(-1., 1.))
                        .sum::<f64>();
                if mass_kg * (trial - previous) + impulse > 0. {
                    hi = trial
                } else {
                    lo = trial
                }
            }
            speed = (lo + hi) * 0.5;
        }
        let dissipation = h
            * mu
            * (0..2)
                .map(|i| normals[i] * (speed + w[i]).abs())
                .sum::<f64>();
        let fractions = [0.125, 0.125, 0.75];
        let delta_kinetic = 0.5
            * mass_kg
            * ((speed * speed - previous * previous)
                + (0..3)
                    .map(|i| fractions[i] * (w[i] * w[i] - self.relative_v[i] * self.relative_v[i]))
                    .sum::<f64>());
        let work = (delta_kinetic + dissipation).max(0.);
        self.speed_ms = speed;
        self.center_m += speed * h;
        self.separation_m = len;
        self.normal_n = normals;
        self.contact_impulse_ns = mass_kg * (speed - previous);
        self.foot_positions_m = [self.center_m + q[0], self.center_m + q[1]];
        self.relative_m = q;
        self.relative_v = w;
        // Positive work is charged at 25% muscular efficiency.
        libm::ceil(work * 4e6) as i64
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LandState {
    pub cell: usize,
    pub water_umol: i64,
    pub surface_area_m2: f64,
    pub invagination: f64,
    pub cuticle: f64,
    pub received_rain_umol: i64,
    pub received_runoff_umol: i64,
    pub expired_water_umol: i64,
    pub respired_umol: i64,
    pub contact_steps: u64,
    pub displacement_m: f64,
    pub age_ticks: u64,
    pub relative_humidity: f64,
    pub precipitation_umol_day: i64,
    pub runoff_umol_day: i64,
    pub cell_area_m2: f64,
    pub temperature_k: f64,
    pub gait: ContactGait,
    pub muscle_cost_uj: i64,
    dry_fraction: f64,
    rain_fraction: f64,
    runoff_fraction: f64,
    oxygen_credit: f64,
}
impl LandState {
    pub(crate) fn new(o: &Organism, cell: usize) -> Self {
        let area = o
            .graph
            .nodes
            .iter()
            .map(|n| 4. * std::f64::consts::PI * n.radius_m * n.radius_m)
            .sum();
        let diameter = o
            .graph
            .nodes
            .iter()
            .flat_map(|a| {
                o.graph.nodes.iter().map(move |b| {
                    libm::sqrt((0..3).map(|k| (a.rest[k] - b.rest[k]).powi(2)).sum())
                        + a.radius_m
                        + b.radius_m
                })
            })
            .fold(0., f64::max);
        Self {
            cell,
            water_umol: INITIAL_WATER,
            surface_area_m2: area,
            invagination: o.expr.invagination,
            cuticle: o.expr.cuticle,
            received_rain_umol: 0,
            received_runoff_umol: 0,
            expired_water_umol: 0,
            respired_umol: 0,
            contact_steps: 0,
            displacement_m: 0.,
            age_ticks: 0,
            relative_humidity: 0.45,
            precipitation_umol_day: 0,
            runoff_umol_day: 0,
            cell_area_m2: 1.,
            temperature_k: 291.,
            gait: ContactGait::new(diameter),
            muscle_cost_uj: 0,
            dry_fraction: 0.,
            rain_fraction: 0.,
            runoff_fraction: 0.,
            oxygen_credit: 1.,
        }
    }
    pub fn weather(&mut self, rain: i64, runoff: i64, area: f64, temp: f64) {
        assert!(area.is_finite() && area > 0. && temp.is_finite());
        self.precipitation_umol_day = rain.max(0);
        self.runoff_umol_day = runoff.max(0);
        self.cell_area_m2 = area;
        self.temperature_k = temp;
        // Rain flux moistens a ventilated boundary layer. Its open-air RH
        // reference and ventilation timescale are declared fixture conditions.
        let kg_m2_s = rain.max(0) as f64 * KG_PER_WATER_UMOL / (area * DAY as f64 * DT);
        self.relative_humidity = 1. - 0.55 / (1. + kg_m2_s / 0.00002);
    }
    fn deposit(&mut self, l: &mut Ledger, amount: i64) -> i64 {
        let n = amount
            .min(l.amount(Pool::Fresh, Species::Water))
            .min((BODY_WATER_CAP - self.water_umol).max(0));
        if n > 0 {
            l.transfer(Pool::Fresh, Pool::Living, Species::Water, n)
                .expect("funded water uptake");
            self.water_umol += n;
        }
        n
    }
    #[allow(dead_code)]
    pub(crate) fn step(
        &mut self,
        biomass: &mut i64,
        atp: &mut i64,
        e: &Expression,
        l: &mut Ledger,
    ) -> (Option<DeathCause>, i64, i64) {
        self.step_with_options(biomass, atp, e, l, false)
    }

    pub(crate) fn step_with_options(
        &mut self,
        biomass: &mut i64,
        atp: &mut i64,
        e: &Expression,
        l: &mut Ledger,
        disable_actuators: bool,
    ) -> (Option<DeathCause>, i64, i64) {
        let (cause, spent, oxidized, _) =
            self.step_with_options_gait_paid(biomass, atp, e, l, disable_actuators);
        (cause, spent, oxidized)
    }

    pub(crate) fn step_with_options_gait_paid(
        &mut self,
        biomass: &mut i64,
        atp: &mut i64,
        e: &Expression,
        l: &mut Ledger,
        disable_actuators: bool,
    ) -> (Option<DeathCause>, i64, i64, i64) {
        self.age_ticks += 1;
        let exposure = self.surface_area_m2 * 0.25 / self.cell_area_m2;
        self.rain_fraction += self.precipitation_umol_day as f64 * exposure / DAY as f64;
        self.runoff_fraction += self.runoff_umol_day as f64 * exposure / DAY as f64;
        let from_rain = self.rain_fraction as i64;
        self.rain_fraction -= from_rain as f64;
        let from_runoff = self.runoff_fraction as i64;
        self.runoff_fraction -= from_runoff as f64;
        let absorbed = self.deposit(l, from_rain);
        self.received_rain_umol += absorbed;
        let absorbed = self.deposit(l, from_runoff);
        self.received_runoff_umol += absorbed;
        self.dry_fraction += water_loss(
            SKIN_CONDUCTANCE,
            self.surface_area_m2,
            self.relative_humidity,
            self.cuticle,
            DT,
        ) / KG_PER_WATER_UMOL;
        let evaporated = (self.dry_fraction as i64).min(self.water_umol);
        self.dry_fraction -= evaporated as f64;
        l.transfer(Pool::Living, Pool::Air, Species::Water, evaporated)
            .expect("funded evaporation");
        self.water_umol -= evaporated;
        self.expired_water_umol += evaporated;
        if self.water_umol < BODY_WATER_CAP / 2 {
            return (Some(DeathCause::Desiccation), 0, 0, 0);
        }

        // Diffusive access is humidity-limited on exposed lamellae. Internal
        // exchange surfaces remain wet while total body water stays viable.
        let hydration = self.water_umol as f64 / BODY_WATER_CAP as f64;
        let gas = l.amount(Pool::Air, Species::O2) as f64;
        let dry_gas = gas
            + l.amount(Pool::Air, Species::Co2) as f64
            + l.amount(Pool::Air, Species::Ch4) as f64;
        let mole_fraction = if dry_gas > 0. { gas / dry_gas } else { 0. };
        let exchange = self.invagination * hydration
            + (1. - self.invagination) * self.relative_humidity.powi(4) * 0.03;
        self.oxygen_credit = (self.oxygen_credit
            + 20_000. * self.surface_area_m2 * exchange * mole_fraction * DT)
            .min(2.);
        let mut oxidized = 0;
        if *atp < 12_000 && self.oxygen_credit >= 1. && gas >= 1. && *biomass > 1 {
            l.post(&[
                (Pool::Living, Species::Organic, -1),
                (Pool::Air, Species::O2, -1),
                (Pool::Air, Species::Co2, 1),
                (Pool::Living, Species::Water, 1),
                (Pool::Fresh, Species::Np, 1),
            ])
            .expect("balanced aerial respiration");
            *biomass -= 1;
            *atp += RESPIRATORY_YIELD_UJ;
            self.water_umol += 1;
            self.respired_umol += 1;
            self.oxygen_credit -= 1.;
            oxidized = 1;
        }
        // Maintenance includes internal surface ventilation and cuticle upkeep.
        let basal = (75. + 80. * self.invagination + 35. * self.cuticle) as i64;
        if *atp < basal {
            return (
                Some(if *biomass <= 1 {
                    DeathCause::AtpStarvation
                } else {
                    DeathCause::Hypoxia
                }),
                0,
                oxidized,
                0,
            );
        }
        *atp -= basal;
        if disable_actuators {
            return (None, basal, oxidized, 0);
        }
        let mass = self.water_umol as f64 * KG_PER_WATER_UMOL + *biomass as f64 * 30e-9;
        let mut trial = self.gait.clone();
        let cost = trial.step((2. * e.muscle).min(1.), mass, 0.8, 9.81);
        if cost <= *atp {
            *atp -= cost;
            self.gait = trial;
            self.displacement_m = self.gait.center_m;
            self.contact_steps += 1;
            self.muscle_cost_uj += cost;
            return (None, basal + cost, oxidized, cost);
        }
        (None, basal, oxidized, 0)
    }
}
pub(crate) fn heat(n: i64) -> i128 {
    i128::from(n) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn horizontal_momentum_requires_ground_traction() {
        let mut free = ContactGait::new(0.08);
        let mut walking = free.clone();
        let mut resting = free.clone();
        for _ in 0..1000 {
            free.step(0.8, 0.001, 0., 9.81);
            walking.step(0.8, 0.001, 0.8, 9.81);
            resting.step(0., 0.001, 0.8, 9.81);
        }
        assert!(free.center_m.abs() < 1e-6);
        assert!(resting.center_m.abs() < 1e-6);
        assert!(walking.center_m.abs() > walking.length_m * 0.5);
        assert!((walking.normal_n.iter().sum::<f64>() - 0.00981).abs() < 1e-12);
    }
}
