//! Sensor operators and local predictive control. Angles and pressures are in
//! body coordinates. All controller inputs are observations or efference copy.
use protocol::LocalSensoryInput;
use serde::{Deserialize, Serialize};

pub fn optical_response(
    radiance: f64,
    axis_dot_ray: f64,
    occluded: bool,
    transmittance: f64,
) -> f64 {
    if occluded {
        return 0.;
    }
    radiance.max(0.) * axis_dot_ray.clamp(0., 1.) * transmittance.clamp(0., 1.)
}
/// Hemispherical normalization is carried into the waveguide at the crossover,
/// so integrated power is continuous on the local spherical/cylindrical interface.
pub fn acoustic_intensity(
    power: f64,
    r: f64,
    depth: f64,
    absorption: f64,
    obstruction_db: f64,
) -> f64 {
    let r = r.max(1e-4);
    let h = depth.max(1e-4);
    let area = 4. * std::f64::consts::PI * r * r.min(h);
    (power.max(0.) / area)
        * libm::exp(-absorption.max(0.) * r)
        * libm::pow(10., -obstruction_db.max(0.) / 10.)
}
pub fn pressure_pa(power: f64, r: f64, depth: f64, loss_db: f64) -> f64 {
    libm::sqrt(1000. * 1500. * acoustic_intensity(power, r, depth, 0., loss_db))
}
pub fn electro_field(dipole: f64, distance: f64) -> f64 {
    let r = distance.max(1e-4);
    dipole / (r * r * r)
}
pub fn emission_debit(power: f64, seconds: f64, efficiency: f64) -> Option<f64> {
    if ![power, seconds, efficiency].iter().all(|x| x.is_finite())
        || power < 0.
        || seconds < 0.
        || efficiency <= 0.
        || efficiency > 0.1
    {
        return None;
    }
    Some(power * seconds / efficiency)
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Predictor {
    weights: [f64; 4],
    history: [f64; 2],
    pub action: f64,
    pub predicted: f64,
    pub error: f64,
    pub state: f64,
}
impl Predictor {
    pub fn observe(
        &mut self,
        s: &LocalSensoryInput,
        previous_motor: f64,
        eta: f64,
        modulator: f64,
    ) {
        let target = s.photons[0].clamp(-1., 1.);
        let features = [1., self.history[0], self.history[1], previous_motor];
        self.predicted = self
            .weights
            .iter()
            .zip(features)
            .map(|(w, x)| w * x)
            .sum::<f64>()
            .clamp(-1., 1.);
        self.error = target - self.predicted;
        let step = eta.clamp(0., 0.1) * modulator.clamp(0., 1.) * self.error;
        for (w, x) in self.weights.iter_mut().zip(features) {
            *w = (*w + step * x).clamp(-3., 3.);
        }
        self.history = [target, self.history[0]];
        self.state += 0.15
            * (libm::tanh(1.2 * self.state + 0.65 * s.strain - self.error + s.reserves - 0.4)
                - self.state);
        self.action = libm::tanh(self.state + 0.5 * (s.photons[1] - s.photons[2]));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn photons_sounds_electric() {
        assert_eq!(optical_response(10., -1., false, 1.), 0.);
        assert_eq!(optical_response(10., 1., true, 1.), 0.);
        assert_eq!(optical_response(10., 0.5, false, 0.4), 2.);
        assert!(
            (pressure_pa(0.01, 1., 10., 0.) / pressure_pa(0.01, 2., 10., 0.) - 2.).abs() < 1e-12
        );
        assert!(
            (pressure_pa(0.01, 20., 10., 0.) / pressure_pa(0.01, 40., 10., 0.) - libm::sqrt(2.))
                .abs()
                < 1e-12
        );
        assert!(
            (pressure_pa(0.01, 2., 10., 12.) / pressure_pa(0.01, 2., 10., 0.)
                - libm::pow(10., -0.6))
            .abs()
                < 1e-12
        );
        assert_eq!(electro_field(1., 1.) / electro_field(1., 2.), 8.);
        assert_eq!(emission_debit(0.01, 1., 0.1), Some(0.09999999999999999));
    }
    #[test]
    fn periodic_learning_with_ablations() {
        for (eta, m, limit) in [(0.03, 1., 0.5), (0., 1., 0.9), (0.03, 0., 0.9)] {
            let mut brain = Predictor::default();
            let (mut first, mut last) = (0., 0.);
            let mut s = LocalSensoryInput::default();
            for t in 0..20000 {
                s.photons[0] = 0.5 * libm::sin(std::f64::consts::TAU * t as f64 / 32.);
                brain.observe(&s, 0., eta, m);
                if t < 256 {
                    first += brain.error * brain.error;
                }
                if t >= 19744 {
                    last += brain.error * brain.error;
                }
            }
            if eta * m > 0. {
                assert!(last / first <= limit)
            } else {
                assert!(last / first >= limit)
            }
        }
    }
    #[test]
    fn efference_copy_in_unpredictable_replay() {
        let mut a = Predictor::default();
        let mut b = a.clone();
        let mut coupled = 0.;
        let mut disconnected = 0.;
        for t in 0..20000 {
            let command = if protocol::draw(4, t, 0, 0) & 1 == 1 {
                0.4
            } else {
                -0.4
            };
            let mut s = LocalSensoryInput::default();
            s.photons[0] = command;
            a.observe(&s, command, 0.03, 1.);
            b.observe(&s, 0., 0.03, 1.);
            if t > 19000 {
                coupled += a.error * a.error;
                disconnected += b.error * b.error;
            }
        }
        assert!(coupled < 0.5 * disconnected);
    }
}
