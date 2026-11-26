//! Daily mean of the positive part of the solar zenith cosine, integrated
//! from sunrise to sunset. A season is one model year. Phase parameters are
//! idealized orbital cycles, not a reconstruction of Earth's ephemeris.
use std::f64::consts::{PI, TAU};

pub(crate) struct Orbit {
    pub declination: f64,
    pub inverse_distance_squared: f64,
}
impl Orbit {
    pub fn at(season: f64, orbital_year: f64) -> Self {
        let obliquity = 0.41 + 0.022 * libm::cos(TAU * orbital_year / 41000.);
        let perihelion = TAU * orbital_year / 23000.;
        let eccentricity = 0.028 + 0.018 * libm::cos(TAU * orbital_year / 100000.);
        let mean = TAU * season - perihelion;
        let mut eccentric_anomaly = mean;
        for _ in 0..4 {
            let e = eccentric_anomaly;
            eccentric_anomaly -=
                (e - eccentricity * libm::sin(e) - mean) / (1. - eccentricity * libm::cos(e));
        }
        let e = eccentric_anomaly;
        let radius = 1. - eccentricity * libm::cos(e);
        let anomaly = libm::atan2(
            libm::sqrt(1. - eccentricity * eccentricity) * libm::sin(e),
            libm::cos(e) - eccentricity,
        );
        Self {
            declination: libm::asin(libm::sin(obliquity) * libm::sin(anomaly + perihelion)),
            inverse_distance_squared: 1. / (radius * radius),
        }
    }
    pub fn daily_mean(&self, sin_lat: f64, irradiance: f64) -> f64 {
        let a = sin_lat * libm::sin(self.declination);
        let b = libm::sqrt((1. - sin_lat * sin_lat).max(0.)) * libm::cos(self.declination);
        let h = if a >= b {
            PI
        } else if a <= -b {
            0.
        } else {
            libm::acos(-a / b)
        };
        irradiance * self.inverse_distance_squared * (h * a + b * libm::sin(h)) / PI
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn poles_equator_and_spherical_energy_integral() {
        for dec in [-0.42, 0., 0.42] {
            let o = Orbit {
                declination: dec,
                inverse_distance_squared: 1.,
            };
            let n = 10000;
            let avg = (0..n)
                .map(|i| o.daily_mean(2. * (i as f64 + 0.5) / n as f64 - 1., 1.))
                .sum::<f64>()
                / n as f64;
            assert!((avg - 0.25).abs() < 1e-6);
            if dec > 0. {
                assert_eq!(o.daily_mean(-1., 1.), 0.);
                assert!((o.daily_mean(1., 1.) - libm::sin(dec)).abs() < 1e-12)
            }
            if dec == 0. {
                assert!((o.daily_mean(0., 1.) - 1. / PI).abs() < 1e-14)
            }
        }
    }
}
