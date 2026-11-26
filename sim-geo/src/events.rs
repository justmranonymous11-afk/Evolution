//! Optical depths are nondimensional. Ir is moved from the space inventory
//! through atmosphere to strata, independently of the optical-depth scalar.
use protocol::chemistry::{Ledger, Pool, Species};
use serde::{Deserialize, Serialize};
pub const IMPACT_WINDOW: u64 = 256;
pub const LIP_WINDOW: u64 = 98_304;
pub const SETTLING_TICKS: f64 = 49_152.;
pub fn attenuation(tau: f64, mu: f64) -> f64 {
    if mu <= 0. {
        0.
    } else {
        libm::exp(-tau.max(0.) / mu.min(1.))
    }
}
pub fn tsunami_ms(depth_m: f64) -> f64 {
    libm::sqrt(9.81 * depth_m.max(0.))
}
/// Gravity-regime transient crater (Collins et al. 2005). Inputs must be in SI.
/// Valid for the specified scaling law's material/gravity regime.
pub fn transient_crater(
    projectile_m: f64,
    velocity_ms: f64,
    angle_rad: f64,
    density_ratio: f64,
    gravity: f64,
) -> f64 {
    1.161
        * libm::pow(density_ratio, 1. / 3.)
        * libm::pow(projectile_m, 0.78)
        * libm::pow(velocity_ms, 0.44)
        * libm::pow(gravity, -0.22)
        * libm::pow(libm::sin(angle_rad), 1. / 3.)
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Events {
    pub impact: Option<u64>,
    pub lip: Option<u64>,
    pub deposited_ir: i64,
    pub injected_ir: i64,
    pub carbon_quota: Option<i64>,
    pub released_co2: i64,
    pub released_so2: i64,
    pub site: u16,
}
impl Events {
    fn window(tick: u64, start: Option<u64>, width: u64) -> f64 {
        start
            .and_then(|s| tick.checked_sub(s))
            .map_or(0., |t| (t as f64 / width as f64).min(1.))
    }
    // Solution to d(tau)/dt = j - tau/T with constant source over width.
    fn tau(tick: u64, start: Option<u64>, width: u64, settle: f64, integral: f64) -> f64 {
        let Some(age) = start.and_then(|s| tick.checked_sub(s)) else {
            return 0.;
        };
        let rise =
            -(integral * settle / width as f64) * libm::expm1(-(age.min(width) as f64) / settle);
        rise * libm::exp(-(age.saturating_sub(width) as f64) / settle)
    }
    pub fn dust(&self, tick: u64) -> f64 {
        Self::tau(tick, self.impact, IMPACT_WINDOW, SETTLING_TICKS, 2.8)
    }
    pub fn sulfate(&self, tick: u64) -> f64 {
        Self::tau(
            tick,
            self.lip,
            LIP_WINDOW,
            8192.,
            self.released_so2 as f64 / 32_768.,
        )
    }
    pub fn material(&mut self, tick: u64, book: &mut Ledger) -> Result<(), &'static str> {
        use Pool::*;
        use Species::*;
        let ir = (65536. * Self::window(tick, self.impact, IMPACT_WINDOW)) as i64;
        let n = (ir - self.injected_ir).max(0).min(book.amount(Space, Ir));
        if n > 0 {
            book.transfer(Space, Air, Ir, n)?;
            self.injected_ir += n
        }
        let in_air = (self.dust(tick) / 2.8 * 65536.) as i64;
        let n = (self.injected_ir - self.deposited_ir - in_air)
            .max(0)
            .min(book.amount(Air, Ir));
        if n > 0 {
            book.transfer(Air, Sediment, Ir, n)?;
            self.deposited_ir += n
        }
        let f = Self::window(tick, self.lip, LIP_WINDOW);
        let quota = if self.lip.is_some() {
            *self.carbon_quota.get_or_insert_with(|| {
                let mut c = 0i128;
                for p in [
                    Air, Ocean, Fresh, Soil, Sediment, Living, Detritus, Props, Particles,
                ] {
                    for s in [Co2, Organic, Ch4, Calcite] {
                        c += i128::from(book.amount(p, s));
                    }
                }
                (c / 10).min(i128::from(book.amount(Mantle, Co2))) as i64
            })
        } else {
            0
        };
        for (s, total, released) in [
            (Co2, quota, &mut self.released_co2),
            (So2, 262144, &mut self.released_so2),
        ] {
            let n = ((f * total as f64) as i64 - *released)
                .max(0)
                .min(book.amount(Mantle, s));
            if n > 0 {
                book.transfer(Mantle, Air, s, n)?;
                *released += n
            }
        }
        let batch = (book.amount(Air, So2) / 2)
            .min(book.amount(Air, O2))
            .min(book.amount(Ocean, Water) / 2)
            .min(128);
        if batch > 0 {
            book.post(&[
                (Air, So2, -2 * batch),
                (Air, O2, -batch),
                (Ocean, Water, -2 * batch),
                (Ocean, Acid, 2 * batch),
            ])?
        }
        Ok(())
    }
}
