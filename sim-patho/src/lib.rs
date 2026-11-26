//! Passive detrital particles for material-residence assays.
//! This state has no infectivity, genome, replication or host association.
use protocol::chemistry::{Ledger, Pool, Species};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ParticleAssay {
    pub released: i64,
    pub settled: i64,
}
impl ParticleAssay {
    pub fn pulse(&mut self, ledger: &mut Ledger, n: i64) -> Result<(), &'static str> {
        let total = self.released.checked_add(n).ok_or("release overflow")?;
        ledger.transfer(Pool::Detritus, Pool::Particles, Species::Organic, n)?;
        self.released = total;
        Ok(())
    }
    pub fn step(&mut self, tick: u64, ledger: &mut Ledger) -> Result<(), &'static str> {
        if tick % 32 != 0 {
            return Ok(());
        }
        let n = ledger.amount(Pool::Particles, Species::Organic);
        if n > 0 {
            let settle = 1 + (n - 1) / 1024;
            let total = self
                .settled
                .checked_add(settle)
                .ok_or("settling overflow")?;
            ledger.transfer(Pool::Particles, Pool::Sediment, Species::Organic, settle)?;
            self.settled = total
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::*;
    #[test]
    fn pulse_returns_all_atoms() {
        let mut s = [[0; SPECIES]; POOLS];
        s[Pool::Detritus as usize][Species::Organic as usize] = 8000;
        let mut l = Ledger::from_stock(s).unwrap();
        let totals = l.totals();
        let mut a = ParticleAssay::default();
        assert!(a.pulse(&mut l, 8001).is_err());
        a.pulse(&mut l, 8000).unwrap();
        for i in 1..200001 {
            a.step(i, &mut l).unwrap()
        }
        assert_eq!(l.totals(), totals);
        assert_eq!(a.settled, 8000);
    }
}

/// Closed, normalized SIRS compartment model under fixed population mixing.
/// Dimensionless prevalence is a population-level estimate. No individual
/// organism is assigned an infection from this state.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Prevalence {
    pub ill: f64,
    pub recovered: f64,
    pub memory: bool,
}
impl Prevalence {
    pub fn pulse(&mut self, fraction: f64) -> Result<(), &'static str> {
        if !fraction.is_finite() || fraction < 0. || fraction > 1. - self.ill - self.recovered {
            return Err("invalid initial fraction");
        }
        self.ill += fraction;
        Ok(())
    }
    pub fn step(&mut self) {
        let susceptible = (1. - self.ill - self.recovered).max(0.);
        let incidence = susceptible * self.ill * 0.021;
        let clearance = self.ill * 0.008;
        let waning = self.recovered * 0.001;
        self.ill += incidence - clearance;
        self.recovered += if self.memory {
            clearance - waning
        } else {
            -waning
        };
    }
}
