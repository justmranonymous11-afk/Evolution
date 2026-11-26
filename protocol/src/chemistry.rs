//! Integer micromoles. NP is one abstract nutrient equivalent per biomass unit.
//! CaO is the tracked silicate component after spectator silica is eliminated.
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum Species {
    Co2,
    Water,
    O2,
    Organic,
    Ch4,
    H2s,
    So2,
    Acid,
    Feo,
    Fe2o3,
    Np,
    Cao,
    Calcite,
    Ir,
}
pub const SPECIES: usize = 14;
pub const ALL: [Species; SPECIES] = {
    use Species::*;
    [
        Co2, Water, O2, Organic, Ch4, H2s, So2, Acid, Feo, Fe2o3, Np, Cao, Calcite, Ir,
    ]
};
/// Columns are C, H2 equivalents, O atoms, S, Fe, NP, Ca, Ir.
pub const COMPOSITION: [[i64; 8]; SPECIES] = [
    [1, 0, 2, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 2, 0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0, 1, 0, 0],
    [1, 2, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 0, 0, 0],
    [0, 0, 2, 1, 0, 0, 0, 0],
    [0, 1, 4, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 1, 0, 0, 0],
    [0, 0, 3, 0, 2, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 1, 0],
    [1, 0, 3, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 1],
];
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum Pool {
    Air,
    Ocean,
    Fresh,
    Ice,
    Soil,
    Sediment,
    Crust,
    Mantle,
    Living,
    Detritus,
    Props,
    Particles,
    Space,
}
pub const POOLS: usize = 13;
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Ledger {
    stock: [[i64; SPECIES]; POOLS],
}
impl Ledger {
    pub fn from_stock(stock: [[i64; SPECIES]; POOLS]) -> Result<Self, &'static str> {
        if stock.iter().flatten().any(|v| *v < 0) {
            return Err("negative initial stock");
        }
        Ok(Self { stock })
    }
    pub fn amount(&self, p: Pool, s: Species) -> i64 {
        self.stock[p as usize][s as usize]
    }
    pub fn totals(&self) -> [i128; 8] {
        let mut t = [0; 8];
        for p in &self.stock {
            for (i, &n) in p.iter().enumerate() {
                for (a, &k) in t.iter_mut().zip(&COMPOSITION[i]) {
                    *a += n as i128 * k as i128
                }
            }
        }
        t
    }
    pub fn transfer(
        &mut self,
        from: Pool,
        to: Pool,
        s: Species,
        n: i64,
    ) -> Result<(), &'static str> {
        if n < 0 || n > self.amount(from, s) {
            return Err("invalid transfer");
        }
        if from != to {
            let dst = self.amount(to, s).checked_add(n).ok_or("overflow")?;
            self.stock[from as usize][s as usize] -= n;
            self.stock[to as usize][s as usize] = dst
        }
        Ok(())
    }
    /// Validate the entire stoichiometric posting before applying any entry.
    pub fn post(&mut self, changes: &[(Pool, Species, i64)]) -> Result<(), &'static str> {
        let mut entries = std::collections::BTreeMap::new();
        let mut drift = [0i128; 8];
        for &(p, s, q) in changes {
            *entries.entry((p, s)).or_insert(0i128) += q as i128;
            for (d, &a) in drift.iter_mut().zip(&COMPOSITION[s as usize]) {
                *d += a as i128 * q as i128
            }
        }
        if drift != [0; 8] {
            return Err("unbalanced reaction");
        }
        for (&(p, s), &v) in &entries {
            if !(0..=i64::MAX as i128).contains(&(self.amount(p, s) as i128 + v)) {
                return Err("stock out of range");
            }
        }
        for ((p, s), v) in entries {
            self.stock[p as usize][s as usize] = (self.amount(p, s) as i128 + v) as i64
        }
        Ok(())
    }
}
