//! Stoichiometrically exact atomic reactions checked by `protocol::chemistry::Ledger`.
use protocol::chemistry::{Ledger, Pool, Species};
use Pool::*;
use Species::*;

#[derive(Clone, Copy, Debug)]
pub enum Reaction {
    Photosynthesis,
    Respiration,
    /// Anaerobic fermentation/methanogenesis from living organic reserve when O2 is depleted:
    /// `2 Living::Organic -> 1 Ocean::Co2 + 1 Air::Ch4 + 2 Ocean::Np` (exact 0 atomic drift!).
    Fermentation,
    /// Aerobic benthic microbial remineralization of labile sediment organic matter:
    /// `1 Detritus::Organic + 1 Ocean::O2 -> 1 Ocean::Co2 + 1 Ocean::Water + 1 Ocean::Np`
    /// (exact 0 atomic drift; released chemical energy dissipates directly as benthic heat).
    DetritusRemin,
    Chemo,
    Vent,
    Subduction,
    Methanogenesis,
    MethaneOxidation,
    AcidRain,
    Calcification,
    Dissolution,
}

impl Reaction {
    pub fn terms(self) -> &'static [(Pool, Species, i64)] {
        use Reaction::*;
        match self {
            Photosynthesis => &[
                (Ocean, Co2, -1),
                (Ocean, Water, -1),
                (Ocean, Np, -1),
                (Living, Organic, 1),
                (Ocean, O2, 1),
            ],
            Respiration => &[
                (Living, Organic, -1),
                (Ocean, O2, -1),
                (Ocean, Co2, 1),
                (Ocean, Water, 1),
                (Ocean, Np, 1),
            ],
            Fermentation => &[
                (Living, Organic, -2),
                (Ocean, Co2, 1),
                (Air, Ch4, 1),
                (Ocean, Np, 2),
            ],
            DetritusRemin => &[
                (Detritus, Organic, -1),
                (Ocean, O2, -1),
                (Ocean, Co2, 1),
                (Ocean, Water, 1),
                (Ocean, Np, 1),
            ],
            Chemo => &[
                (Ocean, Co2, -2),
                (Ocean, H2s, -1),
                (Ocean, Water, -2),
                (Ocean, Np, -2),
                (Living, Organic, 2),
                (Ocean, Acid, 1),
            ],
            Vent => &[
                (Ocean, Acid, -1),
                (Crust, Feo, -8),
                (Ocean, H2s, 1),
                (Crust, Fe2o3, 4),
            ],
            Subduction => &[
                (Crust, Fe2o3, -4),
                (Sediment, Organic, -2),
                (Crust, Feo, 8),
                (Mantle, Co2, 2),
                (Mantle, Water, 2),
                (Mantle, Np, 2),
            ],
            Methanogenesis => &[
                (Detritus, Organic, -2),
                (Ocean, Co2, 1),
                (Air, Ch4, 1),
                (Ocean, Np, 2),
            ],
            MethaneOxidation => &[
                (Air, Ch4, -1),
                (Air, O2, -2),
                (Air, Co2, 1),
                (Air, Water, 2),
            ],
            AcidRain => &[
                (Air, So2, -2),
                (Air, O2, -1),
                (Air, Water, -2),
                (Fresh, Acid, 2),
            ],
            Calcification => &[(Ocean, Cao, -1), (Ocean, Co2, -1), (Sediment, Calcite, 1)],
            Dissolution => &[(Sediment, Calcite, -1), (Ocean, Cao, 1), (Ocean, Co2, 1)],
        }
    }

    pub fn max_extent(self, ledger: &Ledger, requested: i64) -> i64 {
        if requested <= 0 {
            return 0;
        }
        self.terms().iter().fold(requested, |n, &(p, s, q)| {
            if q < 0 {
                n.min(ledger.amount(p, s) / -q)
            } else if q > 0 {
                n.min((i64::MAX - ledger.amount(p, s)).max(0) / q)
            } else {
                n
            }
        })
    }

    pub fn react(self, ledger: &mut Ledger, requested: i64) -> Result<i64, &'static str> {
        if requested < 0 {
            return Err("negative extent");
        }
        let terms = self.terms();
        let extent = terms.iter().fold(requested, |n, &(p, s, q)| {
            if q < 0 {
                n.min(ledger.amount(p, s) / -q)
            } else if q > 0 {
                n.min((i64::MAX - ledger.amount(p, s)).max(0) / q)
            } else {
                n
            }
        });
        if extent == 0 {
            return Ok(0);
        }
        let mut postings = [(Ocean, Co2, 0i64); 6];
        debug_assert!(terms.len() <= postings.len());
        for (slot, &(p, s, q)) in postings.iter_mut().zip(terms.iter()) {
            let scaled = q.checked_mul(extent).ok_or("extent overflow")?;
            *slot = (p, s, scaled);
        }
        ledger.post(&postings[..terms.len()])?;
        Ok(extent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    #[test]
    fn reactions_are_atomic() {
        use Reaction::*;
        let mut l = Ledger::from_stock([[800; SPECIES]; POOLS]).unwrap();
        let a = l.totals();
        for r in [
            Photosynthesis,
            Respiration,
            Fermentation,
            DetritusRemin,
            Chemo,
            Vent,
            Subduction,
            Methanogenesis,
            MethaneOxidation,
            AcidRain,
            Calcification,
            Dissolution,
        ] {
            assert_eq!(r.react(&mut l, 7), Ok(7));
            assert_eq!(a, l.totals());
        }
        let old = l.clone();
        assert!(l.post(&[(Air, Co2, -10000), (Ocean, Co2, 10000)]).is_err());
        assert_eq!(l, old);
        assert!(l.post(&[(Ocean, O2, 1)]).is_err());
        assert_eq!(l, old);
    }
}
