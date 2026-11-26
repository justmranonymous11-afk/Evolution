//! Authoritative serializable state. Observer subscriptions live outside World.
pub mod flux;
pub mod reactions;
use protocol::{chemistry::*, wire::*, SimilarityFrame, TimeScales};
use serde::{Deserialize, Serialize};
use sim_geo::Geo;
use sim_life::Life;
use sim_patho::{ParticleAssay, Prevalence};

pub const CANONICAL_SEED: u64 = 20261126;
#[derive(Clone, Serialize, Deserialize)]
pub struct World {
    pub tick: u64,
    pub seed: u64,
    pub frame: SimilarityFrame,
    pub clocks: TimeScales,
    pub ledger: Ledger,
    pub initial: [i128; 8],
    pub field: flux::Field,
    pub geo: Geo,
    pub life: Life,
    pub particles: ParticleAssay,
    pub prevalence: Prevalence,
}
impl World {
    pub fn new(seed: u64) -> Result<Self, &'static str> {
        let frame = SimilarityFrame::default();
        let clocks = TimeScales::default();
        frame.validate()?;
        clocks.validate()?;
        let geo = Geo::new(seed);
        let mut stock = [[0; SPECIES]; POOLS];
        use Pool::*;
        use Species::*;
        for (p, s, n) in [
            (Ocean, Water, sim_geo::ocean_water_umol(&geo)),
            (Ocean, Co2, 10_000_000_000),
            (Ocean, Np, 10_000_000_000),
            (Ocean, H2s, 1_000_000_000),
            (Ocean, Cao, 25_000_000),
            (Ocean, O2, 200_000),
            (Air, Co2, 100_000_000),
            (Air, Ch4, 8_000_000),
            (Air, Water, 2_000_000_000),
            (Air, O2, 1_000_000),
            (Mantle, So2, 100_000_000),
            (Mantle, Co2, 2_000_000_000),
            (Space, Ir, 1_000_000),
            (Crust, Cao, 1_000_000_000),
            (Crust, Feo, 2_000_000_000),
            (Soil, Np, 4096),
        ] {
            stock[p as usize][s as usize] = n
        }
        let mut ledger = Ledger::from_stock(stock)?;
        let initial = ledger.totals();
        let life = Life::new(seed, &mut ledger);
        let field = flux::Field::pulse(0, 4096);
        let world = Self {
            tick: 0,
            seed,
            frame,
            clocks,
            ledger,
            initial,
            field,
            geo,
            life,
            particles: Default::default(),
            prevalence: Default::default(),
        };
        world.audit()?;
        Ok(world)
    }
    pub fn step(&mut self) -> Result<(), &'static str> {
        let t = self.tick.checked_add(1).ok_or("tick overflow")?;
        {
            let _span = tracing::trace_span!("planet").entered();
            self.geo.tick(t, &mut self.ledger)?;
        }
        {
            let _span = tracing::trace_span!("organisms").entered();
            if t % 8 == 0 {
                self.refresh_land_weather(t);
            }
            self.life.tick(
                t,
                &mut self.ledger,
                self.geo.par(t),
                self.geo.temperature_k(),
            );
        }
        if t % 8 == 0 {
            let _span = tracing::trace_span!("l1_flux").entered();
            self.field.step();
        }
        if t % 32 == 0 {
            self.particles.step(t, &mut self.ledger)?;
            self.prevalence.step();
        }
        if t % 1024 == 0 {
            use reactions::Reaction::*;
            for (r, n) in [
                (Methanogenesis, 1),
                (MethaneOxidation, 1),
                (Vent, 1),
                (Calcification, 1),
            ] {
                r.react(&mut self.ledger, n)?;
            }
        }
        self.tick = t;
        Ok(())
    }
    pub fn refresh_land_weather(&mut self, t: u64) {
        if let Some(cell) = self.life.terrestrial_cell() {
            if let Some(site) = self.geo.site(cell, t) {
                let area = sim_geo::mesh::mesh().weight[cell] as f64 / 55_508.;
                self.life.set_terrestrial_weather(
                    site.precipitation_umol_day,
                    site.runoff_umol_day,
                    area,
                    site.temperature_k,
                );
            }
        }
    }
    pub fn advance(&mut self, end: u64) -> Result<(), &'static str> {
        if end < self.tick {
            return Err("cannot rewind in place");
        }
        while self.tick < end {
            self.step()?
        }
        self.audit()
    }
    pub fn audit(&self) -> Result<(), &'static str> {
        self.frame.validate()?;
        self.clocks.validate()?;
        if self.ledger.totals() != self.initial {
            return Err("atomic drift");
        }
        if self.field.amounts.len() != sim_geo::mesh::CELLS * flux::STRATA
            || self.field.mass() != self.ledger.amount(Pool::Soil, Species::Np) as i128
        {
            return Err("spatial nutrient partition");
        }
        if self.life.organic_total() != self.ledger.amount(Pool::Living, Species::Organic) {
            return Err("living organic partition");
        }
        if self.life.water_total() != self.ledger.amount(Pool::Living, Species::Water) {
            return Err("living water partition");
        }
        Ok(())
    }
    pub fn hash(&self) -> Result<String, &'static str> {
        let b = bincode::serialize(self).map_err(|_| "state serialization")?;
        Ok(blake3::hash(&b).to_hex().to_string())
    }
    pub fn samples(&self, ch: Channel, start: usize, count: usize) -> Vec<Sample> {
        let limit = count.min(256);
        match ch {
            Channel::Orbital | Channel::Geology | Channel::Weather => (start
                ..start.saturating_add(limit).min(self.geo.cell_count()))
                .filter_map(|i| {
                    self.geo.site(i, self.tick).map(|s| Sample {
                        id: i as u32,
                        value: match ch {
                            Channel::Orbital => s.temperature_k,
                            Channel::Geology => s.elevation_m,
                            _ => s.precipitation_umol_day as f64,
                        },
                    })
                })
                .collect(),
            Channel::Macro | Channel::Acoustic | Channel::Predictive => self
                .life
                .samples(ch)
                .into_iter()
                .skip(start)
                .take(limit)
                .collect(),
            Channel::Microscopy => self
                .life
                .organisms
                .iter()
                .skip(start)
                .take(limit)
                .filter_map(|o| {
                    u32::try_from(o.id).ok().map(|id| Sample {
                        id,
                        value: o.biomass as f64,
                    })
                })
                .collect(),
        }
    }
}
