//! Individual-based ecology. Organic inventories are subaccounts of the shared
//! Living pool. Respiration provides the only intracellular ATP income.
pub mod development;
pub mod hull;
pub mod land;
pub mod mechanics;
pub mod reactions;
pub mod senses;
use development::{basal, develop, express, mutate, Expression, Graph};
use mechanics::Mechanics;
use protocol::chemistry::{Ledger, Pool, Species};
use protocol::wire::{Channel, Sample};
use protocol::{draw, DeathCause, Genome, LocalSensoryInput, FREE_CAP};
use reactions::Reaction;
use senses::{optical_response, Predictor};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
const PATCHES: usize = 8;
const PATCH_WIDTH_M: f64 = 0.25;
const BIRTH_MASS: i64 = 24;
const RESPIRATORY_YIELD_UJ: i64 = 150_000;
const CHEMICAL_ENERGY_UJ: i64 = 480_000;
const MAINTENANCE_UJ: i64 = 60_000;
const NODE_MASS: i64 = 2;
const SYNTHESIS_COST_UJ: i64 = 25_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Organism {
    pub id: u64,
    pub parent: u64,
    pub birth_tick: u64,
    pub generation: u32,
    pub genome: Genome,
    pub biomass: i64,
    pub atp_uj: i64,
    pub nodes: usize,
    pub position: [f64; 3],
    pub cell: usize,
    pub land: Option<Box<land::LandState>>,
    pub last_sense: LocalSensoryInput,
    pub brain: Predictor,
    pub mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    fix_residue: [f64; 2],
    ingest_residue: f64,
    oxidized: u64,
    fixed: u64,
    ingested: u64,
    force: f64,
    /// Source tag for proportional allocation of mixotrophic respiration.
    autotrophic_stock: f64,
}
impl Organism {
    fn born(
        id: u64,
        parent: u64,
        tick: u64,
        generation: u32,
        g: Genome,
        position: [f64; 3],
        mass: i64,
        atp: i64,
    ) -> Self {
        let expr = express(&g);
        let graph = develop(&g, 1., 0.);
        Self {
            id,
            parent,
            birth_tick: tick,
            generation,
            genome: g,
            biomass: mass,
            atp_uj: atp,
            nodes: 1,
            position,
            cell: patch(position[0]),
            land: None,
            last_sense: Default::default(),
            brain: Default::default(),
            mechanics: Default::default(),
            graph,
            expr,
            fix_residue: [0.; 2],
            ingest_residue: 0.,
            oxidized: 0,
            fixed: 0,
            ingested: 0,
            force: 0.,
            autotrophic_stock: mass as f64,
        }
    }
    pub fn developmental_nodes(&self) -> usize {
        self.graph.nodes.len()
    }
    pub fn phenotype(&self) -> [f64; 6] {
        [
            self.nodes as f64,
            self.expr.photo,
            self.expr.chemo,
            self.expr.gut,
            self.expr.muscle,
            self.expr.neural,
        ]
    }
}
fn patch(x: f64) -> usize {
    ((x.rem_euclid(PATCHES as f64 * PATCH_WIDTH_M) / PATCH_WIDTH_M) as usize).min(PATCHES - 1)
}
fn unit(r: u64) -> f64 {
    (r >> 11) as f64 / 9007199254740992.
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeathRecord {
    pub tick: u64,
    pub id: u64,
    pub cause: DeathCause,
    pub biomass: i64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Life {
    pub seed: u64,
    pub mutations_enabled: bool,
    pub mutation_rate: f64,
    pub photon_ratio: f64,
    pub detritus_ratio: f64,
    pub depletion_radius_m: f64,
    pub organisms: Vec<Organism>,
    pub recent_deaths: VecDeque<DeathRecord>,
    pub mutations: u64,
    pub births: u64,
    pub deaths: u64,
    pub gross_fixed: u64,
    pub respired: u64,
    pub ingested: u64,
    pub spent_uj: i128,
    pub respiratory_heat_uj: i128,
    pub photo_carbon: u64,
    pub chemo_carbon: u64,
    pub autotrophic_respired: f64,
    pub npp_last_interval: f64,
    pub gross_photo_last_interval: u64,
    next_id: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LifeMetrics {
    pub population: usize,
    pub biomass: i64,
    pub births: u64,
    pub deaths: u64,
    pub gross_fixed: u64,
    pub respired: u64,
    pub ingested: u64,
    pub mutations: u64,
    pub max_nodes: usize,
    pub disparity: f64,
    pub neural_variance: f64,
    pub heterotroph_count: usize,
    pub autotroph_count: usize,
    pub max_generation: u32,
    pub photo_carbon: u64,
    pub chemo_carbon: u64,
    pub stored_atp_uj: i128,
    pub spent_uj: i128,
    pub respiratory_heat_uj: i128,
    pub autotrophic_respired: f64,
    pub npp_last_interval: f64,
    pub gross_photo_last_interval: u64,
}
impl Life {
    pub fn new(seed: u64, ledger: &mut Ledger) -> Self {
        let mut life = Self {
            seed,
            mutations_enabled: true,
            mutation_rate: 0.04,
            photon_ratio: 3.5,
            detritus_ratio: 20.,
            depletion_radius_m: 0.01,
            organisms: Vec::new(),
            recent_deaths: VecDeque::new(),
            mutations: 0,
            births: 0,
            deaths: 0,
            gross_fixed: 0,
            respired: 0,
            ingested: 0,
            spent_uj: 0,
            respiratory_heat_uj: 0,
            photo_carbon: 0,
            chemo_carbon: 0,
            autotrophic_respired: 0.,
            npp_last_interval: 0.,
            gross_photo_last_interval: 0,
            next_id: 1,
        };
        for i in 0..PATCHES {
            let vent = i >= PATCHES / 2;
            let r = if vent {
                Reaction::Chemo
            } else {
                Reaction::Photosynthesis
            };
            let factor = if vent { 2 } else { 1 };
            let mass = r
                .react(ledger, BIRTH_MASS / factor)
                .expect("bounded seeding")
                * factor;
            if vent {
                life.chemo_carbon += mass as u64;
            } else {
                life.photo_carbon += mass as u64;
            }
            life.gross_fixed += mass as u64;
            if mass == 0 {
                continue;
            }
            let x = (i as f64 + 0.5) * PATCH_WIDTH_M;
            life.organisms.push(Organism::born(
                life.next_id,
                0,
                0,
                0,
                basal(vent),
                [x, 0., 0.],
                mass,
                0,
            ));
            life.next_id += 1;
        }
        life
    }
    /// Fork-only competition. Two matched pairs of propagules draw their tissue
    /// from existing detritus and excess living reserves. Oxidation of one
    /// additional organic unit per founder pays for synthesis and initial ATP.
    pub fn introduce_assay_pair(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        historical: &Genome,
        contemporary: &Genome,
    ) -> Result<[[u64; 2]; 2], &'static str> {
        const TOTAL: i64 = 4;
        if self.organisms.len() + TOTAL as usize > FREE_CAP {
            return Err("organism pool full");
        }
        let next = self
            .next_id
            .checked_add(TOTAL as u64)
            .ok_or("organism ID overflow")?;
        let required = TOTAL * (BIRTH_MASS + 1);
        let external = required.min(ledger.amount(Pool::Detritus, Species::Organic));
        let mut outstanding = required - external;
        let mut donors = Vec::new();
        let mut fixed_tag = 0.;
        for (i, organism) in self.organisms.iter().enumerate() {
            if outstanding == 0 {
                break;
            }
            if organism.land.is_some() {
                continue;
            }
            let reserve = (organism.biomass - NODE_MASS * organism.nodes as i64 - 2).max(0);
            let amount = outstanding.min(reserve);
            if amount == 0 {
                continue;
            }
            let tagged = amount as f64
                * (organism.autotrophic_stock / organism.biomass as f64).clamp(0., 1.);
            fixed_tag += tagged;
            outstanding -= amount;
            donors.push((i, amount, tagged));
        }
        if outstanding > 0 {
            return Err("insufficient uncommitted organic material for matched founders");
        }
        ledger.post(&[
            (Pool::Detritus, Species::Organic, -external),
            (Pool::Living, Species::Organic, external - TOTAL),
            (Pool::Ocean, Species::O2, -TOTAL),
            (Pool::Ocean, Species::Co2, TOTAL),
            (Pool::Ocean, Species::Water, TOTAL),
            (Pool::Ocean, Species::Np, TOTAL),
        ])?;
        for (i, amount, tagged) in donors {
            self.organisms[i].biomass -= amount;
            self.organisms[i].autotrophic_stock -= tagged;
        }
        let fraction = fixed_tag / required as f64;
        self.respired += TOTAL as u64;
        self.autotrophic_respired += fraction * TOTAL as f64;
        self.respiratory_heat_uj +=
            i128::from(TOTAL) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
        self.spent_uj += i128::from(TOTAL) * i128::from(SYNTHESIS_COST_UJ);
        let mut founders = [[0; 2]; 2];
        for (index, (cohort, site)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
            let genome = if cohort == 0 {
                historical
            } else {
                contemporary
            };
            let x = if site == 0 {
                1.5 * PATCH_WIDTH_M
            } else {
                6.5 * PATCH_WIDTH_M
            };
            let id = self.next_id + index as u64;
            let mut o = Organism::born(
                id,
                0,
                tick,
                0,
                genome.clone(),
                [x, 0., 0.],
                BIRTH_MASS,
                RESPIRATORY_YIELD_UJ - SYNTHESIS_COST_UJ,
            );
            o.autotrophic_stock = BIRTH_MASS as f64 * fraction;
            self.organisms.push(o);
            founders[cohort][site] = id;
        }
        self.next_id = next;
        Ok(founders)
    }
    /// Introduce an explicitly labeled laboratory animal into a fork. It uses
    /// the universal graph grammar; reserved water and organic tissue are
    /// debited together, so a funding failure cannot leave a partial animal.
    pub fn install_terrestrial_fixture(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        cell: usize,
    ) -> Result<u64, &'static str> {
        if self.terrestrial_cell().is_some() || self.individual_count() >= FREE_CAP {
            return Err("fixture pool full");
        }
        let next = self.next_id.checked_add(1).ok_or("organism id overflow")?;
        let mut genome = basal(false);
        genome.loci[0].weights = [1000, 0, 0, 19000, 2000, 13000, 16000, 14500];
        genome.loci[1].weights[5] = 31_500;
        genome.loci[1].weights[7] = 30_000;
        let mut o = Organism::born(
            self.next_id,
            0,
            tick,
            0,
            genome,
            [0.; 3],
            land::INITIAL_ORGANIC,
            0,
        );
        o.nodes = o.graph.nodes.len();
        for _ in 0..o.nodes {
            o.mechanics.append(&o.graph, [0.; 3]);
        }
        o.land = Some(Box::new(land::LandState::new(&o, cell)));
        o.cell = cell;
        let n = land::INITIAL_ORGANIC;
        let w = land::INITIAL_WATER;
        ledger.post(&[
            (Pool::Ocean, Species::Co2, -n),
            (Pool::Ocean, Species::Water, -n),
            (Pool::Ocean, Species::Np, -n),
            (Pool::Living, Species::Organic, n),
            (Pool::Ocean, Species::O2, n),
            (Pool::Fresh, Species::Water, -w),
            (Pool::Living, Species::Water, w),
        ])?;
        let id = self.next_id;
        self.next_id = next;
        self.photo_carbon += n as u64;
        self.gross_fixed += n as u64;
        self.organisms.push(o);
        Ok(id)
    }
    pub fn terrestrial_cell(&self) -> Option<usize> {
        self.organisms
            .iter()
            .find_map(|o| o.land.as_ref().map(|s| s.cell))
    }
    pub fn set_terrestrial_weather(
        &mut self,
        rain_umol_day: i64,
        runoff_umol_day: i64,
        cell_area_m2: f64,
        temperature_k: f64,
    ) {
        for o in &mut self.organisms {
            if let Some(s) = &mut o.land {
                s.weather(rain_umol_day, runoff_umol_day, cell_area_m2, temperature_k);
            }
        }
    }
    pub fn water_total(&self) -> i64 {
        self.organisms
            .iter()
            .filter_map(|o| o.land.as_ref().map(|s| s.water_umol))
            .sum()
    }
    pub fn organic_total(&self) -> i64 {
        self.organisms.iter().map(|o| o.biomass).sum()
    }
    pub fn individual_count(&self) -> usize {
        self.organisms.len()
    }
    pub fn metrics(&self) -> LifeMetrics {
        let n = self.organisms.len().max(1) as f64;
        let mut mean = [0.; 6];
        let mut second = [0.; 6];
        let mut brain = 0.;
        let mut brain2 = 0.;
        let mut heterotroph_count = 0;
        let mut autotroph_count = 0;
        for o in &self.organisms {
            for (i, v) in o.phenotype().into_iter().enumerate() {
                mean[i] += v / n;
                second[i] += v * v / n;
            }
            brain += o.brain.state / n;
            brain2 += o.brain.state * o.brain.state / n;
            if o.ingested > o.fixed {
                heterotroph_count += 1;
            } else if o.fixed > 0 {
                autotroph_count += 1;
            }
        }
        LifeMetrics {
            population: self.individual_count(),
            biomass: self.organic_total(),
            births: self.births,
            deaths: self.deaths,
            gross_fixed: self.gross_fixed,
            respired: self.respired,
            ingested: self.ingested,
            mutations: self.mutations,
            max_nodes: self.organisms.iter().map(|o| o.nodes).max().unwrap_or(0),
            disparity: mean
                .iter()
                .zip(second)
                .map(|(m, s)| (s - m * m).max(0.))
                .sum(),
            neural_variance: (brain2 - brain * brain).max(0.),
            heterotroph_count,
            autotroph_count,
            max_generation: self
                .organisms
                .iter()
                .map(|o| o.generation)
                .max()
                .unwrap_or(0),
            photo_carbon: self.photo_carbon,
            chemo_carbon: self.chemo_carbon,
            stored_atp_uj: self.organisms.iter().map(|o| o.atp_uj as i128).sum(),
            spent_uj: self.spent_uj,
            respiratory_heat_uj: self.respiratory_heat_uj,
            autotrophic_respired: self.autotrophic_respired,
            npp_last_interval: self.npp_last_interval,
            gross_photo_last_interval: self.gross_photo_last_interval,
        }
    }
    pub fn samples(&self, channel: Channel) -> Vec<Sample> {
        self.organisms
            .iter()
            .take(128)
            .filter_map(|o| {
                let id = u32::try_from(o.id).ok()?;
                let value = match channel {
                    Channel::Macro => o.nodes as f64,
                    Channel::Acoustic => libm::sqrt(
                        o.last_sense
                            .sound_lr
                            .iter()
                            .flatten()
                            .map(|p| p * p)
                            .sum::<f64>()
                            / 16.,
                    ),
                    Channel::Predictive => o.brain.error,
                    _ => return None,
                };
                Some(Sample { id, value })
            })
            .collect()
    }
    /// The global driver supplies transmitted PAR (relative to a clear sky)
    /// and ambient temperature (K). The column computes local interception,
    /// resource depletion, and receptor outputs before calling a controller.
    pub fn tick(&mut self, tick: u64, ledger: &mut Ledger, par: f64, temperature_k: f64) {
        assert!(par.is_finite() && temperature_k.is_finite());
        if tick % 8 == 0 {
            self.ecology_step(tick, ledger, par.max(0.), temperature_k);
        }
        for o in &mut self.organisms {
            if let Some(state) = &mut o.land {
                let (cause, spent, oxidized) =
                    state.step(&mut o.biomass, &mut o.atp_uj, &o.expr, ledger);
                self.respired += oxidized as u64;
                self.autotrophic_respired += oxidized as f64;
                self.spent_uj += spent as i128;
                self.respiratory_heat_uj += land::heat(oxidized);
                o.position[0] = state.displacement_m;
                o.last_sense.temperature_k = state.temperature_k;
                o.last_sense.reserves = o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64;
                o.last_sense.strain = (state.gait.separation_m / state.gait.length_m) - 1.;
                if let Some(cause) = cause {
                    ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                        .expect("land organic partition");
                    ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, state.water_umol)
                        .expect("land water partition");
                    self.recent_deaths.push_back(DeathRecord {
                        tick,
                        id: o.id,
                        cause,
                        biomass: o.biomass,
                    });
                    if self.recent_deaths.len() > 256 {
                        self.recent_deaths.pop_front();
                    }
                    self.deaths += 1;
                    self.spent_uj += o.atp_uj as i128;
                    o.atp_uj = 0;
                    o.biomass = 0;
                    state.water_umol = 0;
                }
                continue;
            }
            if o.expr.neural > 0. && o.atp_uj > 0 {
                if (o.id.wrapping_add(tick)) % 4 == 0 {
                    let old = o.brain.action;
                    o.brain.observe(&o.last_sense, old, 0.025, o.expr.neural);
                    // Electrical computation dissipates energy even with no muscle.
                    let cost = o.atp_uj.min(20);
                    o.atp_uj -= cost;
                    self.spent_uj += cost as i128;
                }
            }
            if o.nodes > 1 && o.expr.muscle > 0. {
                let target = o.brain.action * o.expr.muscle;
                let desired = (target.abs() * 1000.) as i64;
                let cost = o.atp_uj.min(desired);
                let gain = if desired > 0 {
                    cost as f64 / desired as f64
                } else {
                    0.
                };
                o.atp_uj -= cost;
                self.spent_uj += cost as i128;
                o.force = target * gain;
                o.mechanics.step(&o.graph, o.force, 0.001, [0.; 3]);
                o.position = o.mechanics.center();
                o.cell = patch(o.position[0]);
            }
        }
        self.organisms.retain(|o| o.biomass > 0);
    }
    fn ecology_step(&mut self, tick: u64, ledger: &mut Ledger, par: f64, temp: f64) {
        self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        let mut crowd = [0.; PATCHES];
        for o in &self.organisms {
            if o.land.is_none() {
                crowd[o.cell] += o.biomass as f64 / BIRTH_MASS as f64;
            }
        }
        let before = self.gross_fixed;
        let photo_before = self.photo_carbon;
        let resp_before = self.autotrophic_respired;
        let mut newborns = Vec::new();
        let cap = FREE_CAP - self.organisms.len();
        for o in &mut self.organisms {
            if o.land.is_some() {
                continue;
            }
            // Finite patch aperture and overlapping diffusive boundary layers.
            let shading = 1. / (1. + crowd[o.cell] * self.depletion_radius_m / PATCH_WIDTH_M * 2.);
            let x = (o.cell as f64 + 0.5) / PATCHES as f64;
            let vent_activity = 0.1 + 0.9 * x * x;
            let light = par * (1. - 0.5 * x) * shading;
            let usable = (libm::exp(-((temp - 291.) / 22.).powi(2))).clamp(0., 1.);
            let photo = o.expr.photo
                * light
                * self.photon_ratio
                * usable
                * (MAINTENANCE_UJ as f64 / RESPIRATORY_YIELD_UJ as f64);
            let chemo = o.expr.chemo
                * vent_activity
                * shading
                * 3.5
                * usable
                * (MAINTENANCE_UJ as f64 / RESPIRATORY_YIELD_UJ as f64);
            // Fractional intercepted flux is carried forward before quantization.
            for (i, rate, r, factor) in [
                (0, photo, Reaction::Photosynthesis, 1),
                (1, chemo, Reaction::Chemo, 2),
            ] {
                o.fix_residue[i] += rate / factor as f64;
                let want = o.fix_residue[i] as i64;
                o.fix_residue[i] -= want as f64;
                if want > 0 {
                    let produced = r.react(ledger, want).expect("small bounded fixation") * factor;
                    o.biomass += produced;
                    o.autotrophic_stock += produced as f64;
                    o.fixed += produced as u64;
                    self.gross_fixed += produced as u64;
                    if i == 0 {
                        self.photo_carbon += produced as u64
                    } else {
                        self.chemo_carbon += produced as u64
                    }
                }
            }
            o.ingest_residue += o.expr.gut * self.detritus_ratio * shading;
            let want = o.ingest_residue as i64;
            o.ingest_residue -= want as f64;
            let intake = want.min(ledger.amount(Pool::Detritus, Species::Organic));
            if intake > 0 {
                ledger
                    .transfer(Pool::Detritus, Pool::Living, Species::Organic, intake)
                    .expect("limited detrital uptake");
                o.biomass += intake;
                o.ingested += intake as u64;
                self.ingested += intake as u64;
            }
            let maintenance = MAINTENANCE_UJ + 1200 * (o.nodes as i64 - 1);
            if o.atp_uj < maintenance + SYNTHESIS_COST_UJ && o.biomass > o.nodes as i64 * NODE_MASS
            {
                let n = Reaction::Respiration
                    .react(ledger, 1)
                    .expect("bounded respiration");
                let source = (o.autotrophic_stock / o.biomass as f64).clamp(0., 1.) * n as f64;
                self.autotrophic_respired += source;
                o.autotrophic_stock -= source;
                o.biomass -= n;
                o.oxidized += n as u64;
                self.respired += n as u64;
                o.atp_uj += n * RESPIRATORY_YIELD_UJ;
                self.respiratory_heat_uj +=
                    (n * (CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ)) as i128;
            }
            let paid = o.atp_uj.min(maintenance);
            o.atp_uj -= paid;
            self.spent_uj += paid as i128;
            let cause = if paid < maintenance {
                Some(DeathCause::AtpStarvation)
            } else if o.oxidized > 500 {
                Some(DeathCause::Senescence)
            } else {
                None
            };
            if let Some(cause) = cause {
                ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                    .expect("organism inventory");
                self.recent_deaths.push_back(DeathRecord {
                    tick,
                    id: o.id,
                    cause,
                    biomass: o.biomass,
                });
                if self.recent_deaths.len() > 256 {
                    self.recent_deaths.pop_front();
                }
                self.deaths += 1;
                self.spent_uj += o.atp_uj as i128;
                o.atp_uj = 0;
                o.biomass = 0;
                continue;
            }
            if tick % 32 == 0
                && o.nodes < o.graph.nodes.len()
                && o.biomass > NODE_MASS * (o.nodes as i64 + 1) + 4
                && o.atp_uj >= SYNTHESIS_COST_UJ
            {
                if o.mechanics.pos.is_empty() {
                    o.mechanics.append(&o.graph, o.position);
                }
                o.mechanics.append(&o.graph, o.position);
                o.nodes += 1;
                o.atp_uj -= SYNTHESIS_COST_UJ;
                self.spent_uj += SYNTHESIS_COST_UJ as i128;
            }
            let receptor = o.expr.photo;
            let sensed = optical_response(light, 1., false, receptor);
            o.last_sense.photons = [
                sensed,
                sensed * 0.9,
                sensed * 0.8,
                sensed * 0.55,
                sensed * 0.3,
            ];
            o.last_sense.chemicals[0] = vent_activity * o.expr.chemo;
            o.last_sense.reserves = (o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64).min(1.);
            o.last_sense.temperature_k = temp;
            o.last_sense.strain = o.force;
            if o.biomass >= 2 * BIRTH_MASS + NODE_MASS * (o.nodes as i64 - 1)
                && o.atp_uj >= SYNTHESIS_COST_UJ
                && newborns.len() < cap
            {
                let id = self.next_id;
                self.next_id += 1;
                o.atp_uj -= SYNTHESIS_COST_UJ;
                self.spent_uj += SYNTHESIS_COST_UJ as i128;
                let mass = (o.biomass - NODE_MASS * (o.nodes as i64 - 1)) / 2;
                let atp = o.atp_uj / 2;
                let autotrophic_share = o.autotrophic_stock * (mass as f64 / o.biomass as f64);
                o.autotrophic_stock -= autotrophic_share;
                o.biomass -= mass;
                o.atp_uj -= atp;
                let mut g = o.genome.clone();
                if self.mutations_enabled && mutate(&mut g, self.seed, tick, id, self.mutation_rate)
                {
                    self.mutations += 1;
                }
                let mut pos = o.position;
                pos[0] += (unit(draw(self.seed, tick, id, 3)) - 0.5) * 0.02;
                let mut daughter =
                    Organism::born(id, o.id, tick, o.generation + 1, g, pos, mass, atp);
                daughter.autotrophic_stock = autotrophic_share;
                newborns.push(daughter);
                self.births += 1;
            }
        }
        self.organisms.retain(|o| o.biomass > 0);
        self.organisms.extend(newborns);
        self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        self.npp_last_interval =
            (self.gross_fixed - before) as f64 - (self.autotrophic_respired - resp_before);
        self.gross_photo_last_interval = self.photo_carbon - photo_before;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};
    fn inventory() -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::H2s, Species::Np, Species::Water] {
            a[Pool::Ocean as usize][s as usize] = 10_000_000;
        }
        Ledger::from_stock(a).unwrap()
    }
    #[test]
    fn zero_input_cannot_bootstrap() {
        let mut l = Ledger::default();
        let life = Life::new(0, &mut l);
        assert_eq!(life.individual_count(), 0);
        assert_eq!(life.gross_fixed, 0);
    }
    #[test]
    fn living_subaccounts_and_atp_close() {
        let mut l = inventory();
        let total = l.totals();
        let mut life = Life::new(10, &mut l);
        assert_eq!(life.individual_count(), 8);
        assert!(life.organisms.iter().all(|o| o.nodes == 1 && o.atp_uj == 0));
        for tick in 1..=15000 {
            life.tick(tick, &mut l, 1., 291.);
            if tick % 128 == 0 {
                assert_eq!(
                    l.amount(Pool::Living, Species::Organic),
                    life.organic_total()
                );
                assert_eq!(l.totals(), total);
                let m = life.metrics();
                assert_eq!(
                    m.respired as i128 * RESPIRATORY_YIELD_UJ as i128,
                    m.spent_uj + m.stored_atp_uj
                );
                assert_eq!(
                    m.respiratory_heat_uj,
                    m.respired as i128 * (CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ) as i128
                );
            }
        }
        assert!(
            life.individual_count() > 0
                && life.births > 50
                && life.deaths > 0
                && life.mutations > 0
        );
    }
    #[test]
    fn reproduction_control() {
        let mut l = inventory();
        let mut a = Life::new(42, &mut l);
        a.mutations_enabled = false;
        for t in 1..=10000 {
            a.tick(t, &mut l, 1., 291.);
        }
        assert!(a.births > 20);
        assert_eq!(a.mutations, 0);
        assert!(a.organisms.iter().all(|o| o.nodes == 1));
    }
    #[test]
    fn shadow_reduces_photochemical_input() {
        let mut l = inventory();
        let mut a = Life::new(3, &mut l);
        for t in 1..=1000 {
            a.tick(t, &mut l, 1., 291.);
        }
        let mut b = a.clone();
        let mut twilight = l.clone();
        let prev = a.photo_carbon;
        for t in 1001..=1300 {
            a.tick(t, &mut l, 1., 291.);
            b.tick(t, &mut twilight, 0.1, 291.);
        }
        assert!(a.photo_carbon > prev);
        assert!((b.photo_carbon - prev) as f64 / ((a.photo_carbon - prev) as f64) < 0.5);
        assert_eq!(l.totals(), twilight.totals());
    }
}

#[cfg(test)]
mod terrestrial_tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};
    fn stocks(water: i64) -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Water, Species::Co2, Species::Np] {
            a[Pool::Ocean as usize][s as usize] = 1_000_000;
        }
        a[Pool::Fresh as usize][Species::Water as usize] = water;
        a[Pool::Air as usize][Species::O2 as usize] = 1_000_000;
        a[Pool::Air as usize][Species::Co2 as usize] = 100_000_000;
        Ledger::from_stock(a).unwrap()
    }
    #[test]
    fn failed_install_does_not_create_matter() {
        let mut l = stocks(100);
        let mut life = Life::new(5, &mut l);
        let original = l.clone();
        let count = life.individual_count();
        assert!(life.install_terrestrial_fixture(&mut l, 10, 50).is_err());
        assert_eq!(l, original);
        assert_eq!(life.individual_count(), count);
    }
    #[test]
    fn serializable_land_fork_survives_twenty_thousand_ticks() {
        let mut l = stocks(100_000_000_000);
        let initial = l.totals();
        let mut dry = Life::new(5, &mut l);
        let id = dry.install_terrestrial_fixture(&mut l, 0, 2001).unwrap();
        let mut wet = dry.clone();
        let mut wet_l = l.clone();
        let mut exposed = dry.clone();
        let mut exposed_l = l.clone();
        exposed
            .organisms
            .iter_mut()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_mut()
            .unwrap()
            .cuticle = 0.;
        let mut gills = dry.clone();
        let mut gills_l = l.clone();
        gills
            .organisms
            .iter_mut()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_mut()
            .unwrap()
            .invagination = 0.;
        dry.set_terrestrial_weather(0, 0, 32., 291.);
        wet.set_terrestrial_weather(100_000_000, 100_000_000, 32., 291.);
        let exposed_area = exposed
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap()
            .surface_area_m2;
        for t in 1..=20000 {
            dry.tick(t, &mut l, 1., 291.);
            wet.tick(t, &mut wet_l, 1., 291.);
            exposed.tick(t, &mut exposed_l, 1., 291.);
            gills.tick(t, &mut gills_l, 1., 291.);
            if t == 256 {
                let s = exposed
                    .organisms
                    .iter()
                    .find(|o| o.id == id)
                    .unwrap()
                    .land
                    .as_ref()
                    .unwrap();
                let predicted =
                    mechanics::water_loss(0.002, exposed_area, 0.45, 0., mechanics::DT * 256.)
                        / 18.01528e-9;
                assert!((s.expired_water_umol as f64 / predicted - 1.).abs() < 0.02);
            }
        }
        let a = dry
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap();
        let b = wet
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap();
        assert_eq!(a.age_ticks, 20000);
        assert!(a.displacement_m.abs() > 0.5 * a.gait.length_m);
        assert!(a.respired_umol > 0 && a.muscle_cost_uj > 0 && a.water_umol > 0);
        assert!(
            b.expired_water_umol < a.expired_water_umol
                && b.water_umol > a.water_umol
                && b.received_rain_umol > 0
        );
        assert!(exposed
            .recent_deaths
            .iter()
            .any(|r| r.id == id && r.cause == DeathCause::Desiccation));
        assert!(gills
            .recent_deaths
            .iter()
            .any(|r| r.id == id && r.cause == DeathCause::Hypoxia));
        for (world, ledger) in [
            (&dry, &l),
            (&wet, &wet_l),
            (&exposed, &exposed_l),
            (&gills, &gills_l),
        ] {
            assert_eq!(ledger.totals(), initial);
            assert_eq!(
                world.organic_total(),
                ledger.amount(Pool::Living, Species::Organic)
            );
            assert_eq!(
                world.water_total(),
                ledger.amount(Pool::Living, Species::Water)
            );
            let m = world.metrics();
            assert_eq!(
                m.respired as i128 * RESPIRATORY_YIELD_UJ as i128,
                m.stored_atp_uj + m.spent_uj
            );
        }
    }
}

#[cfg(test)]
mod competition_tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};
    #[test]
    fn founders_are_paired_and_paid() {
        let mut stock = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::Water, Species::Np, Species::H2s] {
            stock[Pool::Ocean as usize][s as usize] = 9000;
        }
        let mut ledger = Ledger::from_stock(stock).unwrap();
        let mut life = Life::new(4, &mut ledger);
        let first = life.organisms[0].genome.clone();
        let other = life.organisms[7].genome.clone();
        let initial = ledger.totals();
        let old = life.metrics();
        let ids = life
            .introduce_assay_pair(&mut ledger, 0, &first, &other)
            .unwrap();
        assert_eq!(life.individual_count(), old.population + 4);
        assert_eq!(ledger.totals(), initial);
        assert_eq!(
            ledger.amount(Pool::Living, Species::Organic),
            life.organic_total()
        );
        assert_eq!(life.organic_total(), old.biomass - 4);
        let new = life.metrics();
        assert_eq!(
            new.spent_uj + new.stored_atp_uj,
            new.respired as i128 * RESPIRATORY_YIELD_UJ as i128
        );
        for index in 0..2 {
            let get = |id: u64| life.organisms.iter().find(|o| o.id == id).unwrap();
            let a = get(ids[0][index]);
            let b = get(ids[1][index]);
            assert_eq!(a.position, b.position);
            assert_eq!(a.genome, first);
            assert_eq!(b.genome, other);
            assert_eq!(a.atp_uj, b.atp_uj);
        }
        let mut empty = Ledger::default();
        let mut few = Life::new(4, &mut empty);
        let before = empty.clone();
        assert!(few
            .introduce_assay_pair(&mut empty, 0, &first, &other)
            .is_err());
        assert_eq!(empty, before);
        assert_eq!(few.individual_count(), 0);
    }
}
