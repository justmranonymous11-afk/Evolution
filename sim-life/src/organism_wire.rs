//! Canonical `b3dbcb4` wire serialization/deserialization for `Organism`.
//! Preserves exact positional `bincode` and named `serde_json` compatibility across GNSC v3/v4/v5
//! checkpoints and canonical `World::hash()` while keeping cache-aligned hot fields in memory.
use crate::brain;
use crate::development::{Expression, Graph};
use crate::land;
use crate::mechanics::{Mechanics, MechanicsV5};
use crate::modal::ModalFlora;
use crate::Organism;
use protocol::{Genome, LocalSensoryInput};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Clone, Debug)]
pub struct OrganismV5(pub Organism);

impl OrganismV5 {
    pub fn from_organism(o: &Organism) -> Self {
        Self(o.clone())
    }

    pub fn into_organism(self) -> Organism {
        self.0
    }
}

#[derive(Serialize)]
struct OrganismV5WireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: MechanicsV5,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
}

#[derive(Deserialize)]
struct OrganismV5WireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: MechanicsV5,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
}

impl Serialize for OrganismV5 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let o = &self.0;
        let mut last_sense = o.brain.last_sense.clone();
        last_sense.contact_force = o.contact_force;
        last_sense.strain = o.strain;
        let wire = OrganismV5WireRef {
            id: o.id,
            parent: o.parent,
            second_parent: o.second_parent,
            birth_tick: o.birth_tick,
            generation: o.generation,
            genome: &o.genome,
            biomass: o.biomass,
            atp_uj: o.atp_uj,
            nodes: o.nodes,
            position: o.position,
            heading_rad: o.heading_rad,
            active_speed_ms: o.active_speed_ms,
            drift_speed_ms: o.drift_speed_ms,
            cell: o.cell,
            land: o.land.as_deref(),
            last_sense,
            brain: o.brain.forebrain.as_wire_ref(&o.cpg, &o.action_vec),
            mechanics: MechanicsV5::from_mechanics(&o.mechanics),
            graph: &o.graph,
            expr: &o.expr,
            chromo_rgba: o.chromo_rgba,
            biolum_rgb: o.biolum_rgb,
            reflectance: o.reflectance,
            vocal_power_w: o.vocal_power_w,
            damage: o.damage,
            gut_fill: o.gut_fill,
            sessile_anchored: o.sessile_anchored,
            oxidized: o.oxidized,
            fermented: o.fermented,
            fixed: o.fixed,
            ingested: o.ingested,
            fix_residue: o.fix_residue,
            ingest_residue_bed: o.ingest_residue_bed,
            ingest_residue_pel: o.ingest_residue_pel,
            force: o.force,
            autotrophic_stock: o.autotrophic_stock,
            modal_sway: o.modal_sway.as_deref(),
            body_water_umol: o.body_water_umol,
            dry_frac_acc: o.dry_frac_acc,
            rain_frac_acc: o.rain_frac_acc,
            terrestrial_ticks: o.terrestrial_ticks,
            bed_disp_acc: o.bed_disp_acc,
            bed_patch_mask: o.bed_patch_mask,
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OrganismV5 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let w = OrganismV5WireOwned::deserialize(deserializer)?;
        let mech = w.mechanics.into_mechanics();
        Ok(Self(OrganismWireOwned::into_organism_with_mech(
            w.id,
            w.parent,
            w.second_parent,
            w.birth_tick,
            w.generation,
            w.genome,
            w.biomass,
            w.atp_uj,
            w.nodes,
            w.position,
            w.heading_rad,
            w.active_speed_ms,
            w.drift_speed_ms,
            w.cell,
            w.land,
            w.last_sense,
            w.brain,
            mech,
            w.graph,
            w.expr,
            w.chromo_rgba,
            w.biolum_rgb,
            w.reflectance,
            w.vocal_power_w,
            w.damage,
            w.gut_fill,
            w.sessile_anchored,
            w.oxidized,
            w.fermented,
            w.fixed,
            w.ingested,
            w.fix_residue,
            w.ingest_residue_bed,
            w.ingest_residue_pel,
            w.force,
            w.autotrophic_stock,
            w.modal_sway,
            w.body_water_umol,
            w.dry_frac_acc,
            w.rain_frac_acc,
            w.terrestrial_ticks,
            w.bed_disp_acc,
            w.bed_patch_mask,
            0.0,
            false,
            crate::senescence_load_from_legacy(w.oxidized, w.fermented),
            0,
            0,
            0,
            false,
            0.0,
            0.0,
        )))
    }
}

/// Binary-compatible bincode layout for format v6/v7 checkpoints prior to Step 1p3-C2
/// (`Organism` without `holdfast_bond_area_m2` and `holdfast_legacy_retention`).
#[derive(Clone, Debug)]
pub struct OrganismV7(pub Organism);

impl OrganismV7 {
    pub fn from_organism(o: &Organism) -> Self {
        Self(o.clone())
    }

    pub fn into_organism(self) -> Organism {
        self.0
    }
}

#[derive(Serialize)]
struct OrganismV7WireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: &'a Mechanics,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
}

#[derive(Deserialize)]
struct OrganismV7WireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
}

impl Serialize for OrganismV7 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let o = &self.0;
        let mut last_sense = o.brain.last_sense.clone();
        last_sense.contact_force = o.contact_force;
        last_sense.strain = o.strain;
        let wire = OrganismV7WireRef {
            id: o.id,
            parent: o.parent,
            second_parent: o.second_parent,
            birth_tick: o.birth_tick,
            generation: o.generation,
            genome: &o.genome,
            biomass: o.biomass,
            atp_uj: o.atp_uj,
            nodes: o.nodes,
            position: o.position,
            heading_rad: o.heading_rad,
            active_speed_ms: o.active_speed_ms,
            drift_speed_ms: o.drift_speed_ms,
            cell: o.cell,
            land: o.land.as_deref(),
            last_sense,
            brain: o.brain.forebrain.as_wire_ref(&o.cpg, &o.action_vec),
            mechanics: &o.mechanics,
            graph: &o.graph,
            expr: &o.expr,
            chromo_rgba: o.chromo_rgba,
            biolum_rgb: o.biolum_rgb,
            reflectance: o.reflectance,
            vocal_power_w: o.vocal_power_w,
            damage: o.damage,
            gut_fill: o.gut_fill,
            sessile_anchored: o.sessile_anchored,
            oxidized: o.oxidized,
            fermented: o.fermented,
            fixed: o.fixed,
            ingested: o.ingested,
            fix_residue: o.fix_residue,
            ingest_residue_bed: o.ingest_residue_bed,
            ingest_residue_pel: o.ingest_residue_pel,
            force: o.force,
            autotrophic_stock: o.autotrophic_stock,
            modal_sway: o.modal_sway.as_deref(),
            body_water_umol: o.body_water_umol,
            dry_frac_acc: o.dry_frac_acc,
            rain_frac_acc: o.rain_frac_acc,
            terrestrial_ticks: o.terrestrial_ticks,
            bed_disp_acc: o.bed_disp_acc,
            bed_patch_mask: o.bed_patch_mask,
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OrganismV7 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let w = OrganismV7WireOwned::deserialize(deserializer)?;
        Ok(Self(OrganismWireOwned::into_organism_with_mech(
            w.id,
            w.parent,
            w.second_parent,
            w.birth_tick,
            w.generation,
            w.genome,
            w.biomass,
            w.atp_uj,
            w.nodes,
            w.position,
            w.heading_rad,
            w.active_speed_ms,
            w.drift_speed_ms,
            w.cell,
            w.land,
            w.last_sense,
            w.brain,
            w.mechanics,
            w.graph,
            w.expr,
            w.chromo_rgba,
            w.biolum_rgb,
            w.reflectance,
            w.vocal_power_w,
            w.damage,
            w.gut_fill,
            w.sessile_anchored,
            w.oxidized,
            w.fermented,
            w.fixed,
            w.ingested,
            w.fix_residue,
            w.ingest_residue_bed,
            w.ingest_residue_pel,
            w.force,
            w.autotrophic_stock,
            w.modal_sway,
            w.body_water_umol,
            w.dry_frac_acc,
            w.rain_frac_acc,
            w.terrestrial_ticks,
            w.bed_disp_acc,
            w.bed_patch_mask,
            0.0,
            false,
            crate::senescence_load_from_legacy(w.oxidized, w.fermented),
            0,
            0,
            0,
            false,
            0.0,
            0.0,
        )))
    }
}

/// Binary-compatible bincode layout for format v8/v9 checkpoints prior to Stage-C
/// persisted senescence fields (`senescence_load_ppm`, `senescence_rem`, `last_senescence_tick`).
#[derive(Clone, Debug)]
pub struct OrganismV9(pub Organism);

impl OrganismV9 {
    pub fn from_organism(o: &Organism) -> Self {
        Self(o.clone())
    }

    pub fn into_organism(self) -> Organism {
        self.0
    }
}

#[derive(Serialize)]
struct OrganismV9WireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: &'a Mechanics,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
    holdfast_bond_area_m2: f64,
    holdfast_legacy_retention: bool,
}

#[derive(Deserialize)]
struct OrganismV9WireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
    #[serde(default)]
    holdfast_bond_area_m2: f64,
    #[serde(default)]
    holdfast_legacy_retention: bool,
}

impl Serialize for OrganismV9 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let o = &self.0;
        let mut last_sense = o.brain.last_sense.clone();
        last_sense.contact_force = o.contact_force;
        last_sense.strain = o.strain;
        let wire = OrganismV9WireRef {
            id: o.id,
            parent: o.parent,
            second_parent: o.second_parent,
            birth_tick: o.birth_tick,
            generation: o.generation,
            genome: &o.genome,
            biomass: o.biomass,
            atp_uj: o.atp_uj,
            nodes: o.nodes,
            position: o.position,
            heading_rad: o.heading_rad,
            active_speed_ms: o.active_speed_ms,
            drift_speed_ms: o.drift_speed_ms,
            cell: o.cell,
            land: o.land.as_deref(),
            last_sense,
            brain: o.brain.forebrain.as_wire_ref(&o.cpg, &o.action_vec),
            mechanics: &o.mechanics,
            graph: &o.graph,
            expr: &o.expr,
            chromo_rgba: o.chromo_rgba,
            biolum_rgb: o.biolum_rgb,
            reflectance: o.reflectance,
            vocal_power_w: o.vocal_power_w,
            damage: o.damage,
            gut_fill: o.gut_fill,
            sessile_anchored: o.sessile_anchored,
            oxidized: o.oxidized,
            fermented: o.fermented,
            fixed: o.fixed,
            ingested: o.ingested,
            fix_residue: o.fix_residue,
            ingest_residue_bed: o.ingest_residue_bed,
            ingest_residue_pel: o.ingest_residue_pel,
            force: o.force,
            autotrophic_stock: o.autotrophic_stock,
            modal_sway: o.modal_sway.as_deref(),
            body_water_umol: o.body_water_umol,
            dry_frac_acc: o.dry_frac_acc,
            rain_frac_acc: o.rain_frac_acc,
            terrestrial_ticks: o.terrestrial_ticks,
            bed_disp_acc: o.bed_disp_acc,
            bed_patch_mask: o.bed_patch_mask,
            holdfast_bond_area_m2: o.holdfast_bond_area_m2,
            holdfast_legacy_retention: o.holdfast_legacy_retention,
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OrganismV9 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let w = OrganismV9WireOwned::deserialize(deserializer)?;
        Ok(Self(OrganismWireOwned::into_organism_with_mech(
            w.id,
            w.parent,
            w.second_parent,
            w.birth_tick,
            w.generation,
            w.genome,
            w.biomass,
            w.atp_uj,
            w.nodes,
            w.position,
            w.heading_rad,
            w.active_speed_ms,
            w.drift_speed_ms,
            w.cell,
            w.land,
            w.last_sense,
            w.brain,
            w.mechanics,
            w.graph,
            w.expr,
            w.chromo_rgba,
            w.biolum_rgb,
            w.reflectance,
            w.vocal_power_w,
            w.damage,
            w.gut_fill,
            w.sessile_anchored,
            w.oxidized,
            w.fermented,
            w.fixed,
            w.ingested,
            w.fix_residue,
            w.ingest_residue_bed,
            w.ingest_residue_pel,
            w.force,
            w.autotrophic_stock,
            w.modal_sway,
            w.body_water_umol,
            w.dry_frac_acc,
            w.rain_frac_acc,
            w.terrestrial_ticks,
            w.bed_disp_acc,
            w.bed_patch_mask,
            w.holdfast_bond_area_m2,
            w.holdfast_legacy_retention,
            crate::senescence_load_from_legacy(w.oxidized, w.fermented),
            0,
            0,
            0,
            false,
            0.0,
            0.0,
        )))
    }
}

#[derive(Clone, Debug)]
pub struct OrganismV11(pub Organism);

impl OrganismV11 {
    pub fn from_organism(o: &Organism) -> Self {
        Self(o.clone())
    }

    pub fn into_organism(self) -> Organism {
        self.0
    }
}

#[derive(Serialize)]
struct OrganismV11WireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: &'a Mechanics,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
    holdfast_bond_area_m2: f64,
    holdfast_legacy_retention: bool,
    senescence_load_ppm: u64,
    senescence_rem: u16,
    last_senescence_tick: u64,
}

#[derive(Deserialize)]
struct OrganismV11WireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
    #[serde(default)]
    holdfast_bond_area_m2: f64,
    #[serde(default)]
    holdfast_legacy_retention: bool,
    #[serde(default)]
    senescence_load_ppm: u64,
    #[serde(default)]
    senescence_rem: u16,
    #[serde(default)]
    last_senescence_tick: u64,
}

impl Serialize for OrganismV11 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let o = &self.0;
        let mut last_sense = o.brain.last_sense.clone();
        last_sense.contact_force = o.contact_force;
        last_sense.strain = o.strain;
        let wire = OrganismV11WireRef {
            id: o.id,
            parent: o.parent,
            second_parent: o.second_parent,
            birth_tick: o.birth_tick,
            generation: o.generation,
            genome: &o.genome,
            biomass: o.biomass,
            atp_uj: o.atp_uj,
            nodes: o.nodes,
            position: o.position,
            heading_rad: o.heading_rad,
            active_speed_ms: o.active_speed_ms,
            drift_speed_ms: o.drift_speed_ms,
            cell: o.cell,
            land: o.land.as_deref(),
            last_sense,
            brain: o.brain.forebrain.as_wire_ref(&o.cpg, &o.action_vec),
            mechanics: &o.mechanics,
            graph: &o.graph,
            expr: &o.expr,
            chromo_rgba: o.chromo_rgba,
            biolum_rgb: o.biolum_rgb,
            reflectance: o.reflectance,
            vocal_power_w: o.vocal_power_w,
            damage: o.damage,
            gut_fill: o.gut_fill,
            sessile_anchored: o.sessile_anchored,
            oxidized: o.oxidized,
            fermented: o.fermented,
            fixed: o.fixed,
            ingested: o.ingested,
            fix_residue: o.fix_residue,
            ingest_residue_bed: o.ingest_residue_bed,
            ingest_residue_pel: o.ingest_residue_pel,
            force: o.force,
            autotrophic_stock: o.autotrophic_stock,
            modal_sway: o.modal_sway.as_deref(),
            body_water_umol: o.body_water_umol,
            dry_frac_acc: o.dry_frac_acc,
            rain_frac_acc: o.rain_frac_acc,
            terrestrial_ticks: o.terrestrial_ticks,
            bed_disp_acc: o.bed_disp_acc,
            bed_patch_mask: o.bed_patch_mask,
            holdfast_bond_area_m2: o.holdfast_bond_area_m2,
            holdfast_legacy_retention: o.holdfast_legacy_retention,
            senescence_load_ppm: o.senescence_load_ppm(),
            senescence_rem: o.senescence_rem(),
            last_senescence_tick: o.last_senescence_tick(),
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OrganismV11 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let w = OrganismV11WireOwned::deserialize(deserializer)?;
        Ok(Self(OrganismWireOwned::into_organism_with_mech(
            w.id,
            w.parent,
            w.second_parent,
            w.birth_tick,
            w.generation,
            w.genome,
            w.biomass,
            w.atp_uj,
            w.nodes,
            w.position,
            w.heading_rad,
            w.active_speed_ms,
            w.drift_speed_ms,
            w.cell,
            w.land,
            w.last_sense,
            w.brain,
            w.mechanics,
            w.graph,
            w.expr,
            w.chromo_rgba,
            w.biolum_rgb,
            w.reflectance,
            w.vocal_power_w,
            w.damage,
            w.gut_fill,
            w.sessile_anchored,
            w.oxidized,
            w.fermented,
            w.fixed,
            w.ingested,
            w.fix_residue,
            w.ingest_residue_bed,
            w.ingest_residue_pel,
            w.force,
            w.autotrophic_stock,
            w.modal_sway,
            w.body_water_umol,
            w.dry_frac_acc,
            w.rain_frac_acc,
            w.terrestrial_ticks,
            w.bed_disp_acc,
            w.bed_patch_mask,
            w.holdfast_bond_area_m2,
            w.holdfast_legacy_retention,
            w.senescence_load_ppm,
            w.senescence_rem,
            w.last_senescence_tick,
            0,
            false,
            0.0,
            0.0,
        )))
    }
}

/// Binary-compatible bincode layout for format v12 checkpoints prior to Step 1 R1
/// (`Organism` without persisted `stroke_prepaid_uj`).
#[derive(Clone, Debug)]
pub struct OrganismV12(pub Organism);

impl OrganismV12 {
    pub fn from_organism(o: &Organism) -> Self {
        Self(o.clone())
    }

    pub fn into_organism(self) -> Organism {
        self.0
    }
}

#[derive(Serialize)]
struct OrganismV12WireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: &'a Mechanics,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
    holdfast_bond_area_m2: f64,
    holdfast_legacy_retention: bool,
    senescence_load_ppm: u64,
    senescence_rem: u16,
    last_senescence_tick: u64,
    dismantled_struct_c: i64,
    unactivated_settling: bool,
    ingest_residue_unified: f64,
}

#[derive(Deserialize)]
struct OrganismV12WireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
    #[serde(default)]
    holdfast_bond_area_m2: f64,
    #[serde(default)]
    holdfast_legacy_retention: bool,
    #[serde(default)]
    senescence_load_ppm: u64,
    #[serde(default)]
    senescence_rem: u16,
    #[serde(default)]
    last_senescence_tick: u64,
    #[serde(default)]
    dismantled_struct_c: i64,
    #[serde(default)]
    unactivated_settling: bool,
    #[serde(default)]
    ingest_residue_unified: f64,
}

impl Serialize for OrganismV12 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let o = &self.0;
        let mut last_sense = o.brain.last_sense.clone();
        last_sense.contact_force = o.contact_force;
        last_sense.strain = o.strain;
        let wire = OrganismV12WireRef {
            id: o.id,
            parent: o.parent,
            second_parent: o.second_parent,
            birth_tick: o.birth_tick,
            generation: o.generation,
            genome: &o.genome,
            biomass: o.biomass,
            atp_uj: o.atp_uj,
            nodes: o.nodes,
            position: o.position,
            heading_rad: o.heading_rad,
            active_speed_ms: o.active_speed_ms,
            drift_speed_ms: o.drift_speed_ms,
            cell: o.cell,
            land: o.land.as_deref(),
            last_sense,
            brain: o.brain.forebrain.as_wire_ref(&o.cpg, &o.action_vec),
            mechanics: &o.mechanics,
            graph: &o.graph,
            expr: &o.expr,
            chromo_rgba: o.chromo_rgba,
            biolum_rgb: o.biolum_rgb,
            reflectance: o.reflectance,
            vocal_power_w: o.vocal_power_w,
            damage: o.damage,
            gut_fill: o.gut_fill,
            sessile_anchored: o.sessile_anchored,
            oxidized: o.oxidized,
            fermented: o.fermented,
            fixed: o.fixed,
            ingested: o.ingested,
            fix_residue: o.fix_residue,
            ingest_residue_bed: o.ingest_residue_bed,
            ingest_residue_pel: o.ingest_residue_pel,
            force: o.force,
            autotrophic_stock: o.autotrophic_stock,
            modal_sway: o.modal_sway.as_deref(),
            body_water_umol: o.body_water_umol,
            dry_frac_acc: o.dry_frac_acc,
            rain_frac_acc: o.rain_frac_acc,
            terrestrial_ticks: o.terrestrial_ticks,
            bed_disp_acc: o.bed_disp_acc,
            bed_patch_mask: o.bed_patch_mask,
            holdfast_bond_area_m2: o.holdfast_bond_area_m2,
            holdfast_legacy_retention: o.holdfast_legacy_retention,
            senescence_load_ppm: o.senescence_load_ppm(),
            senescence_rem: o.senescence_rem(),
            last_senescence_tick: o.last_senescence_tick(),
            dismantled_struct_c: o.dismantled_struct_c,
            unactivated_settling: o.unactivated_settling,
            ingest_residue_unified: o.ingest_residue_unified,
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OrganismV12 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let w = OrganismV12WireOwned::deserialize(deserializer)?;
        Ok(Self(OrganismWireOwned::into_organism_with_mech(
            w.id,
            w.parent,
            w.second_parent,
            w.birth_tick,
            w.generation,
            w.genome,
            w.biomass,
            w.atp_uj,
            w.nodes,
            w.position,
            w.heading_rad,
            w.active_speed_ms,
            w.drift_speed_ms,
            w.cell,
            w.land,
            w.last_sense,
            w.brain,
            w.mechanics,
            w.graph,
            w.expr,
            w.chromo_rgba,
            w.biolum_rgb,
            w.reflectance,
            w.vocal_power_w,
            w.damage,
            w.gut_fill,
            w.sessile_anchored,
            w.oxidized,
            w.fermented,
            w.fixed,
            w.ingested,
            w.fix_residue,
            w.ingest_residue_bed,
            w.ingest_residue_pel,
            w.force,
            w.autotrophic_stock,
            w.modal_sway,
            w.body_water_umol,
            w.dry_frac_acc,
            w.rain_frac_acc,
            w.terrestrial_ticks,
            w.bed_disp_acc,
            w.bed_patch_mask,
            w.holdfast_bond_area_m2,
            w.holdfast_legacy_retention,
            w.senescence_load_ppm,
            w.senescence_rem,
            w.last_senescence_tick,
            w.dismantled_struct_c,
            w.unactivated_settling,
            w.ingest_residue_unified,
            0.0,
        )))
    }
}

#[derive(Clone)]
pub struct OrganismV14(pub Organism);

#[derive(Serialize)]
struct OrganismV14WireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: &'a Mechanics,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
    holdfast_bond_area_m2: f64,
    holdfast_legacy_retention: bool,
    senescence_load_ppm: u64,
    senescence_rem: u16,
    last_senescence_tick: u64,
    dismantled_struct_c: i64,
    unactivated_settling: bool,
    ingest_residue_unified: f64,
    stroke_prepaid_uj: f64,
}

#[derive(Deserialize)]
struct OrganismV14WireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
    #[serde(default)]
    holdfast_bond_area_m2: f64,
    #[serde(default)]
    holdfast_legacy_retention: bool,
    #[serde(default)]
    senescence_load_ppm: u64,
    #[serde(default)]
    senescence_rem: u16,
    #[serde(default)]
    last_senescence_tick: u64,
    #[serde(default)]
    dismantled_struct_c: i64,
    #[serde(default)]
    unactivated_settling: bool,
    #[serde(default)]
    ingest_residue_unified: f64,
    #[serde(default)]
    stroke_prepaid_uj: f64,
}

impl Serialize for OrganismV14 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let o = &self.0;
        let mut last_sense = o.brain.last_sense.clone();
        last_sense.contact_force = o.contact_force;
        last_sense.strain = o.strain;
        let wire = OrganismV14WireRef {
            id: o.id,
            parent: o.parent,
            second_parent: o.second_parent,
            birth_tick: o.birth_tick,
            generation: o.generation,
            genome: &o.genome,
            biomass: o.biomass,
            atp_uj: o.atp_uj,
            nodes: o.nodes,
            position: o.position,
            heading_rad: o.heading_rad,
            active_speed_ms: o.active_speed_ms,
            drift_speed_ms: o.drift_speed_ms,
            cell: o.cell,
            land: o.land.as_deref(),
            last_sense,
            brain: o.brain.forebrain.as_wire_ref(&o.cpg, &o.action_vec),
            mechanics: &o.mechanics,
            graph: &o.graph,
            expr: &o.expr,
            chromo_rgba: o.chromo_rgba,
            biolum_rgb: o.biolum_rgb,
            reflectance: o.reflectance,
            vocal_power_w: o.vocal_power_w,
            damage: o.damage,
            gut_fill: o.gut_fill,
            sessile_anchored: o.sessile_anchored,
            oxidized: o.oxidized,
            fermented: o.fermented,
            fixed: o.fixed,
            ingested: o.ingested,
            fix_residue: o.fix_residue,
            ingest_residue_bed: o.ingest_residue_bed,
            ingest_residue_pel: o.ingest_residue_pel,
            force: o.force,
            autotrophic_stock: o.autotrophic_stock,
            modal_sway: o.modal_sway.as_deref(),
            body_water_umol: o.body_water_umol,
            dry_frac_acc: o.dry_frac_acc,
            rain_frac_acc: o.rain_frac_acc,
            terrestrial_ticks: o.terrestrial_ticks,
            bed_disp_acc: o.bed_disp_acc,
            bed_patch_mask: o.bed_patch_mask,
            holdfast_bond_area_m2: o.holdfast_bond_area_m2,
            holdfast_legacy_retention: o.holdfast_legacy_retention,
            senescence_load_ppm: o.senescence_load_ppm(),
            senescence_rem: o.senescence_rem(),
            last_senescence_tick: o.last_senescence_tick(),
            dismantled_struct_c: o.dismantled_struct_c,
            unactivated_settling: o.unactivated_settling,
            ingest_residue_unified: o.ingest_residue_unified,
            stroke_prepaid_uj: o.stroke_prepaid_uj(),
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for OrganismV14 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let w = OrganismV14WireOwned::deserialize(deserializer)?;
        Ok(Self(OrganismWireOwned::into_organism_with_mech(
            w.id,
            w.parent,
            w.second_parent,
            w.birth_tick,
            w.generation,
            w.genome,
            w.biomass,
            w.atp_uj,
            w.nodes,
            w.position,
            w.heading_rad,
            w.active_speed_ms,
            w.drift_speed_ms,
            w.cell,
            w.land,
            w.last_sense,
            w.brain,
            w.mechanics,
            w.graph,
            w.expr,
            w.chromo_rgba,
            w.biolum_rgb,
            w.reflectance,
            w.vocal_power_w,
            w.damage,
            w.gut_fill,
            w.sessile_anchored,
            w.oxidized,
            w.fermented,
            w.fixed,
            w.ingested,
            w.fix_residue,
            w.ingest_residue_bed,
            w.ingest_residue_pel,
            w.force,
            w.autotrophic_stock,
            w.modal_sway,
            w.body_water_umol,
            w.dry_frac_acc,
            w.rain_frac_acc,
            w.terrestrial_ticks,
            w.bed_disp_acc,
            w.bed_patch_mask,
            w.holdfast_bond_area_m2,
            w.holdfast_legacy_retention,
            w.senescence_load_ppm,
            w.senescence_rem,
            w.last_senescence_tick,
            w.dismantled_struct_c,
            w.unactivated_settling,
            w.ingest_residue_unified,
            w.stroke_prepaid_uj,
        )))
    }
}

#[derive(Serialize)]
struct OrganismWireRef<'a> {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: &'a Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<&'a land::LandState>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireRef<'a>,
    mechanics: &'a Mechanics,
    graph: &'a Graph,
    expr: &'a Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    ingest_residue_bed: f64,
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    modal_sway: Option<&'a ModalFlora>,
    body_water_umol: i64,
    dry_frac_acc: f64,
    rain_frac_acc: f64,
    terrestrial_ticks: u64,
    bed_disp_acc: f64,
    bed_patch_mask: u16,
    holdfast_bond_area_m2: f64,
    holdfast_legacy_retention: bool,
    senescence_load_ppm: u64,
    senescence_rem: u16,
    last_senescence_tick: u64,
    dismantled_struct_c: i64,
    unactivated_settling: bool,
    ingest_residue_unified: f64,
    stroke_prepaid_uj: f64,
    graph_revision: u32,
    actuator_energy: Option<crate::mechanics::ActuatorEnergyWire>,
}

#[derive(Deserialize)]
struct OrganismWireOwned {
    id: u64,
    parent: u64,
    second_parent: u64,
    birth_tick: u64,
    generation: u32,
    genome: Genome,
    biomass: i64,
    atp_uj: i64,
    nodes: usize,
    position: [f64; 3],
    heading_rad: f64,
    active_speed_ms: f64,
    drift_speed_ms: f64,
    cell: usize,
    land: Option<Box<land::LandState>>,
    last_sense: LocalSensoryInput,
    brain: brain::PredictiveForebrainWireOwned,
    mechanics: Mechanics,
    graph: Graph,
    expr: Expression,
    chromo_rgba: [u8; 4],
    biolum_rgb: [u8; 3],
    reflectance: [f64; 5],
    vocal_power_w: f64,
    damage: f64,
    gut_fill: f64,
    sessile_anchored: bool,
    oxidized: u64,
    fermented: u64,
    fixed: u64,
    ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    autotrophic_stock: f64,
    #[serde(default)]
    modal_sway: Option<Box<ModalFlora>>,
    #[serde(default)]
    body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    terrestrial_ticks: u64,
    #[serde(default)]
    bed_disp_acc: f64,
    #[serde(default)]
    bed_patch_mask: u16,
    #[serde(default)]
    holdfast_bond_area_m2: f64,
    #[serde(default)]
    holdfast_legacy_retention: bool,
    #[serde(default)]
    senescence_load_ppm: u64,
    #[serde(default)]
    senescence_rem: u16,
    #[serde(default)]
    last_senescence_tick: u64,
    #[serde(default)]
    dismantled_struct_c: i64,
    #[serde(default)]
    unactivated_settling: bool,
    #[serde(default)]
    ingest_residue_unified: f64,
    #[serde(default)]
    stroke_prepaid_uj: f64,
    graph_revision: u32,
    actuator_energy: Option<crate::mechanics::ActuatorEnergyWire>,
}

impl Serialize for Organism {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut last_sense = self.brain.last_sense.clone();
        last_sense.contact_force = self.contact_force;
        last_sense.strain = self.strain;
        let wire = OrganismWireRef {
            id: self.id,
            parent: self.parent,
            second_parent: self.second_parent,
            birth_tick: self.birth_tick,
            generation: self.generation,
            genome: &self.genome,
            biomass: self.biomass,
            atp_uj: self.atp_uj,
            nodes: self.nodes,
            position: self.position,
            heading_rad: self.heading_rad,
            active_speed_ms: self.active_speed_ms,
            drift_speed_ms: self.drift_speed_ms,
            cell: self.cell,
            land: self.land.as_deref(),
            last_sense,
            brain: self
                .brain
                .forebrain
                .as_wire_ref(&self.cpg, &self.action_vec),
            mechanics: &self.mechanics,
            graph: &self.graph,
            expr: &self.expr,
            chromo_rgba: self.chromo_rgba,
            biolum_rgb: self.biolum_rgb,
            reflectance: self.reflectance,
            vocal_power_w: self.vocal_power_w,
            damage: self.damage,
            gut_fill: self.gut_fill,
            sessile_anchored: self.sessile_anchored,
            oxidized: self.oxidized,
            fermented: self.fermented,
            fixed: self.fixed,
            ingested: self.ingested,
            fix_residue: self.fix_residue,
            ingest_residue_bed: self.ingest_residue_bed,
            ingest_residue_pel: self.ingest_residue_pel,
            force: self.force,
            autotrophic_stock: self.autotrophic_stock,
            modal_sway: self.modal_sway.as_deref(),
            body_water_umol: self.body_water_umol,
            dry_frac_acc: self.dry_frac_acc,
            rain_frac_acc: self.rain_frac_acc,
            terrestrial_ticks: self.terrestrial_ticks,
            bed_disp_acc: self.bed_disp_acc,
            bed_patch_mask: self.bed_patch_mask,
            holdfast_bond_area_m2: self.holdfast_bond_area_m2,
            holdfast_legacy_retention: self.holdfast_legacy_retention,
            senescence_load_ppm: self.senescence_load_ppm(),
            senescence_rem: self.senescence_rem(),
            last_senescence_tick: self.last_senescence_tick(),
            dismantled_struct_c: self.dismantled_struct_c,
            unactivated_settling: self.unactivated_settling,
            ingest_residue_unified: self.ingest_residue_unified,
            stroke_prepaid_uj: self.stroke_prepaid_uj(),
            graph_revision: self.graph.revision,
            actuator_energy: self
                .mechanics
                .actuator_energy_wire(&self.graph, self.nodes)
                .map_err(serde::ser::Error::custom)?,
        };
        wire.serialize(serializer)
    }
}

impl OrganismWireOwned {
    #[allow(clippy::too_many_arguments)]
    fn into_organism_with_mech(
        id: u64,
        parent: u64,
        second_parent: u64,
        birth_tick: u64,
        generation: u32,
        genome: Genome,
        biomass: i64,
        atp_uj: i64,
        nodes: usize,
        position: [f64; 3],
        heading_rad: f64,
        active_speed_ms: f64,
        drift_speed_ms: f64,
        cell: usize,
        land: Option<Box<land::LandState>>,
        last_sense: LocalSensoryInput,
        brain_wire: brain::PredictiveForebrainWireOwned,
        mechanics: Mechanics,
        graph: Graph,
        expr: Expression,
        chromo_rgba: [u8; 4],
        biolum_rgb: [u8; 3],
        reflectance: [f64; 5],
        vocal_power_w: f64,
        damage: f64,
        gut_fill: f64,
        sessile_anchored: bool,
        oxidized: u64,
        fermented: u64,
        fixed: u64,
        ingested: u64,
        fix_residue: [f64; 2],
        ingest_residue_bed: f64,
        ingest_residue_pel: f64,
        force: f64,
        autotrophic_stock: f64,
        modal_sway: Option<Box<ModalFlora>>,
        body_water_umol: i64,
        dry_frac_acc: f64,
        rain_frac_acc: f64,
        terrestrial_ticks: u64,
        bed_disp_acc: f64,
        bed_patch_mask: u16,
        holdfast_bond_area_m2: f64,
        holdfast_legacy_retention: bool,
        senescence_load_ppm: u64,
        senescence_rem: u16,
        last_senescence_tick: u64,
        dismantled_struct_c: i64,
        unactivated_settling: bool,
        ingest_residue_unified: f64,
        stroke_prepaid_uj: f64,
    ) -> Organism {
        let (cpg, forebrain) = brain_wire.into_parts();
        let action_vec = forebrain.action_vec();
        let contact_force = last_sense.contact_force;
        let strain = last_sense.strain;
        let clean_prepaid = if stroke_prepaid_uj.is_finite() {
            stroke_prepaid_uj.clamp(0.0, 1.0 - 1.0e-12)
        } else {
            0.0
        };
        let brain = Box::new(brain::BrainAndSense {
            forebrain,
            last_sense,
            senescence_load_ppm,
            last_senescence_tick,
            senescence_rem,
            rest_pose: Default::default(),
        });
        let mut o = Organism {
            cell,
            id,
            atp_uj,
            nodes,
            vocal_power_w,
            land,
            modal_sway,
            sessile_anchored,
            biolum_rgb,
            chromo_rgba,
            expr,
            position,
            biomass,
            heading_rad,
            force,
            reflectance,
            cached_opt_r_est: 0.0,
            cached_sin_h: 0.0,
            cached_cos_h: 0.0,
            cached_sincos_bits: 0,
            cached_sincos_valid: false,
            cached_expr_bits: (0, 0),
            cached_neural_rec: 0.0,
            cached_muscle_gain: 0.0,
            cached_expr_valid: false,
            cpg,
            action_vec,
            contact_force,
            strain,
            stroke_prepaid_uj: clean_prepaid,
            brain,
            mechanics,
            graph,
            active_speed_ms,
            fluid_slip_ms: 0.0,
            drift_speed_ms,
            last_vz_ms: 0.0,
            step_vel_ms: [0.0; 3],
            step_old_cell: 0,
            step_p0: [0.0; 3],
            step_solve_z0: 0.0,
            step_exit_p: [0.0; 3],
            step_entry_p: [0.0; 3],
            step_t_cross: 0.0,
            step_crossed: false,
            step_boundary_blocked: false,
            damage,
            gut_fill,
            bed_disp_acc,
            bed_patch_mask,
            cached_root_r_p: 0.0,
            cached_optical_span_m: 0.0,
            cached_canopy_height_m: 0.0,
            cached_built_lipid: 0.0,
            cached_built_gut_bar: 0.0,
            cached_uv_shield: 0.0,
            cached_biomech_valid: false,
            cached_density_key: (0, 0, 0, 0),
            cached_density_radius: (0.0, 0.0),
            genome: Box::new(genome),
            parent,
            second_parent,
            birth_tick,
            generation,
            oxidized,
            fermented,
            fixed,
            ingested,
            fix_residue,
            ingest_residue_bed,
            ingest_residue_pel,
            ingest_residue_unified,
            autotrophic_stock,
            dismantled_struct_c,
            unactivated_settling,
            graph_matches_genome: false,
            body_water_umol,
            dry_frac_acc,
            rain_frac_acc,
            terrestrial_ticks,
            holdfast_bond_area_m2,
            holdfast_legacy_retention,
        };
        // Nothing else fills these before the next structural change, so a resumed world would
        // recompute them for every body on every tick.
        o.refresh_graph_scalars();
        o
    }
}

impl<'de> Deserialize<'de> for Organism {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = OrganismWireOwned::deserialize(deserializer)?;
        let mut graph = wire.graph;
        graph.revision = wire.graph_revision;
        let mut mechanics = wire.mechanics;
        if let Some(ae) = wire.actuator_energy {
            mechanics
                .restore_actuator_energy_wire(ae, &graph, wire.nodes)
                .map_err(serde::de::Error::custom)?;
        }
        Ok(OrganismWireOwned::into_organism_with_mech(
            wire.id,
            wire.parent,
            wire.second_parent,
            wire.birth_tick,
            wire.generation,
            wire.genome,
            wire.biomass,
            wire.atp_uj,
            wire.nodes,
            wire.position,
            wire.heading_rad,
            wire.active_speed_ms,
            wire.drift_speed_ms,
            wire.cell,
            wire.land,
            wire.last_sense,
            wire.brain,
            mechanics,
            graph,
            wire.expr,
            wire.chromo_rgba,
            wire.biolum_rgb,
            wire.reflectance,
            wire.vocal_power_w,
            wire.damage,
            wire.gut_fill,
            wire.sessile_anchored,
            wire.oxidized,
            wire.fermented,
            wire.fixed,
            wire.ingested,
            wire.fix_residue,
            wire.ingest_residue_bed,
            wire.ingest_residue_pel,
            wire.force,
            wire.autotrophic_stock,
            wire.modal_sway,
            wire.body_water_umol,
            wire.dry_frac_acc,
            wire.rain_frac_acc,
            wire.terrestrial_ticks,
            wire.bed_disp_acc,
            wire.bed_patch_mask,
            wire.holdfast_bond_area_m2,
            wire.holdfast_legacy_retention,
            wire.senescence_load_ppm,
            wire.senescence_rem,
            wire.last_senescence_tick,
            wire.dismantled_struct_c,
            wire.unactivated_settling,
            wire.ingest_residue_unified,
            wire.stroke_prepaid_uj,
        ))
    }
}
