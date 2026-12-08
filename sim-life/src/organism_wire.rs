//! Canonical `b3dbcb4` wire serialization/deserialization for `Organism`.
//! Preserves exact positional `bincode` and named `serde_json` compatibility across GNSC v3/v4/v5
//! checkpoints and canonical `World::hash()` while keeping cache-aligned hot fields in memory.
use crate::brain;
use crate::development::{Expression, Graph};
use crate::land;
use crate::mechanics::Mechanics;
use crate::modal::ModalFlora;
use crate::Organism;
use protocol::{Genome, LocalSensoryInput};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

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
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Organism {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = OrganismWireOwned::deserialize(deserializer)?;
        let (cpg, forebrain) = wire.brain.into_parts();
        let action_vec = forebrain.action_vec();
        let contact_force = wire.last_sense.contact_force;
        let strain = wire.last_sense.strain;
        let brain = Box::new(brain::BrainAndSense {
            forebrain,
            last_sense: wire.last_sense,
        });
        Ok(Self {
            cell: wire.cell,
            id: wire.id,
            atp_uj: wire.atp_uj,
            nodes: wire.nodes,
            vocal_power_w: wire.vocal_power_w,
            land: wire.land,
            modal_sway: wire.modal_sway,
            sessile_anchored: wire.sessile_anchored,
            biolum_rgb: wire.biolum_rgb,
            chromo_rgba: wire.chromo_rgba,
            expr: wire.expr,
            position: wire.position,
            biomass: wire.biomass,
            heading_rad: wire.heading_rad,
            force: wire.force,
            reflectance: wire.reflectance,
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
            brain,
            mechanics: wire.mechanics,
            graph: wire.graph,
            active_speed_ms: wire.active_speed_ms,
            fluid_slip_ms: 0.0,
            drift_speed_ms: wire.drift_speed_ms,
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
            damage: wire.damage,
            gut_fill: wire.gut_fill,
            bed_disp_acc: wire.bed_disp_acc,
            bed_patch_mask: wire.bed_patch_mask,
            cached_root_r_p: 0.0,
            cached_optical_span_m: 0.0,
            cached_canopy_height_m: 0.0,
            cached_built_lipid: 0.0,
            cached_uv_shield: 0.0,
            cached_biomech_valid: false,
            cached_density_key: (0, 0, 0, 0, 0, 0),
            cached_density_radius: (0.0, 0.0),
            genome: Box::new(wire.genome),
            parent: wire.parent,
            second_parent: wire.second_parent,
            birth_tick: wire.birth_tick,
            generation: wire.generation,
            oxidized: wire.oxidized,
            fermented: wire.fermented,
            fixed: wire.fixed,
            ingested: wire.ingested,
            fix_residue: wire.fix_residue,
            ingest_residue_bed: wire.ingest_residue_bed,
            ingest_residue_pel: wire.ingest_residue_pel,
            autotrophic_stock: wire.autotrophic_stock,
            graph_matches_genome: false,
            body_water_umol: wire.body_water_umol,
            dry_frac_acc: wire.dry_frac_acc,
            rain_frac_acc: wire.rain_frac_acc,
            terrestrial_ticks: wire.terrestrial_ticks,
        })
    }
}
