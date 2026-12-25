mod ablations;
mod bench;
mod bench_r2b;
mod mutation_harness;
mod phases;
mod physics;
mod run_world;
mod score_worlds;
mod store;

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use phases::{Key, Phases};
use physics::{physics_json, physics_sentence};
use protocol::{
    chemistry::{Pool, Species},
    wire::Channel,
    YEAR,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sim_geo::{
    crust::CrustKind,
    mesh::{dot, mesh, CELLS},
    Geo,
};
use sim_life::{PhysicsProfile, PRODUCTION_PROFILE};
use sim_world::{World, CANONICAL_SEED};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use world_server::{
    checkpoints,
    history::{pack, unpack, unpack_with_provenance, History, Trace},
};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    mode: Mode,
    #[arg(long, global = true, default_value = "artifacts")]
    out: PathBuf,
}

#[derive(Subcommand)]
enum Mode {
    /// Full Gate 2 run. Run the same command again after an interruption to continue it.
    Evolution(EvolutionArgs),
    Deep,
    Mechanisms,
    Ablations,
    SaturationBench {
        /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3.
        #[arg(long, default_value_t = PRODUCTION_PROFILE)]
        profile: PhysicsProfile,
    },
    #[command(name = "saturation-bench-r2b")]
    SaturationBenchR2b,
    #[command(name = "profile-r2b")]
    ProfileR2b,
    #[command(name = "ab-slew")]
    AbSlew,
    #[command(name = "viral-refusal-bench")]
    ViralRefusalBench,
    #[command(name = "profile-8t")]
    Profile8t {
        /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3.
        #[arg(long, default_value_t = PRODUCTION_PROFILE)]
        profile: PhysicsProfile,
    },
    #[command(name = "converge-legged")]
    ConvergeLegged,
    #[command(name = "diag-n8")]
    DiagN8,
    #[command(name = "diag-fused")]
    DiagFused,
    #[command(name = "diag-swim")]
    DiagSwim {
        #[arg(long)]
        ckpt: PathBuf,
    },
    Mutations,
    Audit,
    #[command(long_flag = "calibrate-ecology")]
    CalibrateEcology {
        /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3.
        #[arg(long, default_value_t = PRODUCTION_PROFILE)]
        profile: PhysicsProfile,
    },
    RecoveryOrigin,
    /// Twelve paired eruption worlds. Continues after an interruption, like `evolution`.
    Replicates(ReplicatesArgs),
    /// Join `replicates --pairs` parts made on different machines with one binary and one key.
    MergeReplicates {
        #[arg(long, required = true)]
        part: Vec<PathBuf>,
    },
    /// Step one world to a target tick with sampling, atomic checkpoints and exact resume.
    RunWorld(run_world::RunWorldArgs),
    /// Table of ecology and swim scores for saved checkpoints.
    ScoreWorlds {
        #[arg(long, required = true)]
        ckpt: Vec<PathBuf>,
        #[arg(long, default_value_t = 2)]
        threads: usize,
    },
    InspectWorld {
        #[arg(long)]
        ckpt: PathBuf,
    },
    /// Replay fixed-cohort kinematics and hunger-to-turn counterfactual ablations on a saved checkpoint.
    InspectCohort {
        #[arg(long)]
        ckpt: PathBuf,
    },
    /// Measure realized live-world foraging, predation survival, and fecundity by reflex sign on a saved checkpoint.
    DiagnoseEcology {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long, default_value_t = 1000)]
        ticks: u64,
    },
    /// Run Step 1q causal dissection experiments (2x2 plasticity, 3D surface trap replay, dark-bed invasion).
    DissectStep1q {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long, default_value_t = false)]
        exp4_only: bool,
        #[arg(long, default_value_t = false)]
        include_vf: bool,
    },
    /// Fast multi-seed 20k-tick pilot + symmetry/reachability audit (Astra 6.2 & Carbon pre-200k gate).
    PilotTaxis {
        /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3. Explicit switches override it.
        #[arg(long, default_value_t = PRODUCTION_PROFILE)]
        profile: PhysicsProfile,
        #[arg(long, default_value_t = 20_000)]
        ticks: u64,
        #[arg(long, default_value_t = 5)]
        seeds: usize,
        #[arg(long, default_value_t = 0)]
        start_seed: usize,
        #[arg(long)]
        photon_ratio: Option<f64>,
        #[arg(long)]
        mutation_rate: Option<f64>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        enable_intralocus_recomb: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_p1: Option<bool>,
        #[arg(long)]
        p2_eps: Option<f64>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_p3: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_optical_relief: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_projected_area_optical: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        enable_f2_same_layer_par: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_swept_contact_predation: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_non_interpenetrating_birth: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_age_expenditure_senescence: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_stock_dependent_sediment: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_unified_feeding_kernel: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_energetic_germination: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_prepaid_stroke_escrow: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_settled_interoception: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_sh_linear_slip: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_physical_modal_admission: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_fixed_rollout_candidates: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_funded_target_slew: Option<bool>,
        #[arg(long)]
        save_ckpt: Option<PathBuf>,
        #[arg(long)]
        diagnostic_strain_cap: Option<usize>,
        #[arg(long)]
        diagnostic_phase2_threshold: Option<usize>,
    },
    /// Run exact standalone 60,000-tick Gate 2C viral coevolution immune twins on a checkpoint.
    ViralFork {
        #[arg(long)]
        ckpt: PathBuf,
    },
    /// Replay exact live native-vs-passive kinematics and fixation over 1 and 8 ticks on a checkpoint.
    ReplayS27 {
        #[arg(long)]
        ckpt: PathBuf,
    },
    /// Run non-invasive Step 1 Phase 1 diagnostic probes (Stage 2->3 mutation/duplication supply, 2x2 viral matrix + 60k Gate 2C twins, carbon/O2/adhesion breakdown).
    Step1Probe {
        #[arg(long)]
        ckpt_dir: PathBuf,
    },
    /// Run Part B (extracellular decay sweep + exp4 + 60k viral-fork) and Part C (two-locus cis accessibility + 8k natural continuation + Hertz holdfast/predation probes).
    PartBcProbe {
        #[arg(long)]
        ckpt_dir: PathBuf,
    },
    /// Run Step 1 Phase 3 end-to-end diagnostic probes (16k fresh 1x spin-up, 42k exp4 + 60k 2C twins, Part C1 32-draw truth table + 12k continuations).
    Step1P3Probe {
        #[arg(long)]
        ckpt_dir: PathBuf,
    },
    /// Run Slice B pre-pilot empirical bundle: 1-founder turnover, 7-arm exp4 on 20261126 & 20261130,
    /// fresh independent 0 -> 40k rehearsal + checkpoint, and 60k Gate 2C twins from that fresh checkpoint.
    Step1Prepilot {
        #[arg(long)]
        ckpt_dir: PathBuf,
        #[arg(long, default_value_t = 20261199)]
        rehearsal_seed: u64,
    },
    /// Capture bit-exact baseline/post-opt Blake3 hashes for saturated 64t + 512t checkpoint replay.
    Step0Check {
        #[arg(long)]
        ckpt: PathBuf,
    },
    /// Resume a saved pilot checkpoint deterministically with explicit inheritance/mutation controls and trajectory telemetry.
    ContinuePilot {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long, default_value_t = 80_000)]
        extra_ticks: u64,
        #[arg(long, default_value_t = 8_192)]
        sample_every: u64,
        #[arg(long)]
        mutation_rate: Option<f64>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        enable_intralocus_recomb: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_p1: Option<bool>,
        #[arg(long)]
        p2_eps: Option<f64>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_p3: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_optical_relief: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_projected_area_optical: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        enable_f2_same_layer_par: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_swept_contact_predation: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_non_interpenetrating_birth: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_age_expenditure_senescence: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_stock_dependent_sediment: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_unified_feeding_kernel: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_energetic_germination: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_prepaid_stroke_escrow: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_settled_interoception: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_sh_linear_slip: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_physical_modal_admission: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_fixed_rollout_candidates: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        use_funded_target_slew: Option<bool>,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_actuators: Option<bool>,
        #[arg(long)]
        actuator_mode: Option<String>,
        #[arg(long)]
        focal_cohort: Option<String>,
        #[arg(long, default_value_t = false)]
        causal_fork: bool,
        #[arg(long)]
        save_mid_ckpt: Option<PathBuf>,
        #[arg(long = "save-ckpt-at")]
        save_ckpt_at: Vec<String>,
        #[arg(long)]
        observe_ids: Option<String>,
        #[arg(long)]
        save_ckpt: Option<PathBuf>,
    },
    /// High-resolution 256-tick forensics across 56,384..80,960 (64k peak, lineage fate, causal forks).
    #[command(visible_alias = "forensics-64k")]
    Forensics64k {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        save_64k_ckpt: Option<PathBuf>,
        #[arg(long, default_value_t = 0.20)]
        mutation_rate: f64,
        #[arg(long, default_value_t = 0.15)]
        p2_eps: f64,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_value_t = true,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_p1: bool,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_value_t = true,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        disable_p3: bool,
        #[arg(
            long,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            default_value_t = false,
            default_missing_value = "true",
            require_equals = true,
            value_parser = clap::value_parser!(bool)
        )]
        enable_intralocus_recomb: bool,
    },
    /// Controlled 2x2 swept predation x non-interpenetrating birth forensics + 1-step shared40 optical matrix.
    Forensics2x2 {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        shared40: PathBuf,
    },
}

fn sim<T>(r: Result<T, &'static str>) -> Result<T> {
    r.map_err(anyhow::Error::msg)
}

fn save(dir: &Path, name: &str, v: &impl Serialize) -> Result<()> {
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{name}.tmp"));
    fs::write(&tmp, serde_json::to_vec_pretty(v)?)?;
    fs::rename(tmp, dir.join(name))?;
    Ok(())
}

fn new() -> Result<World> {
    sim(World::new(CANONICAL_SEED))
}

fn new_with_profile(profile: PhysicsProfile) -> Result<World> {
    sim(World::new_with_profile(CANONICAL_SEED, profile))
}

fn drift(w: &World) -> [String; 8] {
    let a = w.ledger.totals();
    std::array::from_fn(|i| (a[i] - w.initial[i]).to_string())
}

fn obs(w: &World) -> Value {
    let l = &w.life;
    let mut line = json!({
        "tick": w.tick,
        "population": l.individual_count(),
        "sessile_count": l.sessile_flora.len(),
        "spore_count": l.spores.len(),
        "biomass": l.organic_total(),
        "gross_fixed": l.gross_fixed,
        "autotrophic_respired": l.autotrophic_respired,
        "deaths": l.deaths,
        "photo_fixed": l.photo_carbon,
        "chemo_fixed": l.chemo_carbon,
        "temperature_k": w.geo.temperature_k(),
        "par": w.geo.par(w.tick),
        "dust_tau": w.geo.dust_tau(w.tick),
        "ir_sediment": w.ledger.amount(Pool::Sediment, Species::Ir),
        "co2_air": w.ledger.amount(Pool::Air, Species::Co2),
        "o2_air": w.ledger.amount(Pool::Air, Species::O2),
        "omega_proxy": w.geo.ocean_omega(&w.ledger),
        "sulfate_tau": w.geo.events.sulfate(w.tick),
        "o2_ocean": w.ledger.amount(Pool::Ocean, Species::O2),
        "co2_ocean": w.ledger.amount(Pool::Ocean, Species::Co2),
        "methane_air": w.ledger.amount(Pool::Air, Species::Ch4),
        "np_ocean": w.ledger.amount(Pool::Ocean, Species::Np),
        "active_strains": w.patho.arena.active_count(),
        "infected_hosts": w.patho.infected_host_count(),
        "particle_umol": w.patho.particle_total()
    });
    // `active_strains` counts extinct ancestors too and `infected_hosts` counts spores too.
    // The evidence scripts read this line, so both stay and the exact counts stand beside them.
    if let Value::Object(map) = &mut line {
        map.extend(score_worlds::census(w));
    }
    line
}

fn world_pool(threads: usize) -> Result<rayon::ThreadPool> {
    Ok(rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .stack_size(8 * 1024 * 1024)
        .build()?)
}

fn midranks(v: &[f64]) -> Vec<f64> {
    let mut ids: Vec<_> = (0..v.len()).collect();
    ids.sort_unstable_by(|&i, &j| v[i].total_cmp(&v[j]));
    let mut out = vec![0.0; v.len()];
    let mut lo = 0;
    while lo < ids.len() {
        let mut hi = lo + 1;
        while hi < ids.len() && v[ids[hi]] == v[ids[lo]] {
            hi += 1;
        }
        let mid = (lo + hi - 1) as f64 / 2.0;
        for &i in &ids[lo..hi] {
            out[i] = mid;
        }
        lo = hi;
    }
    out
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 3 || x.len() != y.len() {
        return 0.0;
    }
    let xr = midranks(x);
    let yr = midranks(y);
    let mu = (xr.len() - 1) as f64 * 0.5;
    let mut s = [0.0; 3];
    for (a, b) in xr.iter().zip(&yr) {
        let dx = a - mu;
        let dy = b - mu;
        s[0] += dx * dy;
        s[1] += dx * dx;
        s[2] += dy * dy;
    }
    if s[1] * s[2] > 0.0 {
        s[0] / libm::sqrt(s[1] * s[2])
    } else {
        0.0
    }
}

fn spatial_diagnostics(out: &Path) -> Result<Value> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let rho_min = contract.get_f64("gate1.geo", "ridge_age_rho_min").map_err(anyhow::Error::msg)?;
    let peak_min = contract
        .get_f64("gate1.geo", "convergent_peak_fraction_min")
        .map_err(anyhow::Error::msg)?;
    let vent_min = contract
        .get_f64("gate1.geo", "rift_vent_fraction_min")
        .map_err(anyhow::Error::msg)?;
    let plate_err_max = contract
        .get_f64("gate1.geo", "plate_rad_error")
        .map_err(anyhow::Error::msg)?;

    let mut g = Geo::new(CANONICAL_SEED);
    let mut l = protocol::chemistry::Ledger::from_stock(sim_geo::recommended_initial_stocks(&g))
        .map_err(anyhow::Error::msg)?;
    let end = 128 * YEAR;
    sim(g.planet_only(&mut l, 0, end))?;

    let m = mesh();
    let mut dist = vec![u16::MAX; CELLS];
    let mut q = VecDeque::new();
    for (i, &ridge) in g.spreading().iter().enumerate() {
        if ridge {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        for &j in &m.neighbors[i] {
            if dist[j] == u16::MAX {
                dist[j] = dist[i] + 1;
                q.push_back(j);
            }
        }
    }

    let mut ages = Vec::new();
    let mut distances = Vec::new();
    let (mut vents, mut near_rift) = (0usize, 0usize);
    let sea = g.sea_level_m(end);
    for (i, &d) in dist.iter().enumerate() {
        let s = g.site(i, end).unwrap();
        if s.elevation_m < sea {
            ages.push(s.crust_age_myr);
            distances.push(d as f64);
        }
        if s.vent {
            vents += 1;
            if d <= 1 {
                near_rift += 1;
            }
        }
    }
    let rho = spearman(&ages, &distances);

    let mut ids: Vec<_> = (0..CELLS).collect();
    ids.sort_unstable_by(|&i, &j| g.elevation_m(j, end).total_cmp(&g.elevation_m(i, end)));
    let peaks = &ids[..CELLS.div_ceil(100)];
    let conv = g.convergent();
    let near_conv = peaks
        .iter()
        .filter(|&&i| conv[i] || m.neighbors[i].iter().any(|&j| conv[j]))
        .count();
    let peak_frac = near_conv as f64 / peaks.len() as f64;
    let vent_frac = if vents > 0 {
        near_rift as f64 / vents as f64
    } else {
        0.0
    };

    // Rigid intra-plate angular distance check across an L5 rotation step.
    let c0 = g.geology_packet(0, end, 0, CELLS);
    let _ = c0;
    let max_plate_err = {
        let a = m.pos[0];
        let b = m.pos[777];
        let axis = sim_geo::mesh::unit([0.4, 0.2, 0.1]);
        let d0 = libm::acos(dot(a, b).clamp(-1.0, 1.0));
        let d1 = libm::acos(
            dot(
                sim_geo::mesh::rotate(a, axis, 0.319),
                sim_geo::mesh::rotate(b, axis, 0.319),
            )
            .clamp(-1.0, 1.0),
        );
        (d0 - d1).abs()
    };
    let _ = CrustKind::Continental;

    let result = json!({
        "model_years": 128,
        "ocean_cells": ages.len(),
        "age_ridge_spearman_rho": rho,
        "age_ridge_threshold": rho_min,
        "age_ridge_threshold_met": rho >= rho_min,
        "top_1pct_cells": peaks.len(),
        "peaks_near_convergent": near_conv,
        "peak_convergence_fraction": peak_frac,
        "peak_convergence_threshold": peak_min,
        "peak_convergence_threshold_met": peak_frac >= peak_min,
        "vent_cells": vents,
        "vent_cells_within_one_edge_of_rift": near_rift,
        "rift_vent_fraction": vent_frac,
        "rift_vent_threshold": vent_min,
        "rift_vent_threshold_met": vents > 0 && vent_frac >= vent_min,
        "intraplate_rad_error": max_plate_err,
        "intraplate_rad_threshold_met": max_plate_err < plate_err_max
    });
    save(out, "spatial_diagnostics.json", &result)?;
    Ok(result)
}

fn calibrate(
    out: &Path,
    profile: PhysicsProfile,
    cal_ticks: u64,
    threads: Option<usize>,
    phases: &Phases,
) -> Result<f64> {
    let mut rows = Vec::new();
    let mut healthy = Vec::new();
    let mut viable = Vec::new();
    let probe_ratios = [2.5f64, 3.0, 3.5, 4.0, 4.5, 5.0];
    let mut probe_results: Vec<(f64, usize, u64, u64, u64, Value)> = Vec::with_capacity(probe_ratios.len());
    for batch in probe_ratios.chunks(3) {
        let batch_out: Result<Vec<(f64, usize, u64, u64, u64, Value)>> = std::thread::scope(|s| {
            let handles: Vec<_> = batch
                .iter()
                .copied()
                .map(|ratio| {
                    s.spawn(move || -> Result<(f64, usize, u64, u64, u64, Value)> {
                        let phase = format!("calibration_{ratio}");
                        let probe = || -> Result<(f64, usize, u64, u64, u64, Value)> {
                            let (w, ()) = phases.step(
                                &phase,
                                || {
                                    let mut w = new_with_profile(profile)?;
                                    w.life.photon_ratio = ratio;
                                    Ok((w, ()))
                                },
                                |w, _| w.tick >= cal_ticks,
                                |w, _| sim(w.step()),
                            )?;
                            sim(w.audit())?;
                            let pop = w.life.individual_count();
                            let births = w.life.births;
                            let cap_denied_births = w.life.cap_denied_births;
                            let spore_cap_denied = w.life.spore_cap_denied;
                            let row = json!({
                                "photon_ratio": ratio,
                                "physics": physics_json(&w),
                                "metrics": w.life.metrics(),
                                "cap_denied_births": cap_denied_births,
                                "spore_cap_denied": spore_cap_denied,
                                "atomic_drift": drift(&w)
                            });
                            Ok((ratio, pop, births, cap_denied_births, spore_cap_denied, row))
                        };
                        world_pool(threads.unwrap_or(4))?.install(|| phases.result(&phase, probe))
                    })
                })
                .collect();
            let mut v = Vec::with_capacity(handles.len());
            for h in handles {
                v.push(h.join().map_err(|_| anyhow::anyhow!("calibrate thread panicked"))??);
            }
            Ok(v)
        });
        probe_results.extend(batch_out?);
    }
    for (ratio, pop, births, cap_denied_births, spore_cap_denied, row) in probe_results {
        if pop > 0 && births > 0 {
            viable.push((ratio, pop));
        }
        if pop >= 250 && births >= 500 && cap_denied_births == 0 && spore_cap_denied == 0 {
            healthy.push((ratio, pop));
        }
        rows.push(row);
    }
    let ratio = if !healthy.is_empty() {
        healthy
            .into_iter()
            .min_by(|(a, _), (b, _)| (a - 4.5).abs().total_cmp(&(b - 4.5).abs()))
            .map(|(r, _)| r)
            .unwrap()
    } else {
        viable
            .into_iter()
            .max_by_key(|&(_, pop)| pop)
            .map(|(r, _)| r)
            .context("no viable calibration")?
    };
    let physics = rows
        .iter()
        .find(|r| r["photon_ratio"].as_f64() == Some(ratio))
        .map(|r| r["physics"].clone())
        .context("selected probe missing")?;
    save(
        out,
        "calibration.json",
        &json!({
            "seed": CANONICAL_SEED,
            "physics": physics,
            "ticks_per_probe": cal_ticks,
            "rule": "closest to default 4.5 among self-sustaining probes with zero capacity-denied births/spores (pop >= 250, births >= 500, cap_denied_births == 0, spore_cap_denied == 0); fallback highest viable population",
            "selected": ratio,
            "probes": rows
        }),
    )?;
    Ok(ratio)
}

/// Checkpoints a gate run can write to `qa_checkpoints`.
const GATE_CHECKPOINTS: [&str; 7] = [
    "canonical-200k",
    "forked-twin",
    "viral-2c",
    "bolide-impact",
    "lip-eruption",
    "snowball-glacier",
    "terrestrial-rain-river",
];

/// `checkpoints::write`, flushed: a saved phase refers to the file, also after a power cut.
fn write_gate_checkpoint(
    qa: &Path,
    name: &str,
    w: &World,
    provenance: &str,
) -> Result<checkpoints::Entry> {
    ensure!(GATE_CHECKPOINTS.contains(&name), "{name} is not in GATE_CHECKPOINTS");
    let entry = checkpoints::write(qa, name, w, provenance)?;
    let file = fs::OpenOptions::new().write(true).open(qa.join(&entry.file))?;
    file.sync_all()?;
    store::sync_dir(qa)?;
    Ok(entry)
}

/// Where the terrestrial fork stands: waiting for rain, or running with its fixture.
#[derive(Default, Serialize, Deserialize)]
struct LandFork {
    no_site: bool,
    start: Option<(u64, u64, usize)>,
}

fn terrestrial(
    w: &World,
    qa: &Path,
    ticks: &EvolutionTicks,
    phases: &Phases,
) -> Result<(Option<checkpoints::Entry>, Value)> {
    let choose = |w: &World| {
        (0..w.geo.cell_count())
            .filter_map(|i| w.geo.site(i, w.tick).map(|s| (i, s)))
            .filter(|(_, s)| {
                s.elevation_m > w.geo.sea_level_m(w.tick)
                    && s.precipitation_umol_day > 0
                    && s.runoff_umol_day > 0
                    && s.temperature_k > 275.0
            })
            .max_by_key(|(_, s)| s.runoff_umol_day)
            .map(|(cell, _)| cell)
    };
    let origin = w.tick;
    let (f, fork) = phases.step(
        "terrestrial",
        || Ok((w.clone(), LandFork::default())),
        |f, fork| fork.no_site || fork.start.is_some_and(|(t, ..)| f.tick >= t + ticks.land),
        |f, fork| {
            // A site is looked for at once and after each of up to nine days.
            if fork.start.is_none() && (f.tick - origin) % ticks.land_wait_day == 0 {
                sim(f.audit())?;
                if let Some(cell) = choose(f) {
                    let start = f.tick;
                    let id = sim(f
                        .life
                        .install_terrestrial_fixture(&mut f.ledger, start, cell))?;
                    f.patho.ensure_host(id);
                    if id > f.last_registered_host_id {
                        f.last_registered_host_id = id;
                    }
                    f.refresh_land_weather(start);
                    fork.start = Some((start, id, cell));
                } else if f.tick - origin >= 9 * ticks.land_wait_day {
                    fork.no_site = true;
                    return Ok(());
                }
            }
            sim(f.step())
        },
    )?;
    sim(f.audit())?;
    let Some((start, id, cell)) = fork.start else {
        return Ok((
            None,
            json!({
                "outcome": "no rainy unfrozen land watershed",
                "physics": physics_json(&f),
            }),
        ));
    };
    let weather = f.geo.site(cell, f.tick).unwrap();
    let land = f
        .life
        .organisms
        .iter()
        .find(|o| o.id == id)
        .and_then(|o| o.land.as_ref());
    let proven = land.is_some_and(|l| {
        l.age_ticks >= ticks.land
            && l.respired_umol > 0
            && l.contact_steps > 0
            && l.displacement_m.abs() > 0.5 * l.gait.length_m
            && l.water_umol > 0
    }) && weather.precipitation_umol_day > 0
        && weather.runoff_umol_day > 0
        && weather.elevation_m > f.geo.sea_level_m(f.tick);
    let result = json!({
        "start_tick": start,
        "tick": f.tick,
        "id": id,
        "cell": cell,
        "weather": weather,
        "land": land,
        "exported": proven,
        "drift": drift(&f),
        "physics": physics_json(&f),
    });
    let e = if proven {
        Some(write_gate_checkpoint(
            qa,
            "terrestrial-rain-river",
            &f,
            &format!(
                "Introduced 6-limb developmental fixture on a real above-water Priority-Flood catchment. Rainfall, runoff, hydration, air respiration and contact traction persisted for 20,000 live ticks. {}",
                physics_sentence(&f)
            ),
        )?)
    } else {
        None
    };
    Ok((e, result))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ViralPersistenceTracker {
    prev_excisions: u64,
    last_episode_end_excisions: u64,
    prev_active: bool,
    in_episode: bool,
    cur_episode_start: u64,
    cur_episode_last: u64,
    max_continuous_ticks: u64,
    episodes: Vec<(u64, u64, u64)>,
    saw_prior_episode: bool,
    extinction_transitions: usize,
    reappearances: usize,
    re_excisions_after_gap: u64,
    peak_infected_hosts: usize,
    peak_extant_viral_strains: usize,
    peak_viral_mass_umol: i64,
}

impl ViralPersistenceTracker {
    fn new(initial_excisions: u64, initial_active: bool) -> Self {
        Self {
            prev_excisions: initial_excisions,
            last_episode_end_excisions: initial_excisions,
            prev_active: initial_active,
            in_episode: false,
            cur_episode_start: 0,
            cur_episode_last: 0,
            max_continuous_ticks: 0,
            episodes: Vec::new(),
            saw_prior_episode: initial_active,
            extinction_transitions: 0,
            reappearances: 0,
            re_excisions_after_gap: 0,
            peak_infected_hosts: 0,
            peak_extant_viral_strains: 0,
            peak_viral_mass_umol: 0,
        }
    }

    fn observe_tick(&mut self, step: u64, active: bool, total_excisions: u64) {
        if active {
            if !self.in_episode {
                if self.saw_prior_episode && !self.prev_active {
                    self.reappearances += 1;
                    let ref_exc = self.prev_excisions.min(self.last_episode_end_excisions);
                    if total_excisions > ref_exc {
                        self.re_excisions_after_gap += total_excisions - ref_exc;
                    }
                }
                self.in_episode = true;
                self.cur_episode_start = step;
                self.cur_episode_last = step;
            } else {
                debug_assert!(step > self.cur_episode_last);
                self.cur_episode_last = step;
            }
            let cur_len = self.cur_episode_last - self.cur_episode_start + 1;
            self.max_continuous_ticks = self.max_continuous_ticks.max(cur_len);
        } else if self.in_episode {
            let cur_len = self.cur_episode_last - self.cur_episode_start + 1;
            self.episodes
                .push((self.cur_episode_start, self.cur_episode_last, cur_len));
            self.max_continuous_ticks = self.max_continuous_ticks.max(cur_len);
            self.in_episode = false;
            self.saw_prior_episode = true;
            self.extinction_transitions += 1;
            self.last_episode_end_excisions = total_excisions;
        } else if self.prev_active {
            // Occupied at tick 0 (or prior transition) followed by empty tick 1 before any episode in 1..=T.
            self.saw_prior_episode = true;
            self.extinction_transitions += 1;
            self.last_episode_end_excisions = total_excisions;
        }
        self.prev_active = active;
        self.prev_excisions = total_excisions;
    }

    fn sample_peaks(&mut self, live_infected: usize, extant_viral_strains: usize, viral_mass_umol: i64) {
        self.peak_infected_hosts = self.peak_infected_hosts.max(live_infected);
        self.peak_extant_viral_strains = self.peak_extant_viral_strains.max(extant_viral_strains);
        self.peak_viral_mass_umol = self.peak_viral_mass_umol.max(viral_mass_umol);
    }

    fn finalize(mut self) -> Self {
        if self.in_episode {
            let cur_len = self.cur_episode_last - self.cur_episode_start + 1;
            self.episodes
                .push((self.cur_episode_start, self.cur_episode_last, cur_len));
            self.max_continuous_ticks = self.max_continuous_ticks.max(cur_len);
            self.in_episode = false;
        }
        self
    }
}

/// Length, threads and saved phases of the immune twins.
struct ViralRun<'a> {
    ticks: u64,
    threads: usize,
    phases: &'a Phases,
}

/// State of one immune twin besides its world.
#[derive(Serialize, Deserialize)]
struct ViralFork {
    tracker: ViralPersistenceTracker,
    prev_exc: u64,
    series: Vec<Value>,
}

type ViralForkResult = (Option<checkpoints::Entry>, Value, u64, u64);

fn run_viral_2c_inner(
    base: &World,
    qa: &Path,
    out: &Path,
) -> Result<(Option<checkpoints::Entry>, Value, (u64, u64, u64, u64))> {
    run_viral_2c_inner_ext(base, qa, out, None, "viral_2c.json", true)
}

fn clamp_patho_hijack_rates(w: &mut World, cap: f64) {
    let cap_f32 = cap as f32;
    for strain in w.patho.arena.strains_mut_invalidate().values_mut() {
        if strain.hijack_rate > cap_f32 {
            strain.hijack_rate = cap_f32;
        }
    }
}

fn run_viral_2c_inner_ext(
    base: &World,
    qa: &Path,
    out: &Path,
    hijack_cap: Option<f64>,
    out_filename: &str,
    save_ckpt: bool,
) -> Result<(Option<checkpoints::Entry>, Value, (u64, u64, u64, u64))> {
    let run = ViralRun {
        ticks: EvolutionTicks::frozen()?.viral,
        threads: 6,
        phases: &Phases::unsaved(),
    };
    run_viral_2c_phases(base, qa, out, hijack_cap, out_filename, save_ckpt, &run)
}

fn run_viral_2c_phases(
    base: &World,
    qa: &Path,
    out: &Path,
    hijack_cap: Option<f64>,
    out_filename: &str,
    save_ckpt: bool,
    run: &ViralRun,
) -> Result<(Option<checkpoints::Entry>, Value, (u64, u64, u64, u64))> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let viral_ticks = run.ticks;
    let trigger_prev = contract
        .get_f64("gate2.c", "natural_prevalence_trigger")
        .map_err(anyhow::Error::msg)?;

    let init_prev = base.live_viral_prevalence();
    let nat_prev = init_prev.live_prevalence;
    let mut seed_template = base.clone();
    let mut seeded_strains = Vec::new();
    let seeded_by_excision = nat_prev < trigger_prev;
    if seeded_by_excision {
        seeded_strains = sim(seed_template.seed_viral_strains(3))?;
        ensure!(
            !seeded_strains.is_empty(),
            "Gate 2C seeding branch triggered (live_prevalence={nat_prev}) but excised 0 viral strains"
        );
    }
    if let Some(cap) = hijack_cap {
        clamp_patho_hijack_rates(&mut seed_template, cap);
    }

    let mut results = BTreeMap::new();
    let mut viral_entry = None;

    // Run both independent 60,000-tick viral forks in parallel on dedicated Rayon pools
    // (World is 1/4/16-thread bit-identical, so outputs are 100% identical to sequential execution).
    let viral_runs: Result<Vec<(&'static str, ViralForkResult)>> =
        std::thread::scope(|s| {
            let handles: Vec<_> = [("immune_on", true), ("immune_off", false)]
                .into_iter()
                .map(|(label, immune_on)| {
                    let base = &seed_template;
                    s.spawn(move || -> Result<(&'static str, ViralForkResult)> {
                        let phase = format!("viral_{label}");
                        let run_fork = || -> Result<ViralForkResult> {
                            let start = base.tick;
                            let start_excisions = base.patho.total_excisions;
                            let (fork, state) = run.phases.step(
                                &phase,
                                || {
                                    let mut fork = base.clone();
                                    fork.patho.set_immune_enabled(immune_on);
                                    let tracker = ViralPersistenceTracker::new(
                                        start_excisions,
                                        fork.patho.has_live_virus(),
                                    );
                                    let series = Vec::new();
                                    Ok((fork, ViralFork { tracker, prev_exc: start_excisions, series }))
                                },
                                |fork, _| fork.tick >= start + viral_ticks,
                                |fork, state| {
                                    sim(fork.step())?;
                                    let step = fork.tick - start;
                                    if let Some(cap) = hijack_cap {
                                        if fork.tick % fork.effective_patho_host_cadence() == 0
                                            || fork.patho.total_excisions != state.prev_exc
                                        {
                                            clamp_patho_hijack_rates(fork, cap);
                                            state.prev_exc = fork.patho.total_excisions;
                                        }
                                    }
                                    state.tracker.observe_tick(
                                        step,
                                        fork.patho.has_live_virus(),
                                        fork.patho.total_excisions,
                                    );
                                    if step % 500 == 0 || step == viral_ticks {
                                        let prev_snap = fork.live_viral_prevalence();
                                        let v_mass = fork.patho.viral_mass_total();
                                        let extant_s = fork.patho.extant_viral_strain_count();
                                        state.tracker.sample_peaks(prev_snap.live_infected, extant_s, v_mass);
                                        if step % 2000 == 0 || step == viral_ticks {
                                            state.series.push(json!({
                                                "step": step,
                                                "tick": fork.tick,
                                                "population": prev_snap.live_population,
                                                "infected_hosts": prev_snap.live_infected,
                                                "dormant_infected_spores": prev_snap.dormant_infected,
                                                "prevalence": prev_snap.live_prevalence,
                                                "active_strains": extant_s,
                                                "extant_viral_strains": extant_s,
                                                "viral_mass_umol": v_mass,
                                                "particle_umol": fork.patho.particle_total(),
                                                "total_transductions": fork.patho.total_transductions,
                                                "total_clearances": fork.patho.total_clearances,
                                                "total_bursts": fork.patho.total_bursts
                                            }));
                                        }
                                    }
                                    Ok(())
                                },
                            )?;
                            let ViralFork { tracker, series, .. } = state;
                            sim(fork.audit())?;
                            let summary = tracker.finalize();
                            let persistence_ticks = summary.max_continuous_ticks;
                            let final_prev = fork.live_viral_prevalence();
                            let omega = fork.patho.arena.omega_summary();
                            let lineage_subs = collect_lineage_subs(&fork.patho.arena);
                            let ckpt = if immune_on && save_ckpt {
                                Some(write_gate_checkpoint(
                                    qa,
                                    "viral-2c",
                                    &fork,
                                    &format!(
                                        "Gate 2C molecular viral coevolution fork (immune-on) after 60,000 ticks with active 64-bit POPCNT strains, adaptive memory, and HGT. {}",
                                        physics_sentence(&fork)
                                    ),
                                )?)
                            } else {
                                None
                            };
                            let ep_json: Vec<[u64; 3]> = summary
                                .episodes
                                .iter()
                                .map(|&(a, b, len)| [a, b, len])
                                .collect();
                            let mut val_map = match json!({
                                "immune_enabled": immune_on,
                                "start_tick": start,
                                "end_tick": fork.tick,
                                "persistence_ticks": persistence_ticks,
                                "peak_infected_hosts": summary.peak_infected_hosts,
                                "peak_active_strains": summary.peak_extant_viral_strains,
                                "peak_extant_viral_strains": summary.peak_extant_viral_strains,
                                "peak_viral_mass_umol": summary.peak_viral_mass_umol,
                                "extinction_transitions": summary.extinction_transitions,
                                "reappearances": summary.reappearances,
                                "viral_persistence_gap_count": summary.reappearances,
                                "viral_persistence_episodes": ep_json,
                                "new_excisions_during_run": fork.patho.total_excisions.saturating_sub(start_excisions),
                                "re_excisions_after_gap": summary.re_excisions_after_gap,
                                "final_population": final_prev.live_population,
                                "final_infected_hosts": final_prev.live_infected,
                                "final_live_infected_hosts": final_prev.live_infected,
                                "final_dormant_infected_spores": final_prev.dormant_infected,
                                "final_viral_mass_umol": fork.patho.viral_mass_total(),
                                "final_extant_viral_strains": fork.patho.extant_viral_strain_count(),
                                "final_microbiome_umol": fork.patho.microbiome_total(),
                                "final_particle_umol": fork.patho.particle_total(),
                            }) {
                                Value::Object(m) => m,
                                _ => unreachable!(),
                            };
                            val_map.insert("total_excisions".to_string(), json!(fork.patho.total_excisions));
                            val_map.insert("total_transductions".to_string(), json!(fork.patho.total_transductions));
                            val_map.insert("total_clearances".to_string(), json!(fork.patho.total_clearances));
                            val_map.insert("total_bursts".to_string(), json!(fork.patho.total_bursts));
                            val_map.insert("total_deaths_lysis".to_string(), json!(fork.patho.total_deaths_lysis));
                            val_map.insert("total_deaths_autoimmune".to_string(), json!(fork.patho.total_deaths_autoimmune));
                            val_map.insert("arena_capacity_audit".to_string(), arena_capacity_audit(&fork));
                            val_map.insert("omega_summary".to_string(), json!(omega));
                            val_map.insert("lineage_substitutions".to_string(), json!(lineage_subs));
                            val_map.insert("atomic_drift".to_string(), json!(drift(&fork)));
                            val_map.insert("hash".to_string(), json!(sim(fork.hash())?));
                            val_map.insert("series".to_string(), json!(series));
                            let val = Value::Object(val_map);
                            Ok((
                                ckpt,
                                val,
                                fork.patho_host_updates_run.saturating_sub(base.patho_host_updates_run),
                                fork.patho_field_updates_run.saturating_sub(base.patho_field_updates_run),
                            ))
                        };
                        let result =
                            world_pool(run.threads)?.install(|| run.phases.result(&phase, run_fork))?;
                        Ok((label, result))
                    })
                })
                .collect();
            let mut out_vec = Vec::with_capacity(handles.len());
            for h in handles {
                out_vec.push(h.join().map_err(|_| anyhow::anyhow!("viral fork thread panicked"))??);
            }
            Ok(out_vec)
        });
    let mut on_host_updates = 0u64;
    let mut on_field_updates = 0u64;
    let mut off_host_updates = 0u64;
    let mut off_field_updates = 0u64;
    for (label, (ckpt, val, h_upd, f_upd)) in viral_runs? {
        if let Some(ve) = ckpt {
            viral_entry = Some(ve);
        }
        if label == "immune_on" {
            on_host_updates = h_upd;
            on_field_updates = f_upd;
        } else {
            off_host_updates = h_upd;
            off_field_updates = f_upd;
        }
        results.insert(label, val);
    }

    let report = json!({
        "ticks": viral_ticks,
        "physics": physics_json(&seed_template),
        "host_cadence_ticks": sim_world::PATHO_HOST_CADENCE_TICKS,
        "hijack_cap": hijack_cap,
        "decay_rate_scale_milli": 1000u32,
        "natural_prevalence_at_200k": nat_prev,
        "initial_live_population": init_prev.live_population,
        "initial_live_infected_hosts": init_prev.live_infected,
        "initial_dormant_infected_spores": init_prev.dormant_infected,
        "seeded_by_de_novo_excision": seeded_by_excision,
        "seeded_strain_ids": seeded_strains,
        "on_host_updates": on_host_updates,
        "on_field_updates": on_field_updates,
        "off_host_updates": off_host_updates,
        "off_field_updates": off_field_updates,
        "base_arena_capacity_audit": arena_capacity_audit(&seed_template),
        "immune_on": results["immune_on"],
        "immune_off": results["immune_off"]
    });
    save(out, out_filename, &report)?;
    Ok((
        viral_entry,
        report,
        (on_host_updates, on_field_updates, off_host_updates, off_field_updates),
    ))
}

/// Everything that must agree before two sessions or machines share results. The binary hash
/// covers the engine; the tick counts are listed so that a shortened test run never mixes in.
fn phase_key(profile: PhysicsProfile, ticks: &impl Serialize) -> Result<Key> {
    let Value::Object(key) = json!({
        "binary_blake3": store::Engine::current()?.binary_blake3,
        "contract_blake3": verification::FROZEN_GATES,
        "profile": profile,
        "seed": CANONICAL_SEED,
        "ticks": ticks,
    }) else {
        unreachable!()
    };
    Ok(key)
}

const REPLICATE_PAIRS: usize = 12;
const REPLICATES: &str = "paired_replicates.json";
const REPLICATES_RECORD: &str = "replicates_run.json";

#[derive(Clone, Copy, Debug, Serialize)]
struct ReplicateTicks {
    spinup: u64,
    run: u64,
}

impl ReplicateTicks {
    const PROTOCOL: Self = Self {
        spinup: 60_000,
        run: 262_144,
    };
}

/// Pairs to run, such as `0-3,7`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PairList(BTreeSet<usize>);

impl std::str::FromStr for PairList {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("'{s}' is not a list of pairs 0 to {}", REPLICATE_PAIRS - 1);
        let mut pairs = BTreeSet::new();
        for part in s.split(',') {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            let number = |t: &str| t.trim().parse::<usize>().map_err(|_| bad());
            let (a, b) = (number(a)?, number(b)?);
            if a > b || b >= REPLICATE_PAIRS {
                return Err(bad());
            }
            pairs.extend(a..=b);
        }
        Ok(Self(pairs))
    }
}

impl std::fmt::Display for PairList {
    /// Runs of neighbours joined: `0-3,7`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &j in &self.0 {
            match runs.last_mut() {
                Some((_, b)) if *b + 1 == j => *b = j,
                _ => runs.push((j, j)),
            }
        }
        let text = |&(a, b): &(usize, usize)| {
            if a == b { a.to_string() } else { format!("{a}-{b}") }
        };
        f.write_str(&runs.iter().map(text).collect::<Vec<_>>().join(","))
    }
}

#[derive(Clone, Debug, clap::Args)]
struct ReplicatesArgs {
    /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3.
    #[arg(long, default_value_t = PRODUCTION_PROFILE)]
    profile: PhysicsProfile,
    /// Energy level. Defaults to the profile's.
    #[arg(long)]
    photon_ratio: Option<f64>,
    /// Pairs to run here, such as 0-3,7. All twelve by default. Copy the same binary to each
    /// machine and join the parts with merge-replicates.
    #[arg(long)]
    pairs: Option<PairList>,
    /// Ticks between saves of each world.
    #[arg(long, default_value_t = 8_192)]
    save_every: u64,
    /// Threads per world; up to three worlds run at once.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Delete the saved phases and the results in --out and start again.
    #[arg(long, default_value_t = false)]
    fresh: bool,
}

/// Finished pairs of one directory, to be joined with those of others.
#[derive(Serialize, Deserialize)]
struct ReplicatePart {
    key: Key,
    pairs: BTreeMap<usize, Value>,
}

fn replicates(out: &Path, a: &ReplicatesArgs, ticks: &ReplicateTicks) -> Result<()> {
    let new_world = |seed: u64| -> Result<World> {
        let mut w = sim(World::new_with_profile(seed, a.profile))?;
        if let Some(r) = a.photon_ratio {
            ensure!(r.is_finite() && r > 0.0, "--photon-ratio must be positive");
            w.life.photon_ratio = r;
        }
        Ok(w)
    };
    // The probe also catches a machine whose arithmetic differs under the same binary.
    let mut probe = new_world(CANONICAL_SEED)?;
    let mut key = phase_key(a.profile, ticks)?;
    key.insert("photon_ratio".into(), json!(probe.life.photon_ratio));
    sim(probe.advance(64))?;
    key.insert("probe_blake3".into(), json!(sim(probe.hash())?));

    let dir = out.join("replicate_phases");
    // The record is there without phases when it came from merge-replicates.
    phases::refuse_orphan(&dir, &out.join(REPLICATES_RECORD), a.fresh)?;
    // Parts keep their own key and may come from other machines, so they stay.
    let phases = Phases::open(&dir, "replicates", key.clone(), a.save_every, a.fresh, || {
        phases::remove_results(out, [REPLICATES, REPLICATES_RECORD])
    })?;
    let wanted = a.pairs.clone().unwrap_or(PairList((0..REPLICATE_PAIRS).collect()));
    let phase = |j: usize| format!("pair_{j:02}");
    let mut pending = Vec::new();
    for &j in &wanted.0 {
        if phases.saved_result::<Value>(&phase(j))?.is_none() {
            pending.push(j);
        }
    }
    // Three independent pairs at a time, each on its own Rayon pool; the results do not depend
    // on the number of threads.
    for chunk in pending.chunks(3) {
        std::thread::scope(|s| -> Result<()> {
            let handles: Vec<_> = chunk
                .iter()
                .map(|&j| {
                    let (phases, new_world) = (&phases, &new_world);
                    s.spawn(move || -> Result<Value> {
                        let name = phase(j);
                        let pair = || replicate_pair(phases, &name, j, ticks, new_world);
                        world_pool(a.threads)?.install(|| phases.result(&name, pair))
                    })
                })
                .collect();
            for h in handles {
                h.join()
                    .map_err(|_| anyhow::anyhow!("replicate worker thread panicked"))??;
            }
            Ok(())
        })?;
        eprintln!("[replicates] pairs {chunk:?} done after {:.1}s", phases.wall_s());
    }
    // An earlier call with other --pairs may have finished more of them here.
    let mut pairs = BTreeMap::new();
    for j in 0..REPLICATE_PAIRS {
        if let Some(row) = phases.saved_result::<Value>(&phase(j))? {
            pairs.insert(j, row);
        }
    }
    let part = ReplicatePart { key, pairs };
    if part.pairs.len() == REPLICATE_PAIRS {
        save_replicates(out, &part, &phases.record()?)?;
        return phases.finish();
    }
    let done = PairList(part.pairs.keys().copied().collect());
    let name = format!("paired_replicates.pairs_{done}.json");
    save(out, &name, &part)?;
    println!("saved pairs {done} to {}", out.join(name).display());
    Ok(())
}

fn replicate_pair(
    phases: &Phases,
    name: &str,
    j: usize,
    ticks: &ReplicateTicks,
    new_world: &(impl Fn(u64) -> Result<World> + Sync),
) -> Result<Value> {
    let seed = protocol::draw(CANONICAL_SEED, 0, j as u64, 81);
    let run = |sub: &str, end: u64, start: &dyn Fn() -> Result<World>| -> Result<World> {
        let (w, ()) = phases.step(
            &format!("{name}/{sub}"),
            || Ok((start()?, ())),
            |w, _| w.tick >= end,
            |w, _| sim(w.step()),
        )?;
        sim(w.audit())?;
        Ok(w)
    };
    let parent = run("parent", ticks.spinup, &|| new_world(seed))?;
    let end = ticks.spinup + ticks.run;
    let branch = |sub: &str, lip: bool| -> Result<Value> {
        let w = run(sub, end, &|| {
            let mut w = parent.clone();
            if lip {
                w.geo.trigger_lip(parent.tick + 1);
            }
            Ok(w)
        })?;
        let q = w.life.metrics();
        Ok(json!({
            "biomass": q.biomass,
            "population": q.population,
            "deaths": q.deaths,
            "omega": w.geo.ocean_omega(&w.ledger),
            "temperature_k": w.geo.temperature_k(),
            "drift": drift(&w)
        }))
    };
    Ok(json!({
        "seed": seed,
        "end_tick": end,
        "physics": physics_json(&parent),
        "control": branch("control", false)?,
        "lip": branch("lip", true)?
    }))
}

/// `REPLICATES` stays the plain list of rows the assessment reads; the key and how the rows were
/// made go beside it.
fn save_replicates(out: &Path, all: &ReplicatePart, record: &Value) -> Result<()> {
    ensure!(
        all.pairs.keys().copied().eq(0..REPLICATE_PAIRS),
        "not all {REPLICATE_PAIRS} pairs are there"
    );
    save(out, REPLICATES_RECORD, record)?;
    save(out, REPLICATES, &all.pairs.values().collect::<Vec<_>>())
}

/// Joins parts whose keys are equal: one binary, contract, profile and photon ratio. They must
/// have been made with the frozen contract and the tick counts `ticks`.
fn merge_replicates(out: &Path, parts: &[PathBuf], ticks: &ReplicateTicks) -> Result<()> {
    let required = Key::from_iter([
        ("contract_blake3".to_string(), json!(verification::FROZEN_GATES)),
        ("ticks".to_string(), json!(ticks)),
    ]);
    let mut all: Option<ReplicatePart> = None;
    let mut from = Vec::new();
    for path in parts {
        let part: ReplicatePart = store::read_json(path)?;
        let mut made_with = part.key.clone();
        made_with.retain(|k, _| required.contains_key(k));
        let diff = phases::key_difference(&made_with, &required);
        ensure!(
            diff.is_empty(),
            "{} was not made with the protocol, not merging:\n  {}",
            path.display(),
            diff.join("\n  ")
        );
        let pairs = PairList(part.pairs.keys().copied().collect());
        from.push(json!({ "file": path.display().to_string(), "pairs": pairs.to_string() }));
        let Some(all) = &mut all else {
            all = Some(part);
            continue;
        };
        let diff = phases::key_difference(&all.key, &part.key);
        ensure!(
            diff.is_empty(),
            "{} was made with another key than {}, not merging:\n  {}",
            path.display(),
            parts[0].display(),
            diff.join("\n  ")
        );
        for (j, row) in part.pairs {
            let old = all.pairs.entry(j).or_insert_with(|| row.clone());
            ensure!(*old == row, "{}: pair {j} differs from an earlier part", path.display());
        }
    }
    let all = all.context("no parts")?;
    let missing: BTreeSet<usize> =
        (0..REPLICATE_PAIRS).filter(|j| !all.pairs.contains_key(j)).collect();
    ensure!(missing.is_empty(), "pairs {} are missing", PairList(missing));
    phases::remove_results(out, [REPLICATES])?;
    save_replicates(out, &all, &json!({ "key": all.key, "merged_from": from }))?;
    println!("saved {}", out.join(REPLICATES).display());
    Ok(())
}

#[derive(Clone, Debug, clap::Args)]
struct EvolutionArgs {
    /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3.
    #[arg(long, default_value_t = PRODUCTION_PROFILE)]
    profile: PhysicsProfile,
    /// Ticks between saves of each world, a multiple of 512. A restart repeats at most these.
    #[arg(long, default_value_t = 8_192)]
    save_every: u64,
    /// Threads per world; two or three worlds run at once. Default 6 and 4.
    #[arg(long)]
    threads: Option<usize>,
    /// Delete the saved phases and the results in --out and start again.
    #[arg(long, default_value_t = false)]
    fresh: bool,
}

/// Tick counts of a gate run. Only tests use others than `frozen`.
#[derive(Clone, Copy, Debug, Serialize)]
struct EvolutionTicks {
    calibration: u64,
    canonical: u64,
    twin: u64,
    viral: u64,
    cataclysm: u64,
    impact_checkpoint: u64,
    lip_checkpoint: u64,
    snowball: u64,
    land_wait_day: u64,
    land: u64,
}

impl EvolutionTicks {
    fn frozen() -> Result<Self> {
        let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
        let gate = |section: &str, key: &str| {
            contract.get_u64(section, key).map_err(anyhow::Error::msg)
        };
        Ok(Self {
            calibration: gate("gate2.a", "calibration_ticks")?,
            canonical: gate("gate2.a", "ticks")?,
            twin: 256,
            viral: gate("gate2.c", "ticks")?,
            cataclysm: gate("gate2.d", "ticks")?,
            impact_checkpoint: 257,
            lip_checkpoint: 32_768,
            snowball: 32 * protocol::DAY,
            land_wait_day: protocol::DAY,
            land: 20_000,
        })
    }
}

/// Ticks per batch of the canonical history. Its world checkpoints fall on batch ends only.
const HISTORY_BATCH: u64 = 512;
const HISTORY_SNAPSHOT: u64 = 8_192;

/// Writes the canonical history. The database commits before the world checkpoint of the same
/// tick, so after a kill it is level with that checkpoint or ahead of it. Ticks it already
/// holds are stepped again, compared with it and not written twice.
struct HistoryRecorder {
    db: History,
    stored: u64,
    end: u64,
    trace: Vec<Trace>,
}

impl HistoryRecorder {
    fn open(path: &Path, w: &World, end: u64) -> Result<Self> {
        let mut db = History::open(path)?;
        let stored = if db.ids()?.is_empty() {
            ensure!(w.tick == 0, "{} is empty, the world is at tick {}", path.display(), w.tick);
            db.create(0, "canonical", w)?;
            0
        } else {
            db.resume(0)?
        };
        ensure!(
            stored >= w.tick && (stored % HISTORY_BATCH == 0 || stored == end),
            "{} ends at tick {stored}, which does not fit the checkpoint at tick {}",
            path.display(),
            w.tick
        );
        let recorder = Self {
            db,
            stored,
            end,
            trace: Vec::with_capacity(HISTORY_BATCH as usize),
        };
        recorder.compare(w)?;
        Ok(recorder)
    }

    fn snapshot_at(&self, tick: u64) -> bool {
        tick % HISTORY_SNAPSHOT == 0 || tick == self.end
    }

    fn compare(&self, w: &World) -> Result<()> {
        let mut same = self.db.trace(0, w.tick)? == Trace::observe(w);
        if same && self.snapshot_at(w.tick) {
            same = sim(self.db.restore(0, w.tick)?.hash())? == sim(w.hash())?;
        }
        ensure!(same, "canonical history differs from the resumed world at tick {}", w.tick);
        Ok(())
    }

    /// Call after every step.
    fn record(&mut self, w: &World) -> Result<()> {
        if w.tick <= self.stored {
            if w.tick % HISTORY_BATCH == 0 || w.tick == self.stored {
                self.compare(w)?;
            }
            return Ok(());
        }
        self.trace.push(Trace::observe(w));
        if self.trace.len() as u64 == HISTORY_BATCH || w.tick == self.end {
            self.db.commit(0, w, &self.trace, self.snapshot_at(w.tick))?;
            self.trace.clear();
        }
        Ok(())
    }
}

/// State of one cataclysm fork besides its world.
#[derive(Default, Serialize, Deserialize)]
struct CataclysmFork {
    ckpt: Option<checkpoints::Entry>,
    series: Vec<Value>,
}

/// Deletes everything an earlier gate run left in `out`: the report first, the database last.
fn remove_gate_run(out: &Path) -> Result<()> {
    let reports = [
        "evolution_proof.json",
        "evolution_run.json",
        "calibration.json",
        "viral_2c.json",
        "land_fixture.json",
        "qa_checkpoints/index.json",
    ];
    phases::remove_results(out, reports)?;
    let files = GATE_CHECKPOINTS.map(|name| format!("qa_checkpoints/{name}.gnsz"));
    phases::remove_results(out, files.iter().map(String::as_str))?;
    // The log goes first: a new database must never meet the log of an old one.
    phases::remove_results(out, ["canonical.sqlite-wal", "canonical.sqlite-shm", "canonical.sqlite"])
}

fn evolution(out: &Path, a: &EvolutionArgs, ticks: &EvolutionTicks) -> Result<()> {
    let profile = a.profile;
    let evo_ticks = ticks.canonical;
    ensure!(
        a.save_every > 0 && a.save_every % HISTORY_BATCH == 0,
        "--save-every must be a multiple of {HISTORY_BATCH}, the length of a history batch"
    );
    let db_path = out.join("canonical.sqlite");
    let dir = out.join("evolution_phases");
    phases::refuse_orphan(&dir, &db_path, a.fresh)?;
    let key = phase_key(profile, ticks)?;
    let phases =
        Phases::open(&dir, "evolution", key, a.save_every, a.fresh, || remove_gate_run(out))?;
    let phases = &phases;
    let ratio = calibrate(out, profile, ticks.calibration, a.threads, phases)?;
    phases.bind("photon_ratio", json!(ratio))?;
    let qa = out.join("qa_checkpoints");
    fs::create_dir_all(&qa)?;
    let mut entries = Vec::new();
    let mut w = new_with_profile(profile)?;
    w.life.photon_ratio = ratio;
    let initial = w.life.metrics();
    let baseline = obs(&w);
    let mut control = w.clone();
    control.life.mutations_enabled = false;

    // Run canonical 200k (with SQLite history) and zero-mutation control 200k concurrently (`2 x 6t`).
    let db_path_ref: &Path = &db_path;
    let (w, control): (World, World) = std::thread::scope(|s| -> Result<(World, World)> {
        let h_canon = s.spawn(move || -> Result<World> {
            let run = || -> Result<World> {
                let mut history: Option<HistoryRecorder> = None;
                let (w, ()) = phases.step(
                    "canonical",
                    || Ok((w, ())),
                    |w, _| w.tick >= evo_ticks,
                    |w, _| {
                        let recorder = match &mut history {
                            Some(h) => h,
                            None => history.insert(HistoryRecorder::open(db_path_ref, w, evo_ticks)?),
                        };
                        sim(w.step())?;
                        recorder.record(w)
                    },
                )?;
                drop(history);
                ensure!(db_path_ref.exists(), "{} is gone", db_path_ref.display());
                let db = History::open(db_path_ref)?;
                db.flush()?;
                let restored = db.restore(0, w.tick)?;
                ensure!(
                    sim(restored.hash())? == sim(w.hash())?,
                    "canonical restore differs"
                );
                drop(db);
                sim(w.audit())?;
                Ok(w)
            };
            world_pool(a.threads.unwrap_or(6))?.install(|| phases.watch("canonical", run))
        });
        let h_ctrl = s.spawn(move || -> Result<World> {
            let run = || -> Result<World> {
                let (control, ()) = phases.step(
                    "control",
                    || Ok((control, ())),
                    |w, _| w.tick >= evo_ticks,
                    |w, _| sim(w.step()),
                )?;
                sim(control.audit())?;
                Ok(control)
            };
            world_pool(a.threads.unwrap_or(6))?.install(|| phases.watch("control", run))
        });
        let w = h_canon
            .join()
            .map_err(|_| anyhow::anyhow!("canonical thread panicked"))??;
        let control = h_ctrl
            .join()
            .map_err(|_| anyhow::anyhow!("control thread panicked"))??;
        Ok((w, control))
    })?;

    // Gate 2A is scored with the switches the world ran with. The old call, which fixes all four
    // to off, is kept beside it so the change stays visible.
    let taxis_world = w.life.taxis_assay_world(CANONICAL_SEED);
    let motility_drift_ratio = taxis_world.diagnostics.v_ratio;
    let taxis_gain_vs_shuffled = taxis_world.diagnostics.taxis_gain;
    let (hardcoded_v_ratio, hardcoded_taxis_gain) =
        sim_life::taxis_assay(&w.life.organisms, CANONICAL_SEED);

    entries.push(write_gate_checkpoint(
        &qa,
        "canonical-200k",
        &w,
        &format!(
            "Full individual-based 2,562-cell spherical evolution from 16 paid one-node founders frozen at tick 200,000. {}",
            physics_sentence(&w)
        ),
    )?);

    let mut twin = w.clone();
    sim(twin.advance(evo_ticks + ticks.twin))?;
    entries.push(write_gate_checkpoint(
        &qa,
        "forked-twin",
        &twin,
        &format!(
            "Unintervened deterministic fork 256 ticks after the 200k canonical checkpoint. {}",
            physics_sentence(&twin)
        ),
    )?);

    // Gate 2C: 60,000-tick molecular viral coevolution twin fork + 7th checkpoint (`viral-2c.gnsz`)!
    let viral_run = ViralRun {
        ticks: ticks.viral,
        threads: a.threads.unwrap_or(6),
        phases,
    };
    let (viral_entry, viral_report, _) =
        run_viral_2c_phases(&w, &qa, out, None, "viral_2c.json", true, &viral_run)?;
    if let Some(ve) = viral_entry {
        entries.push(ve);
    }

    // Gate 2D: 262,144-tick Impact & LIP twin forks + checkpoints (`bolide-impact`, `lip-eruption`).
    // Run all 3 independent scenarios concurrently on dedicated 4-thread Rayon pools (`3 x 4t`, bit-exact).
    let qa_ref: &Path = &qa;
    let w_ref: &World = &w;
    let mut curves = BTreeMap::new();
    let cat_runs: Result<Vec<(&'static str, (Option<checkpoints::Entry>, Value))>> =
        std::thread::scope(|s| {
            let handles: Vec<_> = ["control", "impact", "lip"]
                .into_iter()
                .map(|scenario| {
                    s.spawn(move || -> Result<(&'static str, (Option<checkpoints::Entry>, Value))> {
                        let phase = format!("cataclysm_{scenario}");
                        let run_fork = || -> Result<(Option<checkpoints::Entry>, Value)> {
                            let origin = w_ref.tick;
                            let (fork, state) = phases.step(
                                &phase,
                                || {
                                    let mut fork = w_ref.clone();
                                    if scenario == "impact" {
                                        fork.geo.trigger_impact(origin + 1);
                                    }
                                    if scenario == "lip" {
                                        fork.geo.trigger_lip(origin + 1);
                                    }
                                    let series = vec![obs(&fork)];
                                    Ok((fork, CataclysmFork { ckpt: None, series }))
                                },
                                |fork, _| fork.tick >= origin + ticks.cataclysm,
                                |fork, state| {
                                    sim(fork.step())?;
                                    let t = fork.tick - origin;
                                    if scenario == "impact" && t == ticks.impact_checkpoint {
                                        state.ckpt = Some(write_gate_checkpoint(
                                            qa_ref,
                                            "bolide-impact",
                                            fork,
                                            &format!(
                                                "Paired bolide impact twin at end of its finite 256-tick plume injection with crater, Ir ejecta, tsunami, and PAR extinction. {}",
                                                physics_sentence(fork)
                                            ),
                                        )?);
                                    }
                                    if scenario == "lip" && t == ticks.lip_checkpoint {
                                        state.ckpt = Some(write_gate_checkpoint(
                                            qa_ref,
                                            "lip-eruption",
                                            fork,
                                            &format!(
                                                "Paired mantle-plume LIP twin at day two of its progressive SO2/CO2 volcanic release. {}",
                                                physics_sentence(fork)
                                            ),
                                        )?);
                                    }
                                    if t % 2048 == 0 {
                                        state.series.push(obs(fork));
                                    }
                                    Ok(())
                                },
                            )?;
                            sim(fork.audit())?;
                            let val = json!({
                                "series": state.series,
                                "atomic_drift": drift(&fork),
                                "hash": sim(fork.hash())?
                            });
                            Ok((state.ckpt, val))
                        };
                        let result = world_pool(a.threads.unwrap_or(4))?
                            .install(|| phases.result(&phase, run_fork))?;
                        Ok((scenario, result))
                    })
                })
                .collect();
            let mut out_vec = Vec::with_capacity(handles.len());
            for h in handles {
                out_vec.push(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("cataclysm fork thread panicked"))??,
                );
            }
            Ok(out_vec)
        });
    for (scenario, (ckpt, val)) in cat_runs? {
        if let Some(ce) = ckpt {
            entries.push(ce);
        }
        curves.insert(scenario, val);
    }

    // Run Snowball glacier and Terrestrial rain-river checkpoints concurrently (`2 x 6t`).
    let ((snow_tick, ice, frozen_bands, snow_entry), (land_entry, land_result)) =
        std::thread::scope(|s| -> Result<((u64, i64, usize, Option<checkpoints::Entry>), (Option<checkpoints::Entry>, Value))> {
            let h_snow = s.spawn(move || -> Result<(u64, i64, usize, Option<checkpoints::Entry>)> {
                let run_fork = || -> Result<(u64, i64, usize, Option<checkpoints::Entry>)> {
                    let (snow, ()) = phases.step(
                        "snowball",
                        || {
                            let mut snow = w_ref.clone();
                            snow.geo.solar_factor = 0.55;
                            Ok((snow, ()))
                        },
                        |snow, _| snow.tick >= w_ref.tick + ticks.snowball,
                        |snow, _| sim(snow.step()),
                    )?;
                    sim(snow.audit())?;
                    let ice = snow.ledger.amount(Pool::Ice, Species::Water);
                    let frozen_bands = snow.geo.temps.iter().filter(|x| **x < 273.15).count();
                    let entry = if ice > 0 && frozen_bands == snow.geo.temps.len() {
                        Some(write_gate_checkpoint(
                            qa_ref,
                            "snowball-glacier",
                            &snow,
                            &format!(
                                "Reduced-luminosity snowball fork after 32 days with all climate bands below freezing and active glacial ice inventory. {}",
                                physics_sentence(&snow)
                            ),
                        )?)
                    } else {
                        None
                    };
                    Ok((snow.tick, ice, frozen_bands, entry))
                };
                world_pool(a.threads.unwrap_or(6))?.install(|| phases.result("snowball", run_fork))
            });
            let h_land = s.spawn(move || -> Result<(Option<checkpoints::Entry>, Value)> {
                let run_fork = || terrestrial(w_ref, qa_ref, ticks, phases);
                world_pool(a.threads.unwrap_or(6))?.install(|| phases.result("terrestrial", run_fork))
            });
            let snow_out = h_snow
                .join()
                .map_err(|_| anyhow::anyhow!("snowball thread panicked"))??;
            let land_out = h_land
                .join()
                .map_err(|_| anyhow::anyhow!("terrestrial thread panicked"))??;
            Ok((snow_out, land_out))
        })?;
    if let Some(se) = snow_entry {
        entries.push(se);
    }
    if let Some(e) = land_entry {
        entries.push(e);
    }
    // Some of these were written by an earlier session.
    for e in &entries {
        checkpoints::load(&qa, e).with_context(|| {
            format!("{} no longer matches its phase; --fresh repeats the run", e.file)
        })?;
    }
    save(out, "land_fixture.json", &land_result)?;
    save(&qa, "index.json", &entries)?;

    let traits = w
        .life
        .organisms
        .iter()
        .map(|o| o.phenotype())
        .collect::<Vec<_>>();
    let body_geometry = w
        .life
        .organisms
        .iter()
        .map(|o| o.body_geometry())
        .collect::<Vec<_>>();
    let body_traits = w
        .life
        .organisms
        .iter()
        .map(|o| json!({"nodes": o.nodes, "coordinates": o.phenotype(), "geometry": o.body_geometry()}))
        .collect::<Vec<_>>();

    save(
        out,
        "evolution_proof.json",
        &json!({
            "certified": false,
            "seed": CANONICAL_SEED,
            "wall_seconds": phases.wall_s(),
            "ticks": evo_ticks,
            "physics": physics_json(&w),
            "control_physics": physics_json(&control),
            "initial": initial,
            "canonical": w.life.metrics(),
            "control": control.life.metrics(),
            "motility_drift_ratio": motility_drift_ratio,
            "taxis_gain_vs_shuffled": taxis_gain_vs_shuffled,
            "taxis_world_settings": taxis_world,
            "taxis_hardcoded_settings_off": {
                "motility_drift_ratio": hardcoded_v_ratio,
                "taxis_gain_vs_shuffled": hardcoded_taxis_gain,
                "settings": sim_life::TaxisWorldSettings::default(),
            },
            "canonical_hash": sim(w.hash())?,
            "atomic_drift": drift(&w),
            "control_atomic_drift": drift(&control),
            "initial_planet": baseline,
            "final_planet": obs(&w),
            "traits": traits,
            "body_geometry": body_geometry,
            "body_traits": body_traits,
            "cataclysm": curves,
            "viral_coevolution": viral_report,
            "snowball": {
                "ticks": snow_tick,
                "ice_umol": ice,
                "frozen_bands": frozen_bands
            },
            "checkpoints": entries
        }),
    )?;
    // Kept out of the report, which must not depend on interruptions.
    let history: String = phases.result("canonical_history", || {
        History::open(&db_path)?.content_blake3()
    })?;
    let mut record = phases.record()?;
    record["canonical_history_blake3"] = json!(history);
    save(out, "evolution_run.json", &record)?;
    phases.finish()
}

fn mechanisms(out: &Path) -> Result<()> {
    let mut hashes = vec![];
    let mut snapshots = vec![];
    let run_for_threads = |n: usize| -> Result<(String, String)> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .stack_size(8 * 1024 * 1024)
            .build()?;
        pool.install(|| -> Result<(String, String)> {
            let mut w = new()?;
            sim(w.advance(5000))?;
            let mut g = w.geo.clone();
            let mut l = w.ledger.clone();
            sim(g.planet_only(&mut l, 5000, YEAR - 1))?;
            for tick in YEAR..=YEAR + 65_536 {
                sim(g.tick(tick, &mut l))?;
            }
            Ok((
                sim(w.hash())?,
                blake3::hash(&bincode::serialize(&(g, l))?)
                    .to_hex()
                    .to_string(),
            ))
        })
    };
    for n in [1usize, 4, 16] {
        let pair = run_for_threads(n)?;
        hashes.push(pair.0);
        snapshots.push(pair.1);
    }
    let (hash_8t, snap_8t) = run_for_threads(8usize)?;
    ensure!(
        hashes.windows(2).all(|p| p[0] == p[1])
            && snapshots.windows(2).all(|p| p[0] == p[1])
            && hash_8t == hashes[0]
            && snap_8t == snapshots[0],
        "thread-count divergence"
    );

    // Full observer + telemetry tracking ON vs OFF parity over 5,000 ticks.
    let mut a = new()?;
    let mut b = a.clone();
    b.life.track_stroke_telemetry = true;
    b.life.track_ecology_ledger = true;
    b.life.track_predation_events = true;
    b.life.track_mutation_stats = true;
    for i in 1..=5000 {
        sim(a.step())?;
        sim(b.step())?;
        if i % 8 == 0 {
            let observer = |w: &World, scale: f64| {
                let mut bins = BTreeMap::new();
                for o in &w.life.organisms {
                    *bins
                        .entry((o.phenotype()[1] * scale) as i64)
                        .or_insert(0usize) += 1;
                }
                bins
            };
            std::hint::black_box(observer(&a, 4.0));
            std::hint::black_box(observer(&b, 128.0));
        }
    }
    let h_obs_a = sim(a.hash())?;
    let h_obs_b = sim(b.hash())?;
    ensure!(h_obs_a == h_obs_b, "observer/telemetry divergence");

    // Serial vs parallel Phase-6 fallback parity on Candidate v2.1 dense benchmark.
    let mut w_p6_par = sim(World::new_saturated_benchmark(CANONICAL_SEED, 256, 256))?;
    let mut w_p6_ser = w_p6_par.clone();
    w_p6_par.life.set_force_serial_p6_fallback(false);
    w_p6_ser.life.set_force_serial_p6_fallback(true);
    sim(w_p6_par.advance(64))?;
    sim(w_p6_ser.advance(64))?;
    ensure!(
        w_p6_par.life.p6_parallel_orgloop_ticks >= 7
            && w_p6_par.life.p6_parallel_orgloop_ticks + w_p6_par.life.p6_serial_orgloop_ticks == 8,
        "w_p6_par did not exercise parallel Phase-6 orgloop as expected (par={}, ser={})",
        w_p6_par.life.p6_parallel_orgloop_ticks,
        w_p6_par.life.p6_serial_orgloop_ticks
    );
    ensure!(
        w_p6_ser.life.p6_serial_orgloop_ticks == 8 && w_p6_ser.life.p6_parallel_orgloop_ticks == 0,
        "w_p6_ser did not force serial Phase-6 orgloop exclusively (par={}, ser={})",
        w_p6_ser.life.p6_parallel_orgloop_ticks,
        w_p6_ser.life.p6_serial_orgloop_ticks
    );
    let h_p6_par = sim(w_p6_par.hash())?;
    let h_p6_ser = sim(w_p6_ser.hash())?;
    ensure!(
        h_p6_par == h_p6_ser,
        "serial vs parallel Phase-6 fallback divergence"
    );

    // SIMD dispatch parity (`Scalar` == `Sse2` == `Avx2`) on Candidate v2.1 benchmark.
    let w_simd_base = sim(World::new_saturated_benchmark(CANONICAL_SEED, 256, 256))?;
    let pool_1t = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let simd_hashes: Vec<String> = pool_1t.install(|| -> Result<Vec<String>> {
        let mut out_h = Vec::with_capacity(3);
        for mode in [
            sim_life::SimdMode::Scalar,
            sim_life::SimdMode::Sse2,
            sim_life::SimdMode::Avx2,
        ] {
            let mut wm = w_simd_base.clone();
            wm.life.simd_mode = mode;
            sim(wm.advance(32))?;
            out_h.push(sim(wm.hash())?);
        }
        Ok(out_h)
    })?;
    ensure!(
        simd_hashes.windows(2).all(|p| p[0] == p[1]),
        "SIMD Scalar/Sse2/Avx2 divergence: {simd_hashes:?}"
    );

    // Mid-window v12 pack/unpack save-restore parity across active mid-window claims and partial carries.
    let mut w_mid = sim(World::new_saturated_benchmark(CANONICAL_SEED, 256, 256))?;
    {
        let food = sim(sim_life::reactions::Reaction::Photosynthesis.react(&mut w_mid.ledger, 800))?;
        w_mid
            .ledger
            .transfer(Pool::Living, Pool::Detritus, Species::Organic, food)
            .map_err(anyhow::Error::msg)?;
        let c_hot = w_mid
            .life
            .organisms
            .first()
            .map(|o| o.cell % CELLS)
            .unwrap_or(0);
        w_mid.life.deposit_bed_detritus(c_hot, food);
        w_mid.ocean_chem = sim_world::ocean_chem::OceanChem::new(&w_mid.geo, &w_mid.ledger);
    }
    sim(w_mid.advance(13))?;
    ensure!(
        w_mid.tick % 8 != 0
            && (!w_mid.life.pending_bed_contacts.is_empty()
                || !w_mid.life.pending_pelagic_claims.is_empty()
                || !w_mid.life.pending_pred_contacts.is_empty()
                || w_mid.life.organisms.iter().any(|o| o.fix_residue0() > 0.0)),
        "expected live mid-window claims/carries at tick {}",
        w_mid.tick
    );
    let (_h_mid, packed_mid) = pack(&w_mid)?;
    let mut w_mid_restored = unpack(&packed_mid)?;
    sim(w_mid.advance(19))?;
    sim(w_mid_restored.advance(19))?;
    let h_mid_unint = sim(w_mid.hash())?;
    let h_mid_rest = sim(w_mid_restored.hash())?;
    ensure!(
        h_mid_unint == h_mid_rest,
        "mid-window v12 pack/unpack divergence across L1 boundary"
    );
    ensure!(
        drift(&w_mid).iter().all(|d| d == "0"),
        "mid-window pack/unpack drift: {:?}",
        drift(&w_mid)
    );

    // Separate crowded >= 1,000-cyst germination/dormancy stress test under Candidate v2.1 defaults.
    let mut w_cyst = new()?;
    let wet_cells: Vec<(usize, f64)> = (0..CELLS)
        .filter_map(|c| {
            let elev = w_cyst.geo.elevation_m(c, w_cyst.tick);
            let sea = w_cyst.geo.sea_level_m(w_cyst.tick);
            if elev.is_finite() && sea.is_finite() && elev < sea - 0.2 {
                Some((c, elev))
            } else {
                None
            }
        })
        .collect();
    ensure!(!wet_cells.is_empty(), "no wet cells for cyst stress test");
    let mut g_phot = sim_life::development::basal(false);
    g_phot.loci[0].weights = [21_500, 1_400, -900, -1_200, -1_200, 8_600, -3_200, -4_000];
    let g_chemo = sim_life::development::basal(true);
    let mut g_graz = sim_life::development::anguilliform_swimmer_fixture();
    g_graz.loci[0].weights = [-20_000, -20_000, 30_000, -12_000, -12_000, 6_000, 26_000, -4_500];
    let target_cysts = 1_200usize;
    let base_sp_id = 9_999_000u64;
    for k in 0..target_cysts {
        let (wc, elev) = wet_cells[k % wet_cells.len()];
        let m_sp = sim(sim_life::reactions::Reaction::Photosynthesis.react(&mut w_cyst.ledger, 16))?;
        let gx = ((k % 7) as f64 - 3.0) * 0.18;
        let gy = (((k / 7) % 7) as f64 - 3.0) * 0.18;
        let genome = match k % 3 {
            0 => g_phot.clone(),
            1 => g_chemo.clone(),
            _ => g_graz.clone(),
        };
        let sp_id = base_sp_id + k as u64;
        w_cyst.life.spores.push(sim_life::DormantSpore {
            id: sp_id,
            parent: 1,
            orig_birth_tick: 1,
            generation: 2,
            cell: wc,
            position: [gx, gy, elev + 0.01],
            genome,
            biomass: m_sp,
            autotrophic_stock: m_sp as f64,
            encyst_tick: 0,
            fixed: 4,
            ingested: if k % 3 == 2 { 5 } else { 0 },
            oxidized: 2,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 0,
            dismantled_struct_c: if k % 3 == 2 { 6 } else { 0 },
        });
        w_cyst.patho.ensure_host(sp_id);
    }
    w_cyst.ocean_chem = sim_world::ocean_chem::OceanChem::new(&w_cyst.geo, &w_cyst.ledger);
    sim(w_cyst.audit())?;
    let t_cyst0 = Instant::now();
    sim(w_cyst.advance(128))?;
    let cyst_elapsed_ms = t_cyst0.elapsed().as_millis();
    let cyst_drift = drift(&w_cyst);
    ensure!(
        cyst_drift.iter().all(|d| d == "0"),
        "crowded cyst stress atomic drift: {cyst_drift:?}"
    );
    sim(w_cyst.audit())?;
    ensure!(
        w_cyst.patho_missing_death_origins == 0,
        "crowded cyst stress missing death origins: {}",
        w_cyst.patho_missing_death_origins
    );
    ensure!(
        w_cyst.life.total_substep_clamp_count == 0,
        "crowded cyst stress substep clamps: {}",
        w_cyst.life.total_substep_clamp_count
    );
    ensure!(
        w_cyst.life.total_substep_nonfinite_recoveries == 0,
        "crowded cyst stress nonfinite recoveries: {}",
        w_cyst.life.total_substep_nonfinite_recoveries
    );

    let mut coarse = vec![];
    for enabled in [false, true] {
        let mut w = new()?;
        w.geo.weather_enabled = enabled;
        sim(w.geo.planet_only(&mut w.ledger, 0, 10 * YEAR))?;
        coarse.push(blake3::hash(&sim(w.geo.macro_hash())?).to_hex().to_string());
    }
    ensure!(
        coarse[0] == coarse[1],
        "weather feedback changed coarse state"
    );

    let (_h, packed) = pack(&a)?;
    ensure!(
        sim(unpack(&packed)?.hash())? == sim(a.hash())?,
        "checkpoint roundtrip"
    );
    let mut corrupt = packed.clone();
    corrupt[18] ^= 1;
    ensure!(unpack(&corrupt).is_err(), "corrupt checkpoint accepted");

    let spatial = spatial_diagnostics(out)?;

    save(
        out,
        "mechanisms.json",
        &json!({
            "threads": [1, 4, 16],
            "state_5000": hashes,
            "async_plate_commit": snapshots,
            "state_5000_8t": hash_8t,
            "async_plate_commit_8t": snap_8t,
            "coarse_10_years": coarse,
            "observer_5000": h_obs_b,
            "observer_telemetry_parity": h_obs_a == h_obs_b,
            "serial_p6_fallback_parity": h_p6_par == h_p6_ser,
            "simd_parity_scalar_sse2_avx2": simd_hashes,
            "mid_window_pack_unpack_parity": h_mid_unint == h_mid_rest,
            "cyst_stress": {
                "initial_cysts": target_cysts,
                "remaining_cysts": w_cyst.life.spores.len(),
                "population": w_cyst.life.individual_count(),
                "elapsed_ms": cyst_elapsed_ms as u64,
                "rejected_attempts": w_cyst.life.spore_wake_rejected_attempts,
                "rejected_distinct": w_cyst.life.spore_wake_rejected_distinct,
                "atomic_drift": cyst_drift,
                "substep_clamp_count": w_cyst.life.total_substep_clamp_count,
                "substep_nonfinite_recoveries": w_cyst.life.total_substep_nonfinite_recoveries,
                "missing_death_origins": w_cyst.patho_missing_death_origins
            },
            "atomic_drift": drift(&a),
            "checkpoint_corruption_rejected": true,
            "orbital_samples_at_5000": a.samples(Channel::Orbital, 0, 8).len(),
            "spatial_diagnostics": spatial
        }),
    )
}

fn audit(out: &Path) -> Result<()> {
    let dir = out.join("qa_checkpoints");
    let entries = checkpoints::list(&dir)?;
    ensure!(!entries.is_empty(), "empty catalog");
    for e in &entries {
        checkpoints::load(&dir, e)?;
    }
    let db = History::reader(&out.join("canonical.sqlite"))?;
    let w = db.restore(0, 200_000)?;
    ensure!(
        entries
            .iter()
            .any(|e| e.name == "canonical-200k" && Some(&e.state_blake3) == w.hash().ok().as_ref()),
        "canonical database and manifest disagree"
    );
    println!(
        "{} checkpoint files decoded and hash verified",
        entries.len()
    );
    Ok(())
}

fn run_diag_fused(out_path: Option<&Path>) -> Result<()> {
    const N_TICKS: u64 = 64;
    // The hash is pinned for this profile, whatever the production profile is.
    const PINNED_PROFILE: PhysicsProfile = PhysicsProfile::V21Base;
    const PINNED_HASH: &str = "f75f866c2e93a7f31a1ca29116bc6f47eb26d0fca80d20987b9002e838bae5ea";

    let mut w = sim(World::new_saturated_benchmark_with_profile(
        CANONICAL_SEED,
        4096,
        16384,
        PINNED_PROFILE,
    ))?;
    let physics = physics_json(&w);
    let _ = sim(w.seed_viral_strains(2))?;
    sim(w.advance(8))?;
    sim(w.audit())?;

    let mut w_raw = w.clone();
    let mut w_diag = w;
    w_diag.world_stage_diag = Some(Box::default());
    w_diag.life.fused_stage_diag = Some(Box::default());

    let pool8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;

    let raw_ns = pool8.install(|| -> Result<u128> {
        let t0 = Instant::now();
        sim(w_raw.advance(8 + N_TICKS))?;
        Ok(t0.elapsed().as_nanos())
    })?;
    let diag_ns = pool8.install(|| -> Result<u128> {
        let t0 = Instant::now();
        sim(w_diag.advance(8 + N_TICKS))?;
        Ok(t0.elapsed().as_nanos())
    })?;

    ensure!(w_raw.tick == 8 + N_TICKS && w_diag.tick == 8 + N_TICKS, "unexpected final tick");
    sim(w_raw.audit())?;
    sim(w_diag.audit())?;
    let raw_hash = sim(w_raw.hash())?;
    let diag_hash = sim(w_diag.hash())?;
    ensure!(
        raw_hash == diag_hash,
        "diag-fused hash mismatch: raw={raw_hash} diag={diag_hash}"
    );
    ensure!(
        raw_hash == PINNED_HASH,
        "diag-fused pinned hash mismatch: got {raw_hash} expected {PINNED_HASH}"
    );

    let ws = w_diag
        .world_stage_diag
        .take()
        .context("missing world_stage_diag")?;
    let ls = w_diag
        .life
        .fused_stage_diag
        .take()
        .context("missing fused_stage_diag")?;
    ensure!(ws.ticks == N_TICKS && ls.ticks == N_TICKS, "tick count mismatch");

    let ms = |ns: u64| ns as f64 / 1.0e6 / (N_TICKS as f64);
    let raw_ms_per_tick = raw_ns as f64 / 1.0e6 / (N_TICKS as f64);
    let diag_ms_per_tick = diag_ns as f64 / 1.0e6 / (N_TICKS as f64);

    let ws_sum_ns = ws.pre_life_geo_ns
        + ws.pre_life_hashes_ns
        + ws.pre_life_refresh_env_ns
        + ws.pre_life_other_ns
        + ws.life_tick_ns
        + ws.post_ocean_bio_ns
        + ws.post_deaths_ns
        + ws.post_patho_excise_ns
        + ws.post_l1_field_ns
        + ws.post_l1_ocean_fvm_ns
        + ws.post_patho_hosts_ns
        + ws.post_patho_field_ns
        + ws.post_weathering_ns;

    let ls_sum_ns = ls.pre_broadcast_ns
        + ls.stage0_wall_ns
        + ls.stage_a_p1_wall_ns
        + ls.stage_b_wall_ns
        + ls.stage_c_p2_wall_ns
        + ls.post_p5b_scatter_ns
        + ls.post_p5b_crossed_ns
        + ls.post_p5b_merge_ns
        + ls.post_bc_overhead_ns
        + ls.swept_pred_capture_ns
        + ls.phase6_l1_visser_ns
        + ls.phase6_l1_canopy_ns
        + ls.phase6_meta_holling_ns
        + ls.phase6_meta_eco_prep_ns
        + ls.phase6_meta_org_slice_ns
        + ls.phase6_l2_dev_ns
        + ls.phase6_meta_repro_ns
        + ls.phase6_other_ns;

    let bcast_sum_ns = ls.stage0_wall_ns
        + ls.stage_a_p1_wall_ns
        + ls.stage_b_wall_ns
        + ls.stage_c_p2_wall_ns;

    let sizes = sim_life::struct_sizes_bytes();
    let bns = sim_life::brain_and_sense_size_bytes();

    let doc = json!({
        "ticks": N_TICKS,
        "threads": 8,
        "physics": physics,
        "raw_ms_per_tick": raw_ms_per_tick,
        "diag_ms_per_tick": diag_ms_per_tick,
        "raw_tps": if raw_ms_per_tick > 0.0 { 1000.0 / raw_ms_per_tick } else { 0.0 },
        "raw_hash": raw_hash,
        "diag_hash": diag_hash,
        "hashes_match": raw_hash == diag_hash && raw_hash == PINNED_HASH,
        "zero_drift": true,
        "struct_sizes_bytes": {
            "organism": sizes[0],
            "mechanics_cache": sizes[1],
            "predictive_forebrain": sizes[2],
            "local_sensory_input": sizes[3],
            "global_legged_job": sizes[4],
            "global_pelagic_job": sizes[5],
            "brain_and_sense": bns,
        },
        "world_stages_ms": {
            "total_step": ms(ws.total_step_ns),
            "pre_life_geo": ms(ws.pre_life_geo_ns),
            "pre_life_hashes": ms(ws.pre_life_hashes_ns),
            "pre_life_refresh_env": ms(ws.pre_life_refresh_env_ns),
            "pre_life_other": ms(ws.pre_life_other_ns),
            "life_tick": ms(ws.life_tick_ns),
            "post_ocean_bio": ms(ws.post_ocean_bio_ns),
            "post_deaths": ms(ws.post_deaths_ns),
            "post_patho_excise": ms(ws.post_patho_excise_ns),
            "post_l1_field": ms(ws.post_l1_field_ns),
            "post_l1_ocean_fvm": ms(ws.post_l1_ocean_fvm_ns),
            "post_patho_hosts": ms(ws.post_patho_hosts_ns),
            "post_patho_field": ms(ws.post_patho_field_ns),
            "post_weathering": ms(ws.post_weathering_ns),
        },
        "world_accounted_ms_per_tick": ms(ws_sum_ns),
        "world_unaccounted_ms_per_tick": ms(ws.total_step_ns) - ms(ws_sum_ns),
        "life_stages_ms": {
            "total_life": ms(ls.total_life_ns),
            "pre_broadcast": ms(ls.pre_broadcast_ns),
            "stage0_wall": ms(ls.stage0_wall_ns),
            "stage0_w0_merge": ms(ls.stage0_w0_merge_ns),
            "stage_a_p1_wall": ms(ls.stage_a_p1_wall_ns),
            "stage_b_wall": ms(ls.stage_b_wall_ns),
            "stage_b_merge": ms(ls.stage_b_merge_ns),
            "stage_c_p2_wall": ms(ls.stage_c_p2_wall_ns),
            "post_p2_flora_drain": ms(ls.post_p2_flora_drain_ns),
            "fused_bcast_total": ms(bcast_sum_ns),
            "post_p5b_scatter": ms(ls.post_p5b_scatter_ns),
            "post_p5b_crossed": ms(ls.post_p5b_crossed_ns),
            "post_p5b_merge": ms(ls.post_p5b_merge_ns),
            "post_bc_overhead": ms(ls.post_bc_overhead_ns),
            "swept_pred_capture": ms(ls.swept_pred_capture_ns),
            "phase6_l1_visser": ms(ls.phase6_l1_visser_ns),
            "phase6_l1_canopy": ms(ls.phase6_l1_canopy_ns),
            "phase6_meta_holling": ms(ls.phase6_meta_holling_ns),
            "phase6_meta_eco_prep": ms(ls.phase6_meta_eco_prep_ns),
            "phase6_meta_org_slice": ms(ls.phase6_meta_org_slice_ns),
            "phase6_l2_dev": ms(ls.phase6_l2_dev_ns),
            "phase6_meta_repro": ms(ls.phase6_meta_repro_ns),
            "phase6_other": ms(ls.phase6_other_ns),
        },
        "life_accounted_ms_per_tick": ms(ls_sum_ns),
        "life_unaccounted_ms_per_tick": ms(ls.total_life_ns) - ms(ls_sum_ns),
        "counters": {
            "stage0_cache_hits": ls.stage0_cache_hits,
            "stage0_cache_misses": ls.stage0_cache_misses,
            "p5b_crossed_orgs": ls.p5b_crossed_orgs,
            "swept_fast_skip_ticks": ls.swept_fast_skip_ticks,
            "swept_sparse_ticks": ls.swept_sparse_ticks,
            "swept_par_ticks": ls.swept_par_ticks,
        },
    });

    let serialized = serde_json::to_string_pretty(&doc)?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, &serialized)?;
    }
    println!("{serialized}");
    Ok(())
}

fn run_diag_swim(ckpt: &Path, out_path: Option<&Path>) -> Result<()> {
    const AMPS: [Option<f64>; 8] = [
        None,
        Some(0.00544),
        Some(0.02),
        Some(0.05),
        Some(0.10),
        Some(0.25),
        Some(0.50),
        Some(0.80),
    ];

    let raw = fs::read(ckpt).with_context(|| format!("read {}", ckpt.display()))?;
    let w = unpack(&raw)?;
    let (cohort_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(&w.life.organisms);

    let mut cohort_rows: Vec<sim_life::SwimDiagRow> = Vec::new();
    for &idx in &cohort_idx {
        if let Some(o) = w.life.organisms.get(idx) {
            cohort_rows.extend(sim_life::diag_swim_probe_r2(
                &format!("cohort_{}", o.id),
                o,
                &AMPS,
                w.seed,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_settled_interoception,
                w.life.use_funded_target_slew,
            ));
        }
    }

    let mut canonical_rows: Vec<sim_life::SwimDiagRow> = Vec::new();
    for n in [3usize, 5, 8] {
        let c_org = sim_life::canonical_anguilliform_swimmer(n);
        canonical_rows.extend(sim_life::diag_swim_probe_r2(
            &format!("canonical_anguilliform_{n}"),
            &c_org,
            &AMPS,
            w.seed,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_settled_interoception,
            w.life.use_funded_target_slew,
        ));
    }

    fn median_val(vals: &[f64]) -> Option<f64> {
        let mut v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        if n % 2 == 1 {
            Some(v[n / 2])
        } else {
            Some(0.5 * (v[n / 2 - 1] + v[n / 2]))
        }
    }

    fn summarize_by_amp(rows: &[sim_life::SwimDiagRow], amps: &[Option<f64>]) -> Value {
        let mut out = serde_json::Map::new();
        for &amp_opt in amps {
            let key = match amp_opt {
                None => "native".to_string(),
                Some(a) => format!("A={a:.5}"),
            };
            let sub: Vec<&sim_life::SwimDiagRow> = rows
                .iter()
                .filter(|r| match (r.stroke_amp_requested, amp_opt) {
                    (None, None) => true,
                    (Some(x), Some(y)) => (x - y).abs() < 1e-12,
                    _ => false,
                })
                .collect();
            let v_ratios: Vec<f64> = sub.iter().map(|r| r.v_ratio).collect();
            let net_v_ratios: Vec<f64> = sub.iter().map(|r| r.net_disp_v_ratio).collect();
            let disp_1t: Vec<f64> = sub.iter().map(|r| r.disp_1t_m).collect();
            let disp_256t: Vec<f64> = sub.iter().map(|r| r.disp_256t_m).collect();
            let funded_amp: Vec<f64> = sub.iter().map(|r| r.funded_amp_mean).collect();
            let atp_ceil: Vec<f64> = sub.iter().map(|r| r.atp_ceil_uj_per_tick).collect();
            let atp_exact: Vec<f64> = sub.iter().map(|r| r.atp_exact_uj_per_tick).collect();
            let ceil_over_exact: Vec<f64> = sub
                .iter()
                .filter(|r| r.atp_exact_uj_per_tick > 1e-12)
                .map(|r| r.atp_ceil_uj_per_tick / r.atp_exact_uj_per_tick)
                .collect();
            let ceil_pct: Vec<f64> = sub.iter().map(|r| r.atp_ceil_8t_pct_of_maint).collect();
            let exact_pct: Vec<f64> = sub.iter().map(|r| r.atp_exact_8t_pct_of_maint).collect();
            let p_drag: Vec<f64> = sub.iter().map(|r| r.p_drag_uj_per_tick).collect();
            let ex_over_drag: Vec<f64> = sub.iter().filter_map(|r| r.atp_exact_over_p_drag).collect();
            let node_rel: Vec<f64> = sub.iter().map(|r| r.mean_node_rel_speed_ms).collect();
            let com_rel: Vec<f64> = sub.iter().map(|r| r.com_rel_speed_ms).collect();
            let n_over_c: Vec<f64> = sub.iter().filter_map(|r| r.node_over_com_speed_ratio).collect();
            let max_v = v_ratios.iter().copied().fold(0.0f64, f64::max);
            let mean_d1 = if disp_1t.is_empty() {
                None
            } else {
                Some(disp_1t.iter().sum::<f64>() / disp_1t.len() as f64)
            };
            out.insert(
                key,
                json!({
                    "n": sub.len(),
                    "median_v_ratio": median_val(&v_ratios),
                    "median_net_disp_v_ratio": median_val(&net_v_ratios),
                    "max_v_ratio": max_v,
                    "median_disp_1t_m": median_val(&disp_1t),
                    "mean_disp_1t_m": mean_d1,
                    "median_disp_256t_m": median_val(&disp_256t),
                    "median_funded_amp_mean": median_val(&funded_amp),
                    "median_atp_ceil_uj_per_tick": median_val(&atp_ceil),
                    "median_atp_exact_uj_per_tick": median_val(&atp_exact),
                    "median_ceil_over_exact_ratio": median_val(&ceil_over_exact),
                    "median_atp_ceil_8t_pct_of_maint": median_val(&ceil_pct),
                    "median_atp_exact_8t_pct_of_maint": median_val(&exact_pct),
                    "median_p_drag_uj_per_tick": median_val(&p_drag),
                    "median_atp_exact_over_p_drag": median_val(&ex_over_drag),
                    "median_mean_node_rel_speed_ms": median_val(&node_rel),
                    "median_com_rel_speed_ms": median_val(&com_rel),
                    "median_node_over_com_speed_ratio": median_val(&n_over_c),
                }),
            );
        }
        Value::Object(out)
    }

    let doc = json!({
        "ckpt": ckpt,
        "seed": w.seed,
        "tick": w.tick,
        "cohort_tier": cohort_tier,
        "cohort_size": cohort_idx.len(),
        "cohort_summary_by_amp": summarize_by_amp(&cohort_rows, &AMPS),
        "canonical_summary_by_amp": summarize_by_amp(&canonical_rows, &AMPS),
        "cohort_rows": cohort_rows,
        "canonical_rows": canonical_rows,
    });
    let serialized = serde_json::to_string_pretty(&doc)?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, &serialized)?;
    }
    println!("{serialized}");
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        verification::validate_gate_contract(),
        "frozen threshold digest mismatch"
    );
    if !matches!(args.mode, Mode::DiagFused | Mode::DiagSwim { .. }) {
        fs::create_dir_all(&args.out)?;
    }
    match args.mode {
        Mode::Evolution(a) => evolution(&args.out, &a, &EvolutionTicks::frozen()?),
        Mode::CalibrateEcology { profile } => {
            let ticks = EvolutionTicks::frozen()?.calibration;
            calibrate(&args.out, profile, ticks, None, &Phases::unsaved()).map(|_| ())
        }
        Mode::Mechanisms => mechanisms(&args.out),
        Mode::Ablations => {
            let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
            let sigma_min = contract
                .get_f64("gate1", "ablation_sigma_gt")
                .map_err(anyhow::Error::msg)?;
            let res = ablations::run_matrix(sigma_min)?;
            save(&args.out, "ablations.json", &res)?;
            ensure!(
                res["all_passed"].as_bool().unwrap_or(false),
                "one or more subsystem ablations failed > {sigma_min}-sigma threshold"
            );
            Ok(())
        }
        Mode::SaturationBench { profile } => {
            let res = bench::run_saturation_bench(profile)?;
            save(&args.out, "performance.json", &res)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::SaturationBenchR2b => {
            let res = bench_r2b::run_saturation_bench_r2b()?;
            save(&args.out, "performance.json", &res)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::ProfileR2b => {
            let res = bench_r2b::run_profile_r2b()?;
            save(&args.out, "profile_r2b.json", &res)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::AbSlew => {
            let res = bench_r2b::run_ab_slew()?;
            save(&args.out, "ab_slew.json", &res)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::ViralRefusalBench => {
            let res = bench_r2b::run_viral_refusal_bench()?;
            save(&args.out, "viral_refusal_bench.json", &res)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::Profile8t { profile } => {
            let res = bench::run_profile_8t(profile)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::ConvergeLegged => {
            let res = bench::run_converge_legged()?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::DiagN8 => {
            let res = bench::run_diag_n8()?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::DiagFused => {
            let out_opt = if args.out == Path::new("artifacts") {
                None
            } else {
                Some(args.out.as_path())
            };
            run_diag_fused(out_opt)
        }
        Mode::DiagSwim { ckpt } => {
            let out_opt = if args.out == Path::new("artifacts") {
                None
            } else {
                Some(args.out.as_path())
            };
            run_diag_swim(&ckpt, out_opt)
        }
        Mode::Mutations => mutation_harness::run(Some(&args.out)),
        Mode::Replicates(a) => replicates(&args.out, &a, &ReplicateTicks::PROTOCOL),
        Mode::MergeReplicates { part } => {
            merge_replicates(&args.out, &part, &ReplicateTicks::PROTOCOL)
        }
        Mode::RunWorld(run) => run_world::command(&run, &args.out),
        Mode::ScoreWorlds { ckpt, threads } => score_worlds::command(&ckpt, threads, &args.out),
        Mode::Audit => audit(&args.out),
        Mode::Deep => {
            let w = new()?;
            let result = sim(sim_geo::deep_time(w.geo, w.ledger, 20_000))?;
            save(&args.out, "deep_time.json", &result)
        }
        Mode::RecoveryOrigin => {
            let ckpt = args.out.join("qa_checkpoints").join("canonical-200k.gnsz");
            let mut w = if ckpt.exists() {
                let loaded = unpack(&fs::read(&ckpt)?)?;
                if loaded.seed == CANONICAL_SEED && loaded.tick < YEAR - 128 {
                    loaded
                } else {
                    new()?
                }
            } else {
                new()?
            };
            sim(w.advance(YEAR - 128))?;
            let (_, b) = pack(&w)?;
            fs::write(args.out.join("recovery-origin.gnsz"), b)?;
            Ok(())
        }
        Mode::InspectWorld { ckpt } => {
            let unpacked = unpack_with_provenance(&fs::read(&ckpt)?)?;
            let w = unpacked.world;
            let orgs = &w.life.organisms;
            let n = orgs.len();
            let mut motile_ge08 = 0usize;
            let mut motile_gt03 = 0usize;
            let mut neural_gt01 = 0usize;
            let mut loci_ge3 = 0usize;
            let mut nonzero_wref = 0usize;
            let mut live_land = 0usize;
            let mut modal_sway_n = 0usize;
            let mut sum_drive_w = 0.0f64;
            let mut sum_abs_drive_w = 0.0f64;
            let mut sum_turn_w = 0.0f64;
            let mut sum_abs_turn_w = 0.0f64;
            let mut sum_act0_abs = 0.0f64;
            let mut sum_speed = 0.0f64;
            let mut max_speed = 0.0f64;
            let mut lip_z_sum = 0.0f64;
            let mut lip_n = 0usize;
            let mut min_z_sum = 0.0f64;
            let mut min_n = 0usize;
            let mut h_wet_all = Vec::new();
            let mut h_wet_het = Vec::new();
            let mut h_wet_func_het = Vec::new();
            let sea = w.geo.sea_level_m(w.tick);
            for o in orgs {
                if o.nodes >= 3 && o.expr.muscle >= 0.08 && !o.sessile_anchored {
                    motile_ge08 += 1;
                }
                if o.nodes >= 3 && o.expr.muscle > 0.03 && !o.sessile_anchored {
                    motile_gt03 += 1;
                }
                if o.expr.neural > 0.01 {
                    neural_gt01 += 1;
                }
                if o.genome.loci.len() >= 3 {
                    loci_ge3 += 1;
                }
                if o.brain.w_reflex.iter().flatten().any(|&x| x.abs() > 1e-4) {
                    nonzero_wref += 1;
                }
                if o.body_water_umol > 0 {
                    live_land += 1;
                }
                if o.modal_sway.is_some() {
                    modal_sway_n += 1;
                }
                sum_drive_w += f64::from(o.brain.w_reflex[0][0] + o.brain.w_reflex[0][1]);
                sum_abs_drive_w += f64::from(o.brain.w_reflex[0][0].abs() + o.brain.w_reflex[0][1].abs());
                sum_turn_w += f64::from(o.brain.w_reflex[1][2] + o.brain.w_reflex[1][3]);
                sum_abs_turn_w += f64::from(o.brain.w_reflex[1][2].abs() + o.brain.w_reflex[1][3].abs());
                sum_act0_abs += o.action_vec[0].abs();
                sum_speed += o.active_speed_ms;
                if o.active_speed_ms > max_speed {
                    max_speed = o.active_speed_ms;
                }
                let elev = w.geo.elevation_m(o.cell % CELLS, w.tick);
                if o.land.is_none() && elev < sea {
                    let h_bed = (o.position[2] - elev).max(0.0);
                    h_wet_all.push(h_bed);
                    if o.expr.gut > o.expr.photo && o.expr.gut >= 0.12 {
                        h_wet_het.push(h_bed);
                    }
                    if o.ingested > o.fixed {
                        h_wet_func_het.push(h_bed);
                    }
                }
                if elev < sea - 0.5 {
                    let depth_frac = ((sea - o.position[2]) / (sea - elev)).clamp(0.0, 1.0);
                    if o.expr.mineral < 0.12 && o.expr.lipid > 0.12 {
                        lip_z_sum += depth_frac;
                        lip_n += 1;
                    } else if o.expr.mineral > 0.45 {
                        min_z_sum += depth_frac;
                        min_n += 1;
                    }
                }
            }
            h_wet_all.sort_by(|a, b| a.total_cmp(b));
            h_wet_het.sort_by(|a, b| a.total_cmp(b));
            h_wet_func_het.sort_by(|a, b| a.total_cmp(b));
            let pct_h = |vals: &[f64], q: f64| -> f64 {
                if vals.is_empty() {
                    -1.0
                } else {
                    let idx = ((vals.len() - 1) as f64 * q).round() as usize;
                    vals[idx]
                }
            };
            let cell_pom_total: i64 = w.life.cell_pom().iter().sum();
            let det_total: i64 = w.life.cell_detritus().iter().sum();
            let bed_det_total = (det_total - cell_pom_total).max(0);
            let cell_labile_total: i64 = w.life.cell_labile().iter().sum();
            let detritus_budget = json!({
                "bed_detritus_total": bed_det_total,
                "cell_labile_total": cell_labile_total,
                "cell_pom_total": cell_pom_total,
                "aggregates_count": w.life.aggregates.len(),
                "bed_detritus_ingested": w.life.bed_detritus_ingested,
                "pelagic_detritus_ingested": w.life.pelagic_detritus_ingested,
                "prey_ingested": w.life.prey_ingested,
                "bed_remineralized": w.life.bed_remineralized,
            });
            let cap_telemetry = json!({
                "cap_denied_births": w.life.cap_denied_births,
                "cap_denied_distinct_ticks": w.life.cap_denied_distinct_ticks,
                "cap_denied_vacant_slots": w.life.cap_denied_vacant_slots,
                "spore_cap_denied": w.life.spore_cap_denied,
                "cap_denied_semantics": "unserved_mature_candidate_evaluations",
            });
            let mut wet_o2 = Vec::new();
            let mut wet_h2s = Vec::new();
            for c in 0..CELLS {
                if w.geo.elevation_m(c, w.tick) < sea {
                    wet_o2.push(w.ocean_chem.o2()[c]);
                    wet_h2s.push(w.ocean_chem.h2s()[c]);
                }
            }
            wet_o2.sort_unstable();
            wet_h2s.sort_unstable();
            let mut top: Vec<_> = orgs
                .iter()
                .filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08)
                .collect();
            top.sort_unstable_by_key(|o| (std::cmp::Reverse(o.nodes), o.id));
            let top_sample: Vec<Value> = top.iter().take(12).map(|o| json!({
                "id": o.id,
                "nodes": o.nodes,
                "muscle": (o.expr.muscle * 1000.0).round() / 1000.0,
                "neural": (o.expr.neural * 1000.0).round() / 1000.0,
                "photo": (o.expr.photo * 1000.0).round() / 1000.0,
                "gut": (o.expr.gut * 1000.0).round() / 1000.0,
                "loci": o.genome.loci.len(),
                "inns": o.genome.loci.iter().map(|l| l.innovation).collect::<Vec<_>>(),
                "w_drv": [o.brain.w_reflex[0][0], o.brain.w_reflex[0][1]],
                "w_trn": [o.brain.w_reflex[1][2], o.brain.w_reflex[1][3]],
                "act01": [o.action_vec[0], o.action_vec[1]],
                "v_act": o.active_speed_ms,
                "cell": o.cell,
                "z": o.position[2],
            })).collect();
            let taxis_suite = evaluate_world_taxis_suite(&w);
            let aa_census = anchor_adhesion_census_json(orgs, &w);
            let mut out = json!({
                "checkpoint_format_version": unpacked.format_version,
                "checkpoint_provenance_notes": unpacked.provenance_notes,
                "zero_drift": w.ledger.totals() == w.initial,
                "tick": w.tick,
                "population": n,
                "motile_ge08": motile_ge08,
                "motile_gt03": motile_gt03,
                "neural_gt01": neural_gt01,
                "loci_ge3": loci_ge3,
                "nonzero_wref": nonzero_wref,
                "modal_sway": modal_sway_n,
                "anchor_adhesion_census": aa_census,
                "regeneration_events": w.life.regeneration_events,
                "predation_deaths": w.life.predation_deaths,
                "pred_funnel": pred_funnel_json(&w.life),
                "land_colonization_events": w.life.land_colonization_events,
                "land_births": w.life.land_births,
                "live_land": live_land,
                "mean_drive_w": sum_drive_w / n.max(1) as f64,
                "mean_abs_drive_w": sum_abs_drive_w / n.max(1) as f64,
                "mean_turn_w": sum_turn_w / n.max(1) as f64,
                "mean_abs_turn_w": sum_abs_turn_w / n.max(1) as f64,
                "mean_act0_abs": sum_act0_abs / n.max(1) as f64,
                "mean_active_speed_ms": sum_speed / n.max(1) as f64,
                "max_active_speed_ms": max_speed,
                "taxis_assay": {
                    "v_ratio": taxis_suite.cadence4.v_ratio,
                    "taxis_gain": taxis_suite.cadence4.taxis_gain,
                    "top32_v_ratio": taxis_suite.top32.v_ratio,
                    "top32_taxis_gain": taxis_suite.top32.taxis_gain,
                },
                "taxis_suite": taxis_suite.to_inspect_json(),
            });
            if let Some(m) = out.as_object_mut() {
                m.insert(
                    "buoyancy_depth_frac".to_string(),
                    json!({
                        "lipid_n": lip_n,
                        "lipid_mean_depth_frac": if lip_n > 0 { lip_z_sum / lip_n as f64 } else { -1.0 },
                        "mineral_n": min_n,
                        "mineral_mean_depth_frac": if min_n > 0 { min_z_sum / min_n as f64 } else { -1.0 },
                    }),
                );
                m.insert(
                    "ocean_chem_wet".to_string(),
                    json!({
                        "wet_cells": wet_o2.len(),
                        "o2_min": wet_o2.first().copied().unwrap_or(0),
                        "o2_med": wet_o2.get(wet_o2.len()/2).copied().unwrap_or(0),
                        "o2_max": wet_o2.last().copied().unwrap_or(0),
                        "h2s_min": wet_h2s.first().copied().unwrap_or(0),
                        "h2s_med": wet_h2s.get(wet_h2s.len()/2).copied().unwrap_or(0),
                        "h2s_max": wet_h2s.last().copied().unwrap_or(0),
                    }),
                );
                m.insert(
                    "wet_h_above_bed".to_string(),
                    json!({
                        "all_n": h_wet_all.len(),
                        "all_p10": pct_h(&h_wet_all, 0.10),
                        "all_p50": pct_h(&h_wet_all, 0.50),
                        "all_p90": pct_h(&h_wet_all, 0.90),
                        "het_n": h_wet_het.len(),
                        "het_p10": pct_h(&h_wet_het, 0.10),
                        "het_p50": pct_h(&h_wet_het, 0.50),
                        "het_p90": pct_h(&h_wet_het, 0.90),
                        "func_het_n": h_wet_func_het.len(),
                        "func_het_p10": pct_h(&h_wet_func_het, 0.10),
                        "func_het_p50": pct_h(&h_wet_func_het, 0.50),
                        "func_het_p90": pct_h(&h_wet_func_het, 0.90),
                    }),
                );
                m.insert("bed_detritus_ingested".to_string(), json!(w.life.bed_detritus_ingested));
                m.insert("pelagic_detritus_ingested".to_string(), json!(w.life.pelagic_detritus_ingested));
                m.insert("aggregates_count".to_string(), json!(w.life.aggregates.len()));
                m.insert("cell_pom_total".to_string(), json!(cell_pom_total));
                m.insert("bed_detritus_total".to_string(), json!(bed_det_total));
                m.insert("cap_denied_births".to_string(), json!(w.life.cap_denied_births));
                m.insert("spore_cap_denied".to_string(), json!(w.life.spore_cap_denied));
                m.insert("detritus_budget".to_string(), json!(detritus_budget));
                m.insert("cap_telemetry".to_string(), json!(cap_telemetry));
                m.insert("arena_capacity_audit".to_string(), json!(arena_capacity_audit(&w)));
                m.insert("r2_audit".to_string(), json!(r2_world_audit_json(&w)));
                m.insert("top_motile_sample".to_string(), json!(top_sample));
            }
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Mode::InspectCohort { ckpt } => {
            let w = unpack(&fs::read(&ckpt)?)?;
            let out = json!({
                "tick": w.tick,
                "seed": w.seed,
                "organisms": w.life.organisms.len(),
                "population_audit": population_genetic_audit(&w.life.organisms, w.seed),
                "ablation_audit": cohort_ablation_audit(
                    &w.life.organisms,
                    w.seed,
                    w.life.use_prepaid_stroke_escrow,
                    w.life.disable_fixed_rollout_candidates,
                    w.life.use_funded_target_slew,
                    w.life.use_settled_interoception,
                ),
                "arena_capacity_audit": arena_capacity_audit(&w),
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Mode::DiagnoseEcology { ckpt, ticks } => {
            let w0 = unpack(&fs::read(&ckpt)?)?;
            let out = diagnose_live_ecology(&w0, ticks);
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Mode::PilotTaxis {
            profile,
            ticks,
            seeds,
            start_seed,
            photon_ratio,
            mutation_rate,
            enable_intralocus_recomb,
            disable_p1,
            p2_eps,
            disable_p3,
            disable_optical_relief,
            use_projected_area_optical,
            enable_f2_same_layer_par,
            use_swept_contact_predation,
            use_non_interpenetrating_birth,
            use_age_expenditure_senescence,
            use_stock_dependent_sediment,
            use_unified_feeding_kernel,
            use_energetic_germination,
            use_prepaid_stroke_escrow,
            use_settled_interoception,
            disable_sh_linear_slip,
            use_physical_modal_admission,
            disable_fixed_rollout_candidates,
            use_funded_target_slew,
            save_ckpt,
            diagnostic_strain_cap,
            diagnostic_phase2_threshold,
        } => {
            // 1. Exact symmetry & zero-bias audit (basal founders + mutation sampler + mirrored cues).
            let mut basal_all_zero = true;
            for vent in [false, true] {
                let b = sim_life::brain::PredictiveForebrain::from_genome(&sim_life::development::basal(vent));
                if b.w_act.iter().flatten().any(|&x| x != 0.0)
                    || b.w_reflex.iter().flatten().any(|&x| x != 0.0)
                    || b.w_val.iter().any(|&x| x != 0.0)
                {
                    basal_all_zero = false;
                }
            }
            let mut mirror_bias_max = 0.0f64;
            for side in [-1.0f64, 1.0] {
                let mut b = sim_life::brain::PredictiveForebrain::from_genome(&sim_life::development::basal(false));
                let mut s = protocol::LocalSensoryInput::default();
                for h_i in 0..16 {
                    s.eye_hexels[h_i] = if (h_i % 4 < 2) ^ (side > 0.0) { 0.9 } else { 0.1 };
                }
                s.reserves = 0.5;
                b.observe_full(&s, [0.0; 4], 0.04, 0.2, 0, sim_life::mechanics::DT);
                mirror_bias_max = mirror_bias_max.max(b.action_vec()[1].abs());
            }
            let mut nonzero_mirror_equiv_max = 0.0f64;
            let mut mirror_nonzero_tested = 0usize;
            for i in 0..100u64 {
                let mut g_sym = sim_life::development::basal((i & 1) == 1);
                for step in 0..24u64 {
                    sim_life::development::mutate(&mut g_sym, 9001, step + 1, i * 31 + step, 1.0);
                }
                let mut b_base = sim_life::brain::PredictiveForebrain::from_genome(&g_sym);
                b_base.w_act[1] = [0.0; sim_life::brain::N_LAT];
                b_base.w_reflex[1][0] = 0.0;
                b_base.w_reflex[1][1] = 0.0;
                if b_base.w_reflex[1][2].abs() < 1e-4
                    && b_base.w_reflex[1][3].abs() < 1e-4
                    && b_base.w_reflex[1][5].abs() < 1e-4
                {
                    continue;
                }
                mirror_nonzero_tested += 1;
                let mut act_pos = 0.0;
                let mut act_neg = 0.0;
                for side in [-1.0f64, 1.0] {
                    let mut b = b_base.clone();
                    let mut s = protocol::LocalSensoryInput::default();
                    for h_i in 0..16 {
                        s.eye_hexels[h_i] = if (h_i % 4 < 2) ^ (side > 0.0) { 0.9 } else { 0.1 };
                    }
                    s.chemicals[2] = 0.5 * side;
                    s.reserves = 0.5;
                    b.observe_full(&s, [0.0; 4], 0.0, 0.3, 0, sim_life::mechanics::DT);
                    if side > 0.0 {
                        act_pos = b.action_vec()[1];
                    } else {
                        act_neg = b.action_vec()[1];
                    }
                }
                nonzero_mirror_equiv_max = nonzero_mirror_equiv_max.max((act_pos + act_neg).abs());
            }
            // Sample 4,000 duplicated offspring from basal founders to verify unbiased 50/50 signs, zeros, & inn%16 channels.
            let mut pos_drv = 0usize;
            let mut neg_drv = 0usize;
            let mut zero_drv = 0usize;
            let mut pos_trn = 0usize;
            let mut neg_trn = 0usize;
            let mut zero_trn = 0usize;
            let mut pos_chem_trn = 0usize;
            let mut neg_chem_trn = 0usize;
            let mut zero_chem_trn = 0usize;
            let mut quad = [0usize; 4]; // [++, +-, -+, --]
            let mut chem_quad = [0usize; 4]; // [++, +-, -+, --]
            let mut mod16_total = [0usize; 16];
            let mut mod16_act = [[0usize; 4]; 16];
            for i in 0..4000u64 {
                let mut g = sim_life::development::basal((i & 1) == 1);
                for step in 0..24u64 {
                    sim_life::development::mutate(&mut g, 9001, step + 1, i * 31 + step, 1.0);
                }
                for l in &g.loci {
                    if l.innovation >= 2 {
                        let k = (l.innovation as usize) % 16;
                        mod16_total[k] += 1;
                        let a0 = ((l.innovation >> 4) as usize) % 4;
                        let step = 1 + ((((l.innovation >> 6) & 0xFFFF) * 3) >> 16) as usize;
                        let a1 = (a0 + step) % 4;
                        mod16_act[k][a0] += 1;
                        mod16_act[k][a1] += 1;
                    }
                }
                let b = sim_life::brain::PredictiveForebrain::from_genome(&g);
                let wd = f64::from(b.w_reflex[0][0] + b.w_reflex[0][1]);
                let wt = f64::from(b.w_reflex[1][2] + b.w_reflex[1][3]);
                let wc = f64::from(b.w_reflex[1][5]);
                if wd > 1e-6 { pos_drv += 1; } else if wd < -1e-6 { neg_drv += 1; } else { zero_drv += 1; }
                if wt > 1e-6 { pos_trn += 1; } else if wt < -1e-6 { neg_trn += 1; } else { zero_trn += 1; }
                if wc > 1e-6 { pos_chem_trn += 1; } else if wc < -1e-6 { neg_chem_trn += 1; } else { zero_chem_trn += 1; }
                if wd.abs() > 1e-6 && wt.abs() > 1e-6 {
                    let qi = usize::from(wd < 0.0) * 2 + usize::from(wt < 0.0);
                    quad[qi] += 1;
                }
                if wd.abs() > 1e-6 && wc.abs() > 1e-6 {
                    let qi = usize::from(wd < 0.0) * 2 + usize::from(wc < 0.0);
                    chem_quad[qi] += 1;
                }
            }

            let mut ms_pos_drv = 0usize;
            let mut ms_neg_drv = 0usize;
            let mut ms_zero_drv = 0usize;
            let mut ms_pos_trn = 0usize;
            let mut ms_neg_trn = 0usize;
            let mut ms_zero_trn = 0usize;
            let mut ms_pos_chem_trn = 0usize;
            let mut ms_neg_chem_trn = 0usize;
            let mut ms_zero_chem_trn = 0usize;
            let mut ms_per_seed = Vec::new();
            for mut_seed in 9001u64..=9005u64 {
                let (mut s_pd, mut s_nd, mut s_pt, mut s_nt, mut s_pct, mut s_nct) = (0usize, 0, 0, 0, 0, 0);
                for i in 0..20_000u64 {
                    let mut g = sim_life::development::basal((i & 1) == 1);
                    for step in 0..24u64 {
                        sim_life::development::mutate(&mut g, mut_seed, step + 1, i * 31 + step, 1.0);
                    }
                    let b = sim_life::brain::PredictiveForebrain::from_genome(&g);
                    let wd = f64::from(b.w_reflex[0][0] + b.w_reflex[0][1]);
                    let wt = f64::from(b.w_reflex[1][2] + b.w_reflex[1][3]);
                    let wc = f64::from(b.w_reflex[1][5]);
                    if wd > 1e-6 { ms_pos_drv += 1; s_pd += 1; } else if wd < -1e-6 { ms_neg_drv += 1; s_nd += 1; } else { ms_zero_drv += 1; }
                    if wt > 1e-6 { ms_pos_trn += 1; s_pt += 1; } else if wt < -1e-6 { ms_neg_trn += 1; s_nt += 1; } else { ms_zero_trn += 1; }
                    if wc > 1e-6 { ms_pos_chem_trn += 1; s_pct += 1; } else if wc < -1e-6 { ms_neg_chem_trn += 1; s_nct += 1; } else { ms_zero_chem_trn += 1; }
                }
                ms_per_seed.push(json!({
                    "seed": mut_seed,
                    "pos_trn": s_pt,
                    "neg_trn": s_nt,
                    "p_pos_trn": s_pt as f64 / (s_pt + s_nt).max(1) as f64,
                    "p_pos_drv": s_pd as f64 / (s_pd + s_nd).max(1) as f64,
                    "p_pos_chem_trn": s_pct as f64 / (s_pct + s_nct).max(1) as f64,
                }));
            }

            // 2. Multi-seed 20k-tick pilot from basal founders (parallelized cleanly in chunks of 3).
            if let Some(ref ckpt_dir) = save_ckpt {
                fs::create_dir_all(ckpt_dir)?;
            }
            let save_ckpt_ref = save_ckpt.as_deref();
            let seed_list: Vec<u64> =
                (start_seed..start_seed + seeds).map(|k| CANONICAL_SEED + k as u64).collect();
            let mut seed_reports = Vec::new();
            for chunk in seed_list.chunks(3) {
                let batch: Vec<Value> = std::thread::scope(|sc| {
                    let handles: Vec<_> = chunk
                        .iter()
                        .map(|&sd| {
                            sc.spawn(move || -> Result<Value> {
                                let pool = rayon::ThreadPoolBuilder::new()
                                    .num_threads(2)
                                    .stack_size(8 * 1024 * 1024)
                                    .build()?;
                                pool.install(|| -> Result<Value> {
                                    let mut w = sim(World::new_with_profile(sd, profile))?;
                                    if let Some(pr) = photon_ratio {
                                        w.life.photon_ratio = pr;
                                    }
                                    if let Some(mr) = mutation_rate {
                                        w.life.mutation_rate = mr;
                                    }
                                    if let Some(v) = enable_intralocus_recomb {
                                        w.life.enable_intralocus_recomb = v;
                                    }
                                    if let Some(v) = disable_p1 {
                                        w.life.disable_p1_interface_mix = v;
                                    }
                                    if let Some(eps) = p2_eps {
                                        w.life.set_p2_spatial_eps(eps);
                                    }
                                    if let Some(v) = disable_p3 {
                                        w.life.disable_p3_mass_action_bed = v;
                                    }
                                    let eff_d_rel =
                                        disable_optical_relief.unwrap_or(w.life.disable_optical_relief);
                                    let eff_proj_a = use_projected_area_optical
                                        .unwrap_or(w.life.use_projected_area_optical);
                                    let eff_f2_par = enable_f2_same_layer_par
                                        .unwrap_or(w.life.enable_f2_same_layer_par);
                                    w.life.set_optical_modes(eff_d_rel, eff_proj_a, eff_f2_par);
                                    let eff_swept = use_swept_contact_predation
                                        .unwrap_or(w.life.use_swept_contact_predation);
                                    let eff_non_interp = use_non_interpenetrating_birth
                                        .unwrap_or(w.life.use_non_interpenetrating_birth);
                                    w.life.set_predation_birth_modes(eff_swept, eff_non_interp);
                                    let eff_sen = use_age_expenditure_senescence
                                        .unwrap_or(w.life.use_age_expenditure_senescence);
                                    let eff_sed = use_stock_dependent_sediment
                                        .unwrap_or(w.life.use_stock_dependent_sediment);
                                    w.life.set_stage_c_modes(eff_sen, eff_sed);
                                    let eff_ufk = use_unified_feeding_kernel
                                        .unwrap_or(w.life.use_unified_feeding_kernel);
                                    let eff_germ = use_energetic_germination
                                        .unwrap_or(w.life.use_energetic_germination);
                                    w.life.set_v21_biophysical_modes(eff_ufk, eff_germ);
                                    let eff_prepaid = use_prepaid_stroke_escrow
                                        .unwrap_or(w.life.use_prepaid_stroke_escrow);
                                    w.life.set_prepaid_stroke_escrow(eff_prepaid);
                                    let eff_settled_intero = use_settled_interoception
                                        .unwrap_or(w.life.use_settled_interoception);
                                    let eff_disable_sh_slip = disable_sh_linear_slip
                                        .unwrap_or(w.life.disable_sh_linear_slip());
                                    let eff_phys_modal = use_physical_modal_admission
                                        .unwrap_or(w.life.use_physical_modal_admission);
                                    let eff_disable_rollout = disable_fixed_rollout_candidates
                                        .unwrap_or(w.life.disable_fixed_rollout_candidates);
                                    let eff_funded_slew = use_funded_target_slew
                                        .unwrap_or(w.life.use_funded_target_slew);
                                    // Only an explicit slip switch ends the water renewal of a profile.
                                    let renewal =
                                        disable_sh_linear_slip.is_none() && w.life.water_renewal_on();
                                    w.life.set_r2_modes(
                                        eff_settled_intero,
                                        eff_disable_sh_slip,
                                        eff_phys_modal,
                                        eff_disable_rollout,
                                        eff_funded_slew,
                                    );
                                    w.life.set_water_renewal(renewal);
                                    w.life.track_mutation_stats = true;
                                    w.life.track_stroke_telemetry = true;
                                    w.life.track_ecology_ledger = true;
                                    w.patho_clade_log = Some(std::collections::BTreeMap::new());
                                    if diagnostic_strain_cap.is_some()
                                        || diagnostic_phase2_threshold.is_some()
                                    {
                                        let (cap, phase2) = profile.strain_arena_overrides();
                                        sim(w.patho.arena.try_set_diagnostic_cap_overrides(
                                            diagnostic_strain_cap.unwrap_or(cap),
                                            diagnostic_phase2_threshold.unwrap_or(phase2),
                                        ))?;
                                    }
                                    let mut funnel = D5bFunnelTracker::new(&w);
                                    let mut hazards = NodeBucketHazardObserver::default();
                                    let mut checkpoints = Vec::new();
                                    let mut senescence_deaths = 0u64;
                                    for t in 1..=ticks {
                                        hazards.observe_pre_step(&w);
                                        sim(w.step())?;
                                        hazards.observe_post_step(&w);
                                        senescence_deaths += w
                                            .last_step_deaths
                                            .iter()
                                            .filter(|d| matches!(d.cause, protocol::DeathCause::Senescence))
                                            .count() as u64;
                                        funnel.observe_tick(&w, t);
                                        if t == 5_000 || t == 10_000 || t == ticks {
                                            let orgs = &w.life.organisms;
                                            let n_neu05 = orgs.iter().filter(|o| o.expr.neural > 0.05).count();
                                            let n_neu01 = orgs.iter().filter(|o| o.expr.neural > 0.01).count();
                                            let motile: Vec<_> = orgs
                                                .iter()
                                                .filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08)
                                                .collect();
                                            let mot_act0 = if motile.is_empty() {
                                                0.0
                                            } else {
                                                motile.iter().map(|o| o.action_vec[0].abs()).sum::<f64>()
                                                    / motile.len() as f64
                                            };
                                            let mot_spd = if motile.is_empty() {
                                                0.0
                                            } else {
                                                motile.iter().map(|o| o.active_speed_ms).sum::<f64>()
                                                    / motile.len() as f64
                                            };
                                            checkpoints.push(json!({
                                                "tick": w.tick,
                                                "pop": orgs.len(),
                                                "motile": motile.len(),
                                                "neural_gt01": n_neu01,
                                                "neural_gt05": n_neu05,
                                                "mot_mean_act0": mot_act0,
                                                "mot_mean_speed": mot_spd,
                                                "predation_deaths": w.life.predation_deaths,
                                                "senescence_deaths": senescence_deaths,
                                                "birth_placement_denied": w.life.birth_placement_denied,
                                                "modal_sway": orgs.iter().filter(|o| o.modal_sway.is_some()).count(),
                                            }));
                                        }
                                    }
                                    let d5b_funnel = funnel.finalize(&w, ticks);
                                    let d5b_tissue_stratified = build_d5b_tissue_stratified(&w.life.organisms);
                                    w.life.track_stroke_telemetry = false;
                                    w.life.track_ecology_ledger = false;
                                    w.patho_clade_log = None;
                                    // Fixed-cohort taxis assays evaluated through shared WorldTaxisSuite (identical to inspect-world).
                                    let taxis_suite = evaluate_world_taxis_suite(&w);
                                    let _cohort_tier = taxis_suite.cohort_tier;
                                    let _cohort_idx = &taxis_suite.cohort_idx;
                                    // Joint phenotype & predation eligibility census + evolved duplicated-locus channel distribution.
                                    let orgs_now = &w.life.organisms;
                                    let motile_and_neu05 = orgs_now.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08 && o.expr.neural > 0.05).count();
                                    let motile_and_gut012 = orgs_now.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08 && o.expr.gut >= 0.12).count();
                                    let pred_joint_ready = orgs_now.iter().filter(|o| o.is_live_bite_eligible()).count();
                                    let one_node_anchored = orgs_now.iter().filter(|o| o.nodes == 1 && o.sessile_anchored).count();
                                    let two_node_anchored = orgs_now.iter().filter(|o| o.nodes == 2 && o.sessile_anchored).count();
                                    let multi_node_anchored = orgs_now.iter().filter(|o| o.nodes >= 3 && o.sessile_anchored).count();
                                    let total_anchored = orgs_now.iter().filter(|o| o.sessile_anchored).count();
                                    let unanchored_modal_count = orgs_now.iter().filter(|o| !o.sessile_anchored && o.modal_sway.is_some()).count();
                                    let pilot_aa_census = anchor_adhesion_census_json(orgs_now, &w);
                                    let active_swimmers = orgs_now.iter().filter(|o| o.active_speed_ms > 0.002).count();
                                    let sea_now = w.geo.sea_level_m(w.tick);
                                    let mut wet_density_sum = 0.0f64;
                                    let mut min_density_kg_m3 = f64::INFINITY;
                                    let mut wet_buoy_n = 0usize;
                                    let mut pos_buoyant_n = 0usize;
                                    let mut within_2cm_surface_n = 0usize;
                                    let mut h_wet_all = Vec::new();
                                    let mut h_wet_het = Vec::new();
                                    let mut h_wet_func_het = Vec::new();
                                    for o in orgs_now {
                                        if o.land.is_none() {
                                            let elev = w.geo.elevation_m(o.cell % CELLS, w.tick);
                                            if elev < sea_now {
                                                let rho = o.live_density_kg_m3();
                                                wet_buoy_n += 1;
                                                wet_density_sum += rho;
                                                if rho < min_density_kg_m3 {
                                                    min_density_kg_m3 = rho;
                                                }
                                                if rho < 1025.0 {
                                                    pos_buoyant_n += 1;
                                                }
                                                if (sea_now - o.position[2]).max(0.0) <= 0.02 {
                                                    within_2cm_surface_n += 1;
                                                }
                                                let h_bed = (o.position[2] - elev).max(0.0);
                                                h_wet_all.push(h_bed);
                                                if o.expr.gut > o.expr.photo && o.expr.gut >= 0.12 {
                                                    h_wet_het.push(h_bed);
                                                }
                                                if o.ingested > o.fixed {
                                                    h_wet_func_het.push(h_bed);
                                                }
                                            }
                                        }
                                    }
                                    h_wet_all.sort_by(|a, b| a.total_cmp(b));
                                    h_wet_het.sort_by(|a, b| a.total_cmp(b));
                                    h_wet_func_het.sort_by(|a, b| a.total_cmp(b));
                                    let pct_h = |vals: &[f64], q: f64| -> f64 {
                                        if vals.is_empty() {
                                            -1.0
                                        } else {
                                            vals[((vals.len() - 1) as f64 * q).round() as usize]
                                        }
                                    };
                                    let cell_pom_total: i64 = w.life.cell_pom().iter().sum();
                                    let det_total: i64 = w.life.cell_detritus().iter().sum();
                                    let bed_det_total = (det_total - cell_pom_total).max(0);
                                    let cell_labile_total: i64 = w.life.cell_labile().iter().sum();
                                    let buried_detritus_total = (bed_det_total - cell_labile_total).max(0);
                                    let detritus_budget = json!({
                                        "bed_detritus_total": bed_det_total,
                                        "cell_labile_total": cell_labile_total,
                                        "buried_detritus_total": buried_detritus_total,
                                        "cell_pom_total": cell_pom_total,
                                        "aggregates_count": w.life.aggregates.len(),
                                        "bed_detritus_ingested": w.life.bed_detritus_ingested,
                                        "pelagic_detritus_ingested": w.life.pelagic_detritus_ingested,
                                        "prey_ingested": w.life.prey_ingested,
                                        "bed_remineralized": w.life.bed_remineralized,
                                    });
                                    let cap_telemetry = json!({
                                        "cap_denied_births": w.life.cap_denied_births,
                                        "cap_denied_distinct_ticks": w.life.cap_denied_distinct_ticks,
                                        "cap_denied_vacant_slots": w.life.cap_denied_vacant_slots,
                                        "spore_cap_denied": w.life.spore_cap_denied,
                                        "cap_denied_semantics": "unserved_mature_candidate_evaluations",
                                    });
                                    let mut distinct_k14_inns = std::collections::BTreeSet::new();
                                    let (mut k3_carriers, mut k3_nodes3, mut k3_mus008, mut k3_mus_mid, mut k3_mus0, mut k3_anchored, mut k3_modal, mut k3_neu002, mut k3_spd) = (0usize, 0, 0, 0, 0, 0, 0, 0, 0);
                                    let mut k3_inn_hist: std::collections::BTreeMap<u32, (usize, i16)> = std::collections::BTreeMap::new();
                                    let mut evolved_mod16_act = [[0usize; 4]; 16];
                                    for o in orgs_now {
                                        let mut has_k3 = false;
                                        for l in &o.genome.loci {
                                            if l.innovation >= 2 {
                                                let k = (l.innovation as usize) % 16;
                                                if k == 14 {
                                                    distinct_k14_inns.insert(l.innovation);
                                                } else if k == 3 {
                                                    has_k3 = true;
                                                    let e = k3_inn_hist.entry(l.innovation).or_insert((0, l.weights[0]));
                                                    e.0 += 1;
                                                }
                                                let a0 = ((l.innovation >> 4) as usize) % 4;
                                                let step = 1 + ((((l.innovation >> 6) & 0xFFFF) * 3) >> 16) as usize;
                                                evolved_mod16_act[k][a0] += 1;
                                                evolved_mod16_act[k][(a0 + step) % 4] += 1;
                                            }
                                        }
                                        if has_k3 {
                                            k3_carriers += 1;
                                            if o.nodes >= 3 { k3_nodes3 += 1; }
                                            if o.expr.muscle >= 0.08 { k3_mus008 += 1; }
                                            else if o.expr.muscle > 0.0 { k3_mus_mid += 1; }
                                            else { k3_mus0 += 1; }
                                            if o.sessile_anchored { k3_anchored += 1; }
                                            if o.modal_sway.is_some() { k3_modal += 1; }
                                            if o.expr.neural > 0.02 { k3_neu002 += 1; }
                                            if o.active_speed_ms > 0.002 { k3_spd += 1; }
                                        }
                                    }
                                    let mut k3_top: Vec<(u32, usize, i16)> = k3_inn_hist.into_iter().map(|(inn, (c, w0))| (inn, c, w0)).collect();
                                    k3_top.sort_by(|a, b| b.1.cmp(&a.1));
                                    k3_top.truncate(3);
                                    let metrics_now = w.life.metrics();
                                    let guard_entries: u64 = w.life.organisms.iter().map(|o| o.mechanics.substep_guard_entries).sum();
                                    let clamp_activations: u64 = w.life.organisms.iter().map(|o| o.mechanics.substep_clamp_count).sum();
                                    let nonfinite_rec: u64 = w.life.organisms.iter().map(|o| o.mechanics.substep_nonfinite_recoveries).sum();
                                    let mut top_sample: Vec<_> = w
                                        .life
                                        .organisms
                                        .iter()
                                        .filter(|o| o.nodes >= 2 && (o.expr.muscle > 0.03 || o.expr.neural > 0.02))
                                        .collect();
                                    top_sample.sort_by(|a, b| {
                                        let sa = a.expr.muscle * a.expr.neural * (a.nodes as f64);
                                        let sb = b.expr.muscle * b.expr.neural * (b.nodes as f64);
                                        sb.total_cmp(&sa)
                                    });
                                    let sample_orgs: Vec<Value> = top_sample
                                        .into_iter()
                                        .take(6)
                                        .map(|o| {
                                            json!({
                                                "id": o.id,
                                                "nodes": o.nodes,
                                                "edges": o.graph.edges.len(),
                                                "loci": o.genome.loci.len(),
                                                "photo": (o.expr.photo * 1000.0).round() / 1000.0,
                                                "gut": (o.expr.gut * 1000.0).round() / 1000.0,
                                                "muscle": (o.expr.muscle * 1000.0).round() / 1000.0,
                                                "neural": (o.expr.neural * 1000.0).round() / 1000.0,
                                                "v_act": o.active_speed_ms,
                                                "act01": [o.action_vec[0], o.action_vec[1]],
                                                "w_drv03": [o.brain.w_reflex[0][0], o.brain.w_reflex[0][1], o.brain.w_reflex[0][2], o.brain.w_reflex[0][3]],
                                                "w_trn03": [o.brain.w_reflex[1][0], o.brain.w_reflex[1][1], o.brain.w_reflex[1][2], o.brain.w_reflex[1][3]],
                                                "w_trn5": o.brain.w_reflex[1][5],
                                            })
                                        })
                                        .collect();
                                    let elemental_deltas = drift(&w);
                                    let elemental_zero_drift = elemental_deltas.iter().all(|x| x == "0");
                                    let cons_audit = w.conservation_audit();
                                    let zero_drift = elemental_zero_drift
                                        && cons_audit.world_audit_ok
                                        && cons_audit.living_water_delta_umol == 0
                                        && cons_audit.living_organic_delta_umol == 0
                                        && cons_audit.particle_partition_delta_umol == 0
                                        && cons_audit.orphan_infected_hosts == 0
                                        && cons_audit.duplicate_host_owners == 0;
                                    let ablation_audit = taxis_suite.ablations.clone();
                                    if let Some(dir) = save_ckpt_ref {
                                        let (_hash, bytes) = pack(&w)?;
                                        fs::write(
                                            dir.join(format!("pilot_{sd}_{ticks}.gnsz")),
                                            bytes,
                                        )?;
                                    }
                                    let buoyancy_census = json!({
                                        "wet_n": wet_buoy_n,
                                        "pos_buoyant_n": pos_buoyant_n,
                                        "frac_pos_buoyant": if wet_buoy_n > 0 { pos_buoyant_n as f64 / wet_buoy_n as f64 } else { 0.0 },
                                        "frac_within_2cm_surface": if wet_buoy_n > 0 { within_2cm_surface_n as f64 / wet_buoy_n as f64 } else { 0.0 },
                                        "mean_density_kg_m3": if wet_buoy_n > 0 { wet_density_sum / wet_buoy_n as f64 } else { 0.0 },
                                        "min_density_kg_m3": if min_density_kg_m3.is_finite() { min_density_kg_m3 } else { 0.0 },
                                    });
                                    let wet_h_json = json!({
                                        "all_n": h_wet_all.len(),
                                        "all_p10": pct_h(&h_wet_all, 0.10),
                                        "all_p50": pct_h(&h_wet_all, 0.50),
                                        "all_p90": pct_h(&h_wet_all, 0.90),
                                        "het_n": h_wet_het.len(),
                                        "het_p10": pct_h(&h_wet_het, 0.10),
                                        "het_p50": pct_h(&h_wet_het, 0.50),
                                        "het_p90": pct_h(&h_wet_het, 0.90),
                                        "func_het_n": h_wet_func_het.len(),
                                        "func_het_p10": pct_h(&h_wet_func_het, 0.10),
                                        "func_het_p50": pct_h(&h_wet_func_het, 0.50),
                                        "func_het_p90": pct_h(&h_wet_func_het, 0.90),
                                    });
                                    let mut seed_json = json!({
                                        "seed": sd,
                                        "ticks": w.tick,
                                        "taxis_suite": taxis_suite.to_inspect_json(),
                                        "ablation_audit": ablation_audit,
                                        "zero_drift": zero_drift,
                                        "flat_field_gain": taxis_suite.flat_check.taxis_gain,
                                        "substep_guard_entries": w.life.total_substep_guard_entries,
                "substep_clamp_activations": w.life.total_substep_clamp_count,
                "substep_nonfinite_recoveries": w.life.total_substep_nonfinite_recoveries,
                "extant_substep_guard_entries": guard_entries,
                "extant_substep_clamp_activations": clamp_activations,
                "extant_substep_nonfinite_recoveries": nonfinite_rec,
                "cohort_telemetry": taxis_suite.tel_b1,
                "raw_transfer_telemetry": taxis_suite.tel_raw,
                "joint_census": {
                    "births_total": metrics_now.births,
                    "deaths_total": metrics_now.deaths,
                    "one_node_anchored": one_node_anchored,
                    "two_node_anchored": two_node_anchored,
                    "multi_node_anchored": multi_node_anchored,
                    "total_anchored": total_anchored,
                    "unanchored_modal_count": unanchored_modal_count,
                    "wet_adhesion_joint": pilot_aa_census["wet_adhesion_joint"],
                    "active_swimmers": active_swimmers,
                    "distinct_k14_inns": distinct_k14_inns.len(),
                    "k3_carriers": k3_carriers,
                    "k3_nodes3": k3_nodes3,
                    "k3_mus_ge008": k3_mus008,
                    "k3_mus_mid": k3_mus_mid,
                    "k3_mus_eq0": k3_mus0,
                    "k3_sessile_anchored": k3_anchored,
                    "k3_modal_sway": k3_modal,
                    "k3_neural_gt002": k3_neu002,
                    "k3_active_speed": k3_spd,
                    "k3_top_inns": k3_top,
                    "motile_and_neural_gt05": motile_and_neu05,
                    "motile_and_gut_ge_012": motile_and_gut012,
                    "pred_eligible_joint": pred_joint_ready,
                    "evolved_mod16_act": evolved_mod16_act,
                },
                "cues": taxis_suite.cues_json(),
                                        "pred_funnel": pred_funnel_json(&w.life),
                                        "holdfast_diag": w.life.holdfast_diag,
                                        "modal_conv_diag": w.life.modal_conv_diag,
                                        "top32": taxis_suite.top32,
                                        "raw_live_top32": { "v_ratio": taxis_suite.raw_live_top32.v_ratio, "taxis_gain": taxis_suite.raw_live_top32.taxis_gain, "dx_real": taxis_suite.raw_live_top32.dx_real, "dx_shuf": taxis_suite.raw_live_top32.dx_shuf },
                                        "b1_eta0_top32": { "v_ratio": taxis_suite.b1_eta0_top32.v_ratio, "taxis_gain": taxis_suite.b1_eta0_top32.taxis_gain, "dx_real": taxis_suite.b1_eta0_top32.dx_real, "dx_shuf": taxis_suite.b1_eta0_top32.dx_shuf },
                                        "b1_cadence4_top32": { "v_ratio": taxis_suite.cadence4.v_ratio, "taxis_gain": taxis_suite.cadence4.taxis_gain, "dx_real": taxis_suite.cadence4.dx_real, "dx_shuf": taxis_suite.cadence4.dx_shuf },
                                        "swap_wact1_eta0_top32": { "v_ratio": taxis_suite.swap_wact1_eta0_top32.v_ratio, "taxis_gain": taxis_suite.swap_wact1_eta0_top32.taxis_gain, "dx_real": taxis_suite.swap_wact1_eta0_top32.dx_real, "dx_shuf": taxis_suite.swap_wact1_eta0_top32.dx_shuf },
                                        "neural_gt05_sub": { "count": taxis_suite.neural_gt05_count, "v_ratio": taxis_suite.diag_neu.v_ratio, "taxis_gain": taxis_suite.diag_neu.taxis_gain, "dx_real": taxis_suite.diag_neu.dx_real, "dx_shuf": taxis_suite.diag_neu.dx_shuf },
                                        "reset_heritable_top32": { "v_ratio": taxis_suite.reset_heritable_top32.v_ratio, "taxis_gain": taxis_suite.reset_heritable_top32.taxis_gain, "dx_real": taxis_suite.reset_heritable_top32.dx_real, "dx_shuf": taxis_suite.reset_heritable_top32.dx_shuf },
                                        "reset_heritable_cad4_top32": { "v_ratio": taxis_suite.reset_heritable_cad4_top32.v_ratio, "taxis_gain": taxis_suite.reset_heritable_cad4_top32.taxis_gain, "dx_real": taxis_suite.reset_heritable_cad4_top32.dx_real, "dx_shuf": taxis_suite.reset_heritable_cad4_top32.dx_shuf },
                                        "sample_orgs": sample_orgs,
                                        "hetero": w.life.metrics().heterotroph_count,
                                        "auto": w.life.metrics().autotroph_count,
                                        "clades": w.life.metrics().isolated_clades,
                                        "cap_denied_births": w.life.cap_denied_births,
                                        "spore_cap_denied": w.life.spore_cap_denied,
                                        "buoyancy_census": buoyancy_census,
                                        "wet_h_above_bed": wet_h_json,
                                        "bed_detritus_ingested": w.life.bed_detritus_ingested,
                                        "pelagic_detritus_ingested": w.life.pelagic_detritus_ingested,
                                        "aggregates_count": w.life.aggregates.len(),
                                        "cell_pom_total": cell_pom_total,
                                        "bed_detritus_total": bed_det_total,
                                        "detritus_budget": detritus_budget,
                                    });
                                    if let Some(obj) = seed_json.as_object_mut() {
                                        obj.insert(
                                            "requested_profile".to_string(),
                                            json!(profile),
                                        );
                                        obj.insert("physics".to_string(), physics_json(&w));
                                        obj.insert(
                                            "conservation_audit".to_string(),
                                            json!({
                                                "elemental_deltas_umol": {
                                                    "C": elemental_deltas[0],
                                                    "H2": elemental_deltas[1],
                                                    "O": elemental_deltas[2],
                                                    "S": elemental_deltas[3],
                                                    "Fe": elemental_deltas[4],
                                                    "NP": elemental_deltas[5],
                                                    "Ca": elemental_deltas[6],
                                                    "Ir": elemental_deltas[7],
                                                },
                                                "elemental_zero_drift": elemental_zero_drift,
                                                "living_water_delta_umol": cons_audit.living_water_delta_umol,
                                                "living_organic_delta_umol": cons_audit.living_organic_delta_umol,
                                                "particle_partition_delta_umol": cons_audit.particle_partition_delta_umol,
                                                "orphan_infected_hosts": cons_audit.orphan_infected_hosts,
                                                "duplicate_host_owners": cons_audit.duplicate_host_owners,
                                                "world_audit_ok": cons_audit.world_audit_ok,
                                                "world_audit_err": cons_audit.world_audit_err,
                                            }),
                                        );
                                        obj.insert(
                                            "cell_labile_total".to_string(),
                                            json!(cell_labile_total),
                                        );
                                        obj.insert(
                                            "buried_detritus_total".to_string(),
                                            json!(buried_detritus_total),
                                        );
                                        obj.insert(
                                            "birth_placement_denied".to_string(),
                                            json!(w.life.birth_placement_denied),
                                        );
                                        obj.insert(
                                            "senescence_deaths".to_string(),
                                            json!(senescence_deaths),
                                        );
                                        obj.insert(
                                            "node_bucket_hazards".to_string(),
                                            hazards.to_json(),
                                        );
                                        obj.insert(
                                            "mutation_rate".to_string(),
                                            json!(w.life.mutation_rate),
                                        );
                                        obj.insert(
                                            "intralocus_recomb".to_string(),
                                            json!(w.life.enable_intralocus_recomb),
                                        );
                                        obj.insert(
                                            "p1_interface_mix".to_string(),
                                            json!(!w.life.disable_p1_interface_mix),
                                        );
                                        obj.insert(
                                            "p2_spatial_eps".to_string(),
                                            json!(w.life.effective_p2_spatial_eps()),
                                        );
                                        obj.insert(
                                            "p3_mass_action_bed".to_string(),
                                            json!(!w.life.disable_p3_mass_action_bed),
                                        );
                                        obj.insert(
                                            "disable_optical_relief".to_string(),
                                            json!(w.life.disable_optical_relief),
                                        );
                                        obj.insert(
                                            "use_projected_area_optical".to_string(),
                                            json!(w.life.use_projected_area_optical),
                                        );
                                        obj.insert(
                                            "enable_f2_same_layer_par".to_string(),
                                            json!(w.life.enable_f2_same_layer_par),
                                        );
                                        obj.insert(
                                            "use_swept_contact_predation".to_string(),
                                            json!(w.life.use_swept_contact_predation),
                                        );
                                        obj.insert(
                                            "use_non_interpenetrating_birth".to_string(),
                                            json!(w.life.use_non_interpenetrating_birth),
                                        );
                                        obj.insert(
                                            "use_age_expenditure_senescence".to_string(),
                                            json!(w.life.use_age_expenditure_senescence),
                                        );
                                        obj.insert(
                                            "use_stock_dependent_sediment".to_string(),
                                            json!(w.life.use_stock_dependent_sediment),
                                        );
                                        obj.insert(
                                            "use_unified_feeding_kernel".to_string(),
                                            json!(w.life.use_unified_feeding_kernel),
                                        );
                                        obj.insert(
                                            "use_energetic_germination".to_string(),
                                            json!(w.life.use_energetic_germination),
                                        );
                                        obj.insert(
                                            "use_prepaid_stroke_escrow".to_string(),
                                            json!(w.life.use_prepaid_stroke_escrow),
                                        );
                                        obj.insert(
                                            "use_settled_interoception".to_string(),
                                            json!(w.life.use_settled_interoception),
                                        );
                                        obj.insert(
                                            "disable_sh_linear_slip".to_string(),
                                            json!(w.life.disable_sh_linear_slip()),
                                        );
                                        if w.life.water_renewal_on() {
                                            obj.insert("use_water_renewal".to_string(), json!(true));
                                        }
                                        obj.insert(
                                            "use_physical_modal_admission".to_string(),
                                            json!(w.life.use_physical_modal_admission),
                                        );
                                        obj.insert(
                                            "disable_fixed_rollout_candidates".to_string(),
                                            json!(w.life.disable_fixed_rollout_candidates),
                                        );
                                        obj.insert(
                                            "use_funded_target_slew".to_string(),
                                            json!(w.life.use_funded_target_slew),
                                        );
                                        obj.insert(
                                            "r2_audit".to_string(),
                                            r2_world_audit_json(&w),
                                        );
                                        obj.insert(
                                            "mut_stats".to_string(),
                                            mut_stats_json(&w.life.mut_stats),
                                        );
                                        obj.insert("cap_telemetry".to_string(), cap_telemetry);
                                        obj.insert("checkpoints".to_string(), json!(checkpoints));
                                        obj.insert("d5b_funnel".to_string(), json!(d5b_funnel));
                                        obj.insert(
                                            "d5b_tissue_stratified".to_string(),
                                            d5b_tissue_stratified,
                                        );
                                        obj.insert(
                                            "arena_capacity_audit".to_string(),
                                            arena_capacity_audit(&w),
                                        );
                                    }
                                    if let Some(dir) = save_ckpt_ref {
                                        fs::write(
                                            dir.join(format!("pilot_{sd}_{ticks}.json")),
                                            serde_json::to_string_pretty(&seed_json)?,
                                        )?;
                                    }
                                    Ok(seed_json)
                                })
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap())
                        .collect::<Result<Vec<Value>>>()
                })?;
                seed_reports.extend(batch);
            }
            let d5b_aggregate = aggregate_d5b_across_seeds(&seed_reports);
            let reported_mut_rate = seed_reports
                .first()
                .and_then(|s| s["mutation_rate"].as_f64())
                .unwrap_or_else(|| mutation_rate.unwrap_or(0.05));
            let out = json!({
                "config": {
                    "ticks": ticks,
                    "seeds": seeds,
                    "start_seed": start_seed,
                    "requested_profile": profile,
                    "physics": seed_reports.first().map(|s| s["physics"].clone()),
                    "mutation_rate": reported_mut_rate,
                    "intralocus_recomb": seed_reports.first().and_then(|s| s["intralocus_recomb"].as_bool()).unwrap_or(enable_intralocus_recomb.unwrap_or(true)),
                    "p1_interface_mix": seed_reports.first().and_then(|s| s["p1_interface_mix"].as_bool()).unwrap_or(!disable_p1.unwrap_or(false)),
                    "p2_spatial_eps": p2_eps.unwrap_or(sim_life::DEFAULT_P2_SPATIAL_EPS).clamp(0.0, 1.0),
                    "p3_mass_action_bed": seed_reports.first().and_then(|s| s["p3_mass_action_bed"].as_bool()).unwrap_or(!disable_p3.unwrap_or(false)),
                    "disable_optical_relief": seed_reports.first().and_then(|s| s["disable_optical_relief"].as_bool()).unwrap_or(disable_optical_relief.unwrap_or(false)),
                    "use_projected_area_optical": seed_reports.first().and_then(|s| s["use_projected_area_optical"].as_bool()).unwrap_or(use_projected_area_optical.unwrap_or(false)),
                    "enable_f2_same_layer_par": seed_reports.first().and_then(|s| s["enable_f2_same_layer_par"].as_bool()).unwrap_or(enable_f2_same_layer_par.unwrap_or(false)),
                    "use_swept_contact_predation": seed_reports.first().and_then(|s| s["use_swept_contact_predation"].as_bool()).unwrap_or(use_swept_contact_predation.unwrap_or(true)),
                    "use_non_interpenetrating_birth": seed_reports.first().and_then(|s| s["use_non_interpenetrating_birth"].as_bool()).unwrap_or(use_non_interpenetrating_birth.unwrap_or(true)),
                    "use_age_expenditure_senescence": seed_reports.first().and_then(|s| s["use_age_expenditure_senescence"].as_bool()).unwrap_or(use_age_expenditure_senescence.unwrap_or(true)),
                    "use_stock_dependent_sediment": seed_reports.first().and_then(|s| s["use_stock_dependent_sediment"].as_bool()).unwrap_or(use_stock_dependent_sediment.unwrap_or(true)),
                    "use_unified_feeding_kernel": seed_reports.first().and_then(|s| s["use_unified_feeding_kernel"].as_bool()).unwrap_or(use_unified_feeding_kernel.unwrap_or(true)),
                    "use_energetic_germination": seed_reports.first().and_then(|s| s["use_energetic_germination"].as_bool()).unwrap_or(use_energetic_germination.unwrap_or(true)),
                    "use_prepaid_stroke_escrow": seed_reports.first().and_then(|s| s["use_prepaid_stroke_escrow"].as_bool()).unwrap_or(use_prepaid_stroke_escrow.unwrap_or(true)),
                    "use_settled_interoception": seed_reports.first().and_then(|s| s["use_settled_interoception"].as_bool()).unwrap_or(use_settled_interoception.unwrap_or(false)),
                    "disable_sh_linear_slip": seed_reports.first().and_then(|s| s["disable_sh_linear_slip"].as_bool()).unwrap_or(disable_sh_linear_slip.unwrap_or(false)),
                    "use_physical_modal_admission": seed_reports.first().and_then(|s| s["use_physical_modal_admission"].as_bool()).unwrap_or(use_physical_modal_admission.unwrap_or(false)),
                    "disable_fixed_rollout_candidates": seed_reports.first().and_then(|s| s["disable_fixed_rollout_candidates"].as_bool()).unwrap_or(disable_fixed_rollout_candidates.unwrap_or(false)),
                    "use_funded_target_slew": seed_reports.first().and_then(|s| s["use_funded_target_slew"].as_bool()).unwrap_or(use_funded_target_slew.unwrap_or(false)),
                },
                "symmetry_audit": {
                    "basal_all_zero": basal_all_zero,
                    "mirror_bias_max": mirror_bias_max,
                    "nonzero_mirror_equiv_max": nonzero_mirror_equiv_max,
                    "mirror_nonzero_tested": mirror_nonzero_tested,
                    "pos_drv": pos_drv,
                    "neg_drv": neg_drv,
                    "zero_drv": zero_drv,
                    "pos_trn": pos_trn,
                    "neg_trn": neg_trn,
                    "zero_trn": zero_trn,
                    "pos_chem_trn": pos_chem_trn,
                    "neg_chem_trn": neg_chem_trn,
                    "zero_chem_trn": zero_chem_trn,
                    "p_pos_drv": pos_drv as f64 / (pos_drv + neg_drv).max(1) as f64,
                    "p_pos_trn": pos_trn as f64 / (pos_trn + neg_trn).max(1) as f64,
                    "p_pos_chem_trn": pos_chem_trn as f64 / (pos_chem_trn + neg_chem_trn).max(1) as f64,
                    "quadrants_pp_pm_mp_mm": quad,
                    "chem_quadrants_pp_pm_mp_mm": chem_quad,
                    "mod16_total": mod16_total,
                    "mod16_act": mod16_act,
                    "multi_seed_100k": {
                        "seeds": [9001, 9002, 9003, 9004, 9005],
                        "genomes_total": 100_000,
                        "pos_drv": ms_pos_drv,
                        "neg_drv": ms_neg_drv,
                        "zero_drv": ms_zero_drv,
                        "p_pos_drv": ms_pos_drv as f64 / (ms_pos_drv + ms_neg_drv).max(1) as f64,
                        "pos_trn": ms_pos_trn,
                        "neg_trn": ms_neg_trn,
                        "zero_trn": ms_zero_trn,
                        "p_pos_trn": ms_pos_trn as f64 / (ms_pos_trn + ms_neg_trn).max(1) as f64,
                        "pos_chem_trn": ms_pos_chem_trn,
                        "neg_chem_trn": ms_neg_chem_trn,
                        "zero_chem_trn": ms_zero_chem_trn,
                        "p_pos_chem_trn": ms_pos_chem_trn as f64 / (ms_pos_chem_trn + ms_neg_chem_trn).max(1) as f64,
                        "per_seed": ms_per_seed,
                    },
                },
                "d5b_aggregate": d5b_aggregate,
                "seeds": seed_reports,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Mode::DissectStep1q {
            ckpt,
            exp4_only,
            include_vf,
        } => {
            let w = unpack(&fs::read(&ckpt)?)?;
            let out = if !exp4_only {
                dissect_step1q(&w)
            } else {
                dissect_step1q_opts(&w, true, include_vf)
            };
            println!("{}", serde_json::to_string_pretty(&out)?);
            let mut errs = if exp4_only {
                let mut e = Vec::new();
                let mut suites = vec!["exp4_within_body_crossover"];
                if include_vf {
                    suites.push("exp4_virus_free_crossover");
                }
                for kname in suites {
                    for arm in [
                        "motor_off_uniform",
                        "motor_on_uniform",
                        "motor_on_blind_uniform",
                        "motor_off_patchy",
                        "motor_on_intact_patchy",
                        "motor_on_blind_patchy",
                        "motor_on_reversed_patchy",
                    ] {
                        validate_dissect_arm("exp4", kname, arm, &out[kname][arm], false, &mut e);
                    }
                }
                e
            } else {
                validate_dissect_report(&out)
            };
            let _ = &mut errs;
            ensure!(errs.is_empty(), "dissect-step1q verification errors:\n{}", errs.join("\n"));
            Ok(())
        }
        Mode::ViralFork { ckpt } => {
            let raw_bytes = fs::read(&ckpt)?;
            let ckpt_blake3 = blake3::hash(&raw_bytes).to_hex().to_string();
            let unpacked = unpack_with_provenance(&raw_bytes)?;
            let w = unpacked.world;
            let engine = store::Engine::current()?;
            let init_prev = w.live_viral_prevalence();
            let base_snapshot = json!({
                "ckpt": ckpt.display().to_string(),
                "ckpt_blake3": ckpt_blake3,
                "format_version": unpacked.format_version,
                "tick": w.tick,
                "seed": w.seed,
                "live_population": init_prev.live_population,
                "live_infected_hosts": init_prev.live_infected,
                "dormant_infected_spores": init_prev.dormant_infected,
                "live_viral_prevalence": init_prev.live_prevalence,
                "total_excisions": w.patho.total_excisions,
                "total_bursts": w.patho.total_bursts,
                "total_clearances": w.patho.total_clearances,
                "total_transductions": w.patho.total_transductions,
                "omega_summary": w.patho.arena.omega_summary(),
                "arena_capacity_audit": arena_capacity_audit(&w),
            });
            let qa = args.out.join("qa_checkpoints");
            fs::create_dir_all(&qa)?;
            let (_, viral_2c, update_counts) = run_viral_2c_inner(&w, &qa, &args.out)?;
            let provenance = json!({
                "build_commit": engine.build_commit,
                "build_dirty": engine.build_dirty,
                "exe_blake3": engine.binary_blake3,
                "ckpt_blake3": ckpt_blake3,
                "host_cadence_ticks": sim_world::PATHO_HOST_CADENCE_TICKS,
                "field_cadence_ticks": sim_world::PATHO_FIELD_CADENCE_TICKS,
                "field_diffusivity": sim_world::PATHO_FIELD_DIFFUSIVITY,
                "field_rate_mode": sim_world::PATHO_FIELD_RATE_MODE,
                "hijack_floor_mode": sim_world::PATHO_HIJACK_FLOOR_MODE,
                "immune_on_host_updates_run": update_counts.0,
                "immune_on_field_updates_run": update_counts.1,
                "immune_off_host_updates_run": update_counts.2,
                "immune_off_field_updates_run": update_counts.3,
            });
            let summary = json!({
                "provenance": provenance,
                "base_snapshot": base_snapshot,
                "viral_2c": viral_2c,
            });
            save(&args.out, "viral_fork_summary.json", &summary)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        Mode::ReplayS27 { ckpt } => run_replay_s27(&ckpt, &args.out),
        Mode::Step1Probe { ckpt_dir } => run_step1_probe(&ckpt_dir, &args.out),
        Mode::PartBcProbe { ckpt_dir } => run_part_bc_probe(&ckpt_dir, &args.out),
        Mode::Step1P3Probe { ckpt_dir } => run_step1_p3_probe(&ckpt_dir, &args.out),
        Mode::Step1Prepilot {
            ckpt_dir,
            rehearsal_seed,
        } => run_step1_prepilot(&ckpt_dir, rehearsal_seed, &args.out),
        Mode::Step0Check { ckpt } => run_step0_check(&ckpt, &args.out),
        Mode::ContinuePilot {
            ckpt,
            extra_ticks,
            sample_every,
            mutation_rate,
            enable_intralocus_recomb,
            disable_p1,
            p2_eps,
            disable_p3,
            disable_optical_relief,
            use_projected_area_optical,
            enable_f2_same_layer_par,
            use_swept_contact_predation,
            use_non_interpenetrating_birth,
            use_age_expenditure_senescence,
            use_stock_dependent_sediment,
            use_unified_feeding_kernel,
            use_energetic_germination,
            use_prepaid_stroke_escrow,
            use_settled_interoception,
            disable_sh_linear_slip,
            use_physical_modal_admission,
            disable_fixed_rollout_candidates,
            use_funded_target_slew,
            disable_actuators,
            actuator_mode,
            focal_cohort,
            causal_fork,
            save_mid_ckpt,
            save_ckpt_at,
            observe_ids,
            save_ckpt,
        } => run_continue_pilot(
            &ckpt,
            extra_ticks,
            sample_every,
            mutation_rate,
            enable_intralocus_recomb,
            disable_p1,
            p2_eps,
            disable_p3,
            disable_optical_relief,
            use_projected_area_optical,
            enable_f2_same_layer_par,
            use_swept_contact_predation,
            use_non_interpenetrating_birth,
            use_age_expenditure_senescence,
            use_stock_dependent_sediment,
            use_unified_feeding_kernel,
            use_energetic_germination,
            use_prepaid_stroke_escrow,
            use_settled_interoception,
            disable_sh_linear_slip,
            use_physical_modal_admission,
            disable_fixed_rollout_candidates,
            use_funded_target_slew,
            disable_actuators,
            actuator_mode.as_deref(),
            focal_cohort.as_deref(),
            causal_fork,
            save_mid_ckpt.as_deref(),
            &save_ckpt_at,
            observe_ids.as_deref(),
            save_ckpt.as_deref(),
        ),
        Mode::Forensics64k {
            ckpt,
            save_64k_ckpt,
            mutation_rate,
            p2_eps,
            disable_p1,
            disable_p3,
            enable_intralocus_recomb,
        } => run_forensics_64k(
            &ckpt,
            &args.out,
            save_64k_ckpt.as_deref(),
            mutation_rate,
            p2_eps,
            disable_p1,
            disable_p3,
            enable_intralocus_recomb,
        ),
        Mode::Forensics2x2 { ckpt, shared40 } => run_forensics_2x2(&ckpt, &shared40, &args.out),
    }
}

fn run_replay_s27(ckpt: &Path, out_dir: &Path) -> Result<()> {
    use std::collections::BTreeSet;

    const DT_PHYS: f64 = 1.0 / 32.0;

    let raw_bytes = fs::read(ckpt)?;
    let ckpt_blake3 = blake3::hash(&raw_bytes).to_hex().to_string();
    let unpacked = unpack_with_provenance(&raw_bytes)?;
    let w0 = unpacked.world;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ForceCohort {
        Zero,
        Weak,
        Strong,
    }
    struct TrackInit {
        cohort: ForceCohort,
        in_canon_32: bool,
        cos_h0: f64,
        sin_h0: f64,
        init_fix: f64,
    }
    #[derive(Clone, Default)]
    struct ArmOrgAcc {
        survived: bool,
        cum_dx: f64,
        cum_dy: f64,
        motor_atp_uj: i64,
        fluid_slip_ms: f64,
        active_speed_ms: f64,
        force: f64,
        contact_force: f64,
        fix_delta: f64,
    }

    let (_, canon_idxs) = sim_life::select_taxis_cohort_indices(&w0.life.organisms);
    let canon_set: BTreeSet<u64> = canon_idxs
        .iter()
        .filter_map(|&idx| w0.life.organisms.get(idx).map(|o| o.id))
        .collect();

    let mut tracked: BTreeMap<u64, TrackInit> = BTreeMap::new();
    for o in &w0.life.organisms {
        if o.land.is_some() || o.biomass <= 0 {
            continue;
        }
        let cohort = if o.force() <= 1e-6 {
            ForceCohort::Zero
        } else if o.force() <= 0.01 {
            ForceCohort::Weak
        } else {
            ForceCohort::Strong
        };
        tracked.insert(
            o.id,
            TrackInit {
                cohort,
                in_canon_32: canon_set.contains(&o.id),
                cos_h0: o.heading_rad.cos(),
                sin_h0: o.heading_rad.sin(),
                init_fix: (o.fixed as f64) + o.fix_residue0(),
            },
        );
    }

    let zero_all_motors = |w: &mut World| {
        for o in &mut w.life.organisms {
            o.brain.w_reflex[0] = [0.0; sim_life::brain::N_AFF];
            o.brain.w_reflex[1] = [0.0; sim_life::brain::N_AFF];
            o.brain.w_act[0] = [0.0; sim_life::brain::N_LAT];
            o.brain.w_act[1] = [0.0; sim_life::brain::N_LAT];
            o.brain.elig_reflex[0] = [0.0; sim_life::brain::N_AFF];
            o.brain.elig_reflex[1] = [0.0; sim_life::brain::N_AFF];
            o.brain.elig_act[0] = [0.0; sim_life::brain::N_LAT];
            o.brain.elig_act[1] = [0.0; sim_life::brain::N_LAT];
            o.action_vec[0] = 0.0;
            o.action_vec[1] = 0.0;
            o.cpg.amplitude = 0.0;
            o.cpg.turn = 0.0;
        }
    };

    let summarize_cohort = |name: &str,
                            filter_fn: &dyn Fn(&TrackInit) -> bool,
                            nat_acc: &BTreeMap<u64, ArmOrgAcc>,
                            pas_acc: &BTreeMap<u64, ArmOrgAcc>|
     -> Value {
        let summarize_arm = |acc_map: &BTreeMap<u64, ArmOrgAcc>| -> (f64, Value) {
            let mut count = 0usize;
            let mut survived = 0usize;
            let mut contacts = 0usize;
            let mut slips = Vec::new();
            let mut act_spds = Vec::new();
            let mut disps = Vec::new();
            let mut atp_total = 0i64;
            let mut fix_total = 0.0f64;
            let mut max_force = 0.0f64;
            for (&oid, init) in &tracked {
                if !filter_fn(init) {
                    continue;
                }
                count += 1;
                if let Some(a) = acc_map.get(&oid) {
                    atp_total += a.motor_atp_uj;
                    if a.survived {
                        survived += 1;
                        if a.contact_force > 0.0 {
                            contacts += 1;
                        }
                        slips.push(a.fluid_slip_ms);
                        act_spds.push(a.active_speed_ms);
                        disps.push(a.cum_dx * init.cos_h0 + a.cum_dy * init.sin_h0);
                        fix_total += a.fix_delta;
                        if a.force > max_force {
                            max_force = a.force;
                        }
                    }
                }
            }
            slips.sort_by(|a, b| a.total_cmp(b));
            let mean = |v: &[f64]| -> f64 {
                if v.is_empty() {
                    0.0
                } else {
                    v.iter().sum::<f64>() / (v.len() as f64)
                }
            };
            let pct = |sorted: &[f64], q: f64| -> f64 {
                if sorted.is_empty() {
                    0.0
                } else {
                    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
                    sorted[idx]
                }
            };
            let slip_mean = mean(&slips);
            let denom = survived.max(1) as f64;
            (
                slip_mean,
                json!({
                    "count": count,
                    "survived": survived,
                    "contact_frac": (contacts as f64) / denom,
                    "fluid_slip_mean_ms": slip_mean,
                    "fluid_slip_p50_ms": pct(&slips, 0.50),
                    "fluid_slip_p90_ms": pct(&slips, 0.90),
                    "active_speed_mean_ms": mean(&act_spds),
                    "signed_disp_mean_m": mean(&disps),
                    "total_motor_atp_uj": atp_total,
                    "mean_motor_atp_uj": (atp_total as f64) / (count.max(1) as f64),
                    "total_fix_delta": fix_total,
                    "mean_fix_delta": fix_total / denom,
                    "max_force": max_force,
                }),
            )
        };
        let (nat_slip, nat_val) = summarize_arm(nat_acc);
        let (pas_slip, pas_val) = summarize_arm(pas_acc);
        let slip_ratio = if nat_slip > 0.0 {
            pas_slip / nat_slip
        } else if pas_slip == 0.0 {
            1.0
        } else {
            f64::INFINITY
        };
        json!({
            "cohort": name,
            "native": nat_val,
            "passive": pas_val,
            "passive_over_native_slip_ratio": slip_ratio,
        })
    };

    let run_horizon = |steps: u64| -> Result<(Value, bool, bool)> {
        let mut w_native = w0.clone();
        let mut w_passive = w0.clone();
        w_native.life.track_stroke_telemetry = true;
        w_passive.life.track_stroke_telemetry = true;
        let mut nat_acc: BTreeMap<u64, ArmOrgAcc> =
            tracked.keys().map(|&id| (id, ArmOrgAcc::default())).collect();
        let mut pas_acc: BTreeMap<u64, ArmOrgAcc> =
            tracked.keys().map(|&id| (id, ArmOrgAcc::default())).collect();

        for _ in 1..=steps {
            zero_all_motors(&mut w_passive);
            sim(w_native.step())?;
            sim(w_passive.step())?;

            for (w_arm, acc_map) in [(&w_native, &mut nat_acc), (&w_passive, &mut pas_acc)] {
                for ev in &w_arm.life.last_step_paid_strokes {
                    if let Some(a) = acc_map.get_mut(&ev.org_id) {
                        a.motor_atp_uj += ev.paid_uj;
                    }
                }
                for a in acc_map.values_mut() {
                    a.survived = false;
                }
                for o in &w_arm.life.organisms {
                    if let (Some(init), Some(a)) = (tracked.get(&o.id), acc_map.get_mut(&o.id)) {
                        a.survived = true;
                        a.cum_dx += o.step_vel_ms[0] * DT_PHYS;
                        a.cum_dy += o.step_vel_ms[1] * DT_PHYS;
                        a.fluid_slip_ms = o.fluid_slip_ms;
                        a.active_speed_ms = o.active_speed_ms;
                        a.force = o.force();
                        a.contact_force = o.contact_force;
                        a.fix_delta = ((o.fixed as f64) + o.fix_residue0()) - init.init_fix;
                    }
                }
            }
        }
        let nat_ok = w_native.audit().is_ok() && w_native.ledger.totals() == w_native.initial;
        let pas_ok = w_passive.audit().is_ok() && w_passive.ledger.totals() == w_passive.initial;
        let out = json!({
            "zero_force": summarize_cohort("zero_force", &|t| t.cohort == ForceCohort::Zero, &nat_acc, &pas_acc),
            "weak_force": summarize_cohort("weak_force", &|t| t.cohort == ForceCohort::Weak, &nat_acc, &pas_acc),
            "strong_force": summarize_cohort("strong_force", &|t| t.cohort == ForceCohort::Strong, &nat_acc, &pas_acc),
            "canon_32": summarize_cohort("canon_32", &|t| t.in_canon_32, &nat_acc, &pas_acc),
        });
        Ok((out, nat_ok, pas_ok))
    };

    let (snap_1t, nat_ok_1t, pas_ok_1t) = run_horizon(1)?;
    let (snap_8t, nat_ok_8t, pas_ok_8t) = run_horizon(8)?;
    let summary = json!({
        "ckpt": ckpt.display().to_string(),
        "ckpt_blake3": ckpt_blake3,
        "tick": w0.tick,
        "seed": w0.seed,
        "tracked_aquatic_live": tracked.len(),
        "canon_32_count": canon_set.len(),
        "audit_zero_drift": {
            "1t_native": nat_ok_1t,
            "1t_passive": pas_ok_1t,
            "8t_native": nat_ok_8t,
            "8t_passive": pas_ok_8t,
        },
        "1t": snap_1t,
        "8t": snap_8t,
    });
    save(out_dir, "s27_replay.json", &summary)?;
    println!("=== Seed Replay Summary (tick={}, tracked={}) ===", w0.tick, tracked.len());
    for (hz, snap) in [("1t", &summary["1t"]), ("8t", &summary["8t"])] {
        for cname in ["zero_force", "weak_force", "strong_force", "canon_32"] {
            let c = &snap[cname];
            let nat = &c["native"];
            let pas = &c["passive"];
            println!(
                "{} {:12} n={:4} | nat(slip={:.5} disp={:+.6} atp={:6} fix={:.2} maxf={:.4}) | pas(slip={:.5} disp={:+.6} atp={:2} fix={:.2} maxf={:.4}) | ratio={:.4}",
                hz,
                cname,
                nat["count"].as_u64().unwrap_or(0),
                nat["fluid_slip_mean_ms"].as_f64().unwrap_or(0.0),
                nat["signed_disp_mean_m"].as_f64().unwrap_or(0.0),
                nat["total_motor_atp_uj"].as_i64().unwrap_or(0),
                nat["total_fix_delta"].as_f64().unwrap_or(0.0),
                nat["max_force"].as_f64().unwrap_or(0.0),
                pas["fluid_slip_mean_ms"].as_f64().unwrap_or(0.0),
                pas["signed_disp_mean_m"].as_f64().unwrap_or(0.0),
                pas["total_motor_atp_uj"].as_i64().unwrap_or(0),
                pas["total_fix_delta"].as_f64().unwrap_or(0.0),
                pas["max_force"].as_f64().unwrap_or(0.0),
                c["passive_over_native_slip_ratio"].as_f64().unwrap_or(0.0),
            );
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackRetireKind {
    Died,
    SilentSporeExpiry,
    CensoredAlive40k,
    CensoredSpore40k,
}

#[derive(Clone, Debug)]
struct D5bLineageTrack {
    id: u64,
    parent_a: u64,
    parent_b: u64,
    birth_tick: u64,
    obs_ticks: u64,
    born_post_t0: bool,
    stage1_checked: bool,
    stage1_birth: bool,
    g_computed: bool,
    g_drive_now: bool,
    g_turn_now: bool,
    g_bite_now: bool,
    g_vocal_now: bool,
    s3_brain_recorded: bool,
    stage2_matured_tick: Option<u64>,
    stage3_neuro_tick: Option<u64>,
    stage4_stroke_tick: Option<u64>,
    first_any_stroke_tick: Option<u64>,
    paid_strokes_count: u64,
    total_paid_stroke_uj: i64,
    stage4_paid_strokes_count: u64,
    stage4_total_paid_stroke_uj: i64,
    stage4_eq_1uj_strokes: u64,
    stage4_eq_2uj_strokes: u64,
    stage4_3_to_5uj_strokes: u64,
    stage4_gt5uj_strokes: u64,
    g_drive_entry: bool,
    g_turn_entry: bool,
    g_bite_entry: bool,
    g_vocal_entry: bool,
    l_drive_entry: bool,
    l_turn_entry: bool,
    l_drive_ever: bool,
    l_turn_ever: bool,
    any_paid_l_drive_ever: bool,
    any_paid_l_turn_ever: bool,
    expressed_drive_ever_any: bool,
    expressed_turn_ever_any: bool,
    eq_1uj_strokes: u64,
    eq_2uj_strokes: u64,
    b3_to_5uj_strokes: u64,
    gt5uj_strokes: u64,
    ever_encysted: bool,
    in_spore_now: bool,
    reawakened: bool,
    offspring_total: u32,
    reproduced_after_stage2: bool,
    reproduced_after_stage3: bool,
    reproduced_after_stroke: bool,
    reproduced_after_any_stroke: bool,
    saw_cap_denied_stage3: bool,
    saw_cap_denied_stroke: bool,
    saw_cap_denied_any_stroke: bool,
    had_weight_driven_stroke: bool,
    had_drive_weight_stroke: bool,
    last_seen_tick: u64,
}

fn arena_capacity_audit(w: &World) -> Value {
    let arena = &w.patho.arena;
    let occ = arena.occupancy_breakdown();
    let carriers = w.viral_carrier_breakdown();
    let avail = arena.telemetry_available();
    if avail {
        json!({
            "telemetry_available": true,
            "window_start_tick": arena.window_start_tick,
            "active_strains": arena.active_count(),
            "extant_strains": arena.extant_count(),
            "strain_cap": arena.effective_cap(),
            "phase2_prune_threshold": arena.effective_phase2_threshold(),
            "peak_arena_occupancy": arena.peak_arena_occupancy,
            "excision_capacity_refusals": arena.excision_capacity_refusals,
            "mutation_capacity_refusals": arena.mutation_capacity_refusals,
            "total_capacity_refusals": arena.total_capacity_refusals(),
            "accepted_changed_daughters": arena.accepted_changed_daughters,
            "refused_changed_daughters": arena.refused_changed_daughters,
            "unchanged_mutation_draws": arena.unchanged_mutation_draws,
            "first_refusal_tick": arena.first_refusal_tick,
            "last_refusal_tick": arena.last_refusal_tick,
            "saturated_ticks": arena.saturated_ticks,
            "affected_mass_umol": arena.affected_mass_umol,
            "last_refusal_kind": arena.last_refusal_kind,
            "last_refusal_context": {
                "resident": arena.last_refusal_resident,
                "extant": arena.last_refusal_extant,
                "extant_host_only": arena.last_refusal_extant_host_only,
                "extant_field_only": arena.last_refusal_extant_field_only,
                "extant_both": arena.last_refusal_extant_both,
                "mrca_extinct": arena.last_refusal_mrca_extinct,
                "linear_extinct_retained": arena.last_refusal_linear_extinct_retained,
                "removable_extinct": arena.last_refusal_removable_extinct,
            },
            "occupancy_breakdown": occ,
            "carrier_breakdown": carriers,
        })
    } else {
        json!({
            "telemetry_available": false,
            "window_start_tick": Value::Null,
            "active_strains": arena.active_count(),
            "extant_strains": arena.extant_count(),
            "strain_cap": arena.effective_cap(),
            "phase2_prune_threshold": arena.effective_phase2_threshold(),
            "peak_arena_occupancy": Value::Null,
            "excision_capacity_refusals": Value::Null,
            "mutation_capacity_refusals": Value::Null,
            "total_capacity_refusals": Value::Null,
            "accepted_changed_daughters": Value::Null,
            "refused_changed_daughters": Value::Null,
            "unchanged_mutation_draws": Value::Null,
            "first_refusal_tick": Value::Null,
            "last_refusal_tick": Value::Null,
            "saturated_ticks": Value::Null,
            "affected_mass_umol": Value::Null,
            "last_refusal_kind": Value::Null,
            "last_refusal_context": Value::Null,
            "occupancy_breakdown": occ,
            "carrier_breakdown": carriers,
        })
    }
}

#[derive(Clone)]
struct WorldTaxisSuite {
    cohort_tier: usize,
    cohort_idx: Vec<usize>,
    cohort_ids: Vec<u64>,
    effective_flags: Value,
    top32: sim_life::TaxisDiagnostics,
    tel_b1: sim_life::TaxisCohortTelemetry,
    raw_live_top32: sim_life::TaxisDiagnostics,
    tel_raw: sim_life::TaxisCohortTelemetry,
    b1_eta0_top32: sim_life::TaxisDiagnostics,
    cadence4: sim_life::TaxisDiagnostics,
    swap_wact1_eta0_top32: sim_life::TaxisDiagnostics,
    reset_heritable_top32: sim_life::TaxisDiagnostics,
    reset_heritable_cad4_top32: sim_life::TaxisDiagnostics,
    diag_light: sim_life::TaxisDiagnostics,
    diag_chem: sim_life::TaxisDiagnostics,
    diag_full_light: sim_life::TaxisDiagnostics,
    diag_full_chem: sim_life::TaxisDiagnostics,
    diag_opp: sim_life::TaxisDiagnostics,
    flat_check: sim_life::TaxisDiagnostics,
    neural_gt05_count: usize,
    diag_neu: sim_life::TaxisDiagnostics,
    strict_tier1: Value,
    ablations: Value,
}

impl WorldTaxisSuite {
    fn cues_json(&self) -> Value {
        json!({
            "light_only": { "v_ratio": self.diag_light.v_ratio, "dx_real": self.diag_light.dx_real, "dx_shuf": self.diag_light.dx_shuf, "taxis_gain": self.diag_light.taxis_gain },
            "chem_only": { "v_ratio": self.diag_chem.v_ratio, "dx_real": self.diag_chem.dx_real, "dx_shuf": self.diag_chem.dx_shuf, "taxis_gain": self.diag_chem.taxis_gain },
            "dir_light_only": { "v_ratio": self.diag_light.v_ratio, "dx_real": self.diag_light.dx_real, "dx_shuf": self.diag_light.dx_shuf, "taxis_gain": self.diag_light.taxis_gain },
            "dir_chem_only": { "v_ratio": self.diag_chem.v_ratio, "dx_real": self.diag_chem.dx_real, "dx_shuf": self.diag_chem.dx_shuf, "taxis_gain": self.diag_chem.taxis_gain },
            "full_light_only": { "v_ratio": self.diag_full_light.v_ratio, "dx_real": self.diag_full_light.dx_real, "dx_shuf": self.diag_full_light.dx_shuf, "taxis_gain": self.diag_full_light.taxis_gain },
            "full_chem_only": { "v_ratio": self.diag_full_chem.v_ratio, "dx_real": self.diag_full_chem.dx_real, "dx_shuf": self.diag_full_chem.dx_shuf, "taxis_gain": self.diag_full_chem.taxis_gain },
            "opposed": { "v_ratio": self.diag_opp.v_ratio, "dx_real": self.diag_opp.dx_real, "dx_shuf": self.diag_opp.dx_shuf, "taxis_gain": self.diag_opp.taxis_gain },
        })
    }

    fn to_inspect_json(&self) -> Value {
        json!({
            "cohort_tier": self.cohort_tier,
            "cohort_ids": self.cohort_ids,
            "effective_flags": self.effective_flags,
            "top32": self.top32,
            "raw_live_top32": { "v_ratio": self.raw_live_top32.v_ratio, "taxis_gain": self.raw_live_top32.taxis_gain, "dx_real": self.raw_live_top32.dx_real, "dx_shuf": self.raw_live_top32.dx_shuf },
            "b1_eta0_top32": { "v_ratio": self.b1_eta0_top32.v_ratio, "taxis_gain": self.b1_eta0_top32.taxis_gain, "dx_real": self.b1_eta0_top32.dx_real, "dx_shuf": self.b1_eta0_top32.dx_shuf },
            "cadence4": { "v_ratio": self.cadence4.v_ratio, "taxis_gain": self.cadence4.taxis_gain, "dx_real": self.cadence4.dx_real, "dx_shuf": self.cadence4.dx_shuf },
            "swap_wact1_eta0_top32": { "v_ratio": self.swap_wact1_eta0_top32.v_ratio, "taxis_gain": self.swap_wact1_eta0_top32.taxis_gain, "dx_real": self.swap_wact1_eta0_top32.dx_real, "dx_shuf": self.swap_wact1_eta0_top32.dx_shuf },
            "reset_heritable_top32": { "v_ratio": self.reset_heritable_top32.v_ratio, "taxis_gain": self.reset_heritable_top32.taxis_gain, "dx_real": self.reset_heritable_top32.dx_real, "dx_shuf": self.reset_heritable_top32.dx_shuf },
            "reset_heritable_cad4_top32": { "v_ratio": self.reset_heritable_cad4_top32.v_ratio, "taxis_gain": self.reset_heritable_cad4_top32.taxis_gain, "dx_real": self.reset_heritable_cad4_top32.dx_real, "dx_shuf": self.reset_heritable_cad4_top32.dx_shuf },
            "strict_tier1": self.strict_tier1,
            "cues": self.cues_json(),
            "flat_field_gain": self.flat_check.taxis_gain,
            "neural_gt05_sub": { "count": self.neural_gt05_count, "v_ratio": self.diag_neu.v_ratio, "taxis_gain": self.diag_neu.taxis_gain, "dx_real": self.diag_neu.dx_real, "dx_shuf": self.diag_neu.dx_shuf },
            "ablations": self.ablations,
        })
    }
}

fn evaluate_strict_tier1_json(w: &World, strict_idx: &[usize]) -> Value {
    if strict_idx.is_empty() {
        json!({
            "available": false,
            "n_strict": 0usize,
            "v_ratio": Value::Null,
            "max_single_v_ratio": Value::Null,
            "taxis_gain": Value::Null,
            "dx_real": Value::Null,
            "dx_shuf": Value::Null,
            "n_tested": 0usize,
            "n_photo_dom": 0usize,
            "n_hetero_dom": 0usize,
            "telemetry": Value::Null,
        })
    } else {
        let (strict_diag, strict_tel) = sim_life::taxis_assay_cohort_opts_r2(
            &w.life.organisms,
            1,
            strict_idx,
            w.seed,
            1.0,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        json!({
            "available": true,
            "n_strict": strict_idx.len(),
            "v_ratio": strict_diag.v_ratio,
            "max_single_v_ratio": strict_diag.max_single_v_ratio,
            "taxis_gain": strict_diag.taxis_gain,
            "dx_real": strict_diag.dx_real,
            "dx_shuf": strict_diag.dx_shuf,
            "n_tested": strict_diag.n_tested,
            "n_photo_dom": strict_diag.n_photo_dom,
            "n_hetero_dom": strict_diag.n_hetero_dom,
            "telemetry": strict_tel,
        })
    }
}

fn evaluate_world_taxis_suite(w: &World) -> WorldTaxisSuite {
    let orgs = &w.life.organisms;
    let prepaid = w.life.use_prepaid_stroke_escrow;
    let disable_rollout = w.life.disable_fixed_rollout_candidates;
    let funded_slew = w.life.use_funded_target_slew;
    let settled_intero = w.life.use_settled_interoception;
    let mut effective_flags = json!({
        "mutation_rate": w.life.mutation_rate,
        "enable_intralocus_recomb": w.life.enable_intralocus_recomb,
        "p2_spatial_eps": w.life.effective_p2_spatial_eps(),
        "disable_optical_relief": w.life.disable_optical_relief,
        "use_projected_area_optical": w.life.use_projected_area_optical,
        "enable_f2_same_layer_par": w.life.enable_f2_same_layer_par,
        "use_swept_contact_predation": w.life.use_swept_contact_predation,
        "use_non_interpenetrating_birth": w.life.use_non_interpenetrating_birth,
        "use_age_expenditure_senescence": w.life.use_age_expenditure_senescence,
        "use_stock_dependent_sediment": w.life.use_stock_dependent_sediment,
        "use_unified_feeding_kernel": w.life.use_unified_feeding_kernel,
        "use_energetic_germination": w.life.use_energetic_germination,
        "use_prepaid_stroke_escrow": prepaid,
        "use_settled_interoception": settled_intero,
        "disable_sh_linear_slip": w.life.disable_sh_linear_slip(),
        "use_physical_modal_admission": w.life.use_physical_modal_admission,
        "disable_fixed_rollout_candidates": disable_rollout,
        "use_funded_target_slew": funded_slew,
    });
    if w.life.water_renewal_on() {
        effective_flags["use_water_renewal"] = json!(true);
    }
    let (cohort_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(orgs);
    let cohort_ids: Vec<u64> = cohort_idx
        .iter()
        .filter_map(|&i| orgs.get(i).map(|o| o.id))
        .collect();
    let (top32, tel_b1) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.05, 0.05, 1.0, 1.0,
        sim_life::TaxisTransferMode::CleanTransfer, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (raw_live_top32, tel_raw) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.05, 0.05, 1.0, 1.0,
        sim_life::TaxisTransferMode::RawLive, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (b1_eta0_top32, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 0.0, 1.0, 1.0,
        sim_life::TaxisTransferMode::CleanTransfer, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (cadence4, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 1.0, 1.0,
        sim_life::TaxisTransferMode::CleanCadence4, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (swap_wact1_eta0_top32, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 0.0, 1.0, 1.0,
        sim_life::TaxisTransferMode::CleanSwapWact1Genome, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (reset_heritable_top32, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 0.0, 1.0, 1.0,
        sim_life::TaxisTransferMode::GenomeReset, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (reset_heritable_cad4_top32, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 0.0, 1.0, 1.0,
        sim_life::TaxisTransferMode::GenomeResetCadence4, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (diag_light, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 1.0, 0.0,
        sim_life::TaxisTransferMode::CleanCadence4, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (diag_chem, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 0.0, 1.0,
        sim_life::TaxisTransferMode::CleanCadence4, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (diag_full_light, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 1.0, 0.0,
        sim_life::TaxisTransferMode::CleanCadence4, true, false, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (diag_full_chem, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 0.0, 1.0,
        sim_life::TaxisTransferMode::CleanCadence4, false, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (diag_opp, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 1.0, -1.0,
        sim_life::TaxisTransferMode::CleanCadence4, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let (flat_check, _) = sim_life::taxis_assay_cohort_full_r2(
        orgs, cohort_tier, &cohort_idx, w.seed, 0.0, 0.04, 0.04, 1.0, 1.0,
        sim_life::TaxisTransferMode::CleanCadence4, true, true, 0.0,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let neu_sub: Vec<_> = orgs.iter().filter(|o| o.expr.neural > 0.05).cloned().collect();
    let (neu_tier, neu_idx) = sim_life::select_taxis_cohort_indices(&neu_sub);
    let (diag_neu, _) = sim_life::taxis_assay_cohort_opts_r2(
        &neu_sub, neu_tier, &neu_idx, w.seed, 1.0, 0.04, 1.0, 1.0,
        sim_life::TaxisTransferMode::CleanCadence4,
        prepaid, disable_rollout, funded_slew, settled_intero,
    );
    let strict_idx = sim_life::select_taxis_cohort_strict(orgs);
    let strict_tier1 = evaluate_strict_tier1_json(w, &strict_idx);
    let ablations = cohort_ablation_audit(
        orgs, w.seed, prepaid, disable_rollout, funded_slew, settled_intero,
    );
    WorldTaxisSuite {
        cohort_tier,
        cohort_idx,
        cohort_ids,
        effective_flags,
        top32,
        tel_b1,
        raw_live_top32,
        tel_raw,
        b1_eta0_top32,
        cadence4,
        swap_wact1_eta0_top32,
        reset_heritable_top32,
        reset_heritable_cad4_top32,
        diag_light,
        diag_chem,
        diag_full_light,
        diag_full_chem,
        diag_opp,
        flat_check,
        neural_gt05_count: neu_sub.len(),
        diag_neu,
        strict_tier1,
        ablations,
    }
}

fn r2_world_audit_json(w: &World) -> Value {
    let orgs = &w.life.organisms;
    let strict_idx = sim_life::select_taxis_cohort_strict(orgs);
    let (_fallback_tier, fallback_idx) = sim_life::select_taxis_cohort_indices(orgs);
    let strict_json = evaluate_strict_tier1_json(w, &strict_idx);
    let used_fallback = strict_idx.is_empty();
    let causal_idx: &[usize] = if used_fallback { &fallback_idx } else { &strict_idx };
    let cohort_weights: Vec<Value> = causal_idx
        .iter()
        .take(8)
        .filter_map(|&idx| orgs.get(idx))
        .map(|o| {
            let mut w_act_l2 = [0.0f64; sim_life::brain::N_ACT];
            let mut w_act_l1 = [0.0f64; sim_life::brain::N_ACT];
            for r in 0..sim_life::brain::N_ACT {
                w_act_l2[r] = o.brain.w_act[r]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt();
                w_act_l1[r] = o.brain.w_act[r]
                    .iter()
                    .map(|&v| f64::from(v).abs())
                    .sum::<f64>();
            }
            json!({
                "id": o.id,
                "nodes": o.nodes,
                "expr": {
                    "photo": o.expr.photo,
                    "chemo": o.expr.chemo,
                    "gut": o.expr.gut,
                    "muscle": o.expr.muscle,
                    "neural": o.expr.neural,
                    "lipid": o.expr.lipid,
                    "mineral": o.expr.mineral,
                    "vasc": o.expr.vasc,
                },
                "w_reflex": o.brain.w_reflex,
                "w_act_row_l2": w_act_l2,
                "w_act_row_l1": w_act_l1,
            })
        })
        .collect();
    let (causal_report, causal_flat, causal_preloaded_32) = if causal_idx.is_empty() {
        (Value::Null, Value::Null, Value::Null)
    } else {
        (
            json!(sim_life::physical_causal_propulsion_assay(
                orgs,
                causal_idx,
                w.seed,
                1.0,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_settled_interoception,
                w.life.use_funded_target_slew,
            )),
            json!(sim_life::physical_causal_propulsion_assay(
                orgs,
                causal_idx,
                w.seed,
                0.0,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_settled_interoception,
                w.life.use_funded_target_slew,
            )),
            json!(sim_life::physical_causal_propulsion_assay_preloaded(
                orgs,
                causal_idx,
                w.seed,
                1.0,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_settled_interoception,
                w.life.use_funded_target_slew,
                32,
            )),
        )
    };
    let mut active_sway_count = 0usize;
    let mut built_node_mismatch_count = 0usize;
    let mut built_nodes_lt_count = 0usize;
    let mut built_nodes_eq_count = 0usize;
    let mut built_nodes_gt_count = 0usize;
    let mut geom_sig_mismatch_count = 0usize;
    let mut disp_gt_1e4_count = 0usize;
    let mut disp_gt_1e3_count = 0usize;
    let mut disp_le_1e6_count = 0usize;
    let mut live_disps: Vec<f64> = Vec::new();
    let mut live_disp_sum = 0.0f64;
    for o in orgs {
        if let Some(flora) = o.modal_sway.as_deref() {
            active_sway_count += 1;
            let bn = flora.built_node_count();
            if bn < o.nodes {
                built_nodes_lt_count += 1;
                built_node_mismatch_count += 1;
            } else if bn == o.nodes {
                built_nodes_eq_count += 1;
            } else {
                built_nodes_gt_count += 1;
                built_node_mismatch_count += 1;
            }
            if flora.geom_sig()
                != sim_life::modal::modal_geom_sig(&o.graph, o.nodes, o.live_density_kg_m3())
            {
                geom_sig_mismatch_count += 1;
            }
            let d = flora.max_tip_displacement_m();
            if d.is_finite() {
                live_disps.push(d);
                live_disp_sum += d;
                if d > 1e-4 {
                    disp_gt_1e4_count += 1;
                }
                if d > 1e-3 {
                    disp_gt_1e3_count += 1;
                }
                if d <= 1e-6 {
                    disp_le_1e6_count += 1;
                }
            }
        }
    }
    live_disps.sort_by(|a, b| a.total_cmp(b));
    let modal_probe = orgs
        .iter()
        .find(|o| o.modal_sway.is_some())
        .map(|so| {
            let flora = so.modal_sway.as_deref().unwrap();
            let mut calm = flora.clone();
            calm.q = [0.0; 4];
            calm.q_dot = [0.0; 4];
            let mut driven = flora.clone();
            driven.q = [0.0; 4];
            driven.q_dot = [0.0; 4];
            for _ in 0..256 {
                calm.step([0.0; 3], sim_life::mechanics::DT);
                driven.step([0.15, 0.0, 0.0], sim_life::mechanics::DT);
            }
            json!({
                "sample_org_id": so.id,
                "sample_org_nodes": so.nodes,
                "sample_flora_built_nodes": flora.built_node_count(),
                "calm_max_tip_disp_m": calm.max_tip_displacement_m(),
                "calm_total_energy_j": calm.total_modal_energy_j(),
                "driven_max_tip_disp_m": driven.max_tip_displacement_m(),
                "driven_total_energy_j": driven.total_modal_energy_j(),
            })
        });
    let stroke_counters = if w.life.stroke_work_audit_active {
        json!({
            "work_audit_available": true,
            "cmd_ticks": w.life.stroke_cmd_ticks,
            "funded_ticks": w.life.stroke_funded_ticks,
            "fresh_paid_ticks": w.life.stroke_fresh_paid_ticks,
            "fresh_paid_uj": w.life.stroke_fresh_paid_uj,
            "escrow_only_ticks": w.life.stroke_escrow_only_ticks,
            "work_audited_ticks": w.life.stroke_work_audited_ticks,
            "work_funded_audited_ticks": w.life.stroke_work_funded_audited_ticks,
            "work_peel_only_ticks": w.life.stroke_work_peel_only_ticks,
            "work_unaudited_ticks": w.life.stroke_work_unaudited_ticks,
            "work_nonfinite_ticks": w.life.stroke_work_nonfinite_ticks,
            "work_zero_budget_ticks": w.life.stroke_work_zero_budget_ticks,
            "work_debited_j_sum": w.life.stroke_work_debited_j_sum,
            "work_pos_j_sum": w.life.stroke_work_pos_j_sum,
            "work_max_excess_j": w.life.stroke_work_max_excess_j,
            "work_closure_violations": w.life.stroke_work_closure_violations,
            "audited_quad_hits": w.life.stroke_audited_quad_hits,
            "audited_quad_budget_fallbacks": w.life.stroke_audited_quad_budget_fallbacks,
            "audited_quad_other_fallbacks": w.life.stroke_audited_quad_other_fallbacks,
        })
    } else {
        json!({
            "work_audit_available": false,
            "cmd_ticks": w.life.stroke_cmd_ticks,
            "funded_ticks": w.life.stroke_funded_ticks,
            "fresh_paid_ticks": w.life.stroke_fresh_paid_ticks,
            "fresh_paid_uj": w.life.stroke_fresh_paid_uj,
            "escrow_only_ticks": w.life.stroke_escrow_only_ticks,
            "work_audited_ticks": Value::Null,
            "work_funded_audited_ticks": Value::Null,
            "work_peel_only_ticks": Value::Null,
            "work_unaudited_ticks": Value::Null,
            "work_nonfinite_ticks": Value::Null,
            "work_zero_budget_ticks": Value::Null,
            "work_debited_j_sum": Value::Null,
            "work_pos_j_sum": Value::Null,
            "work_max_excess_j": Value::Null,
            "work_closure_violations": Value::Null,
            "audited_quad_hits": Value::Null,
            "audited_quad_budget_fallbacks": Value::Null,
            "audited_quad_other_fallbacks": Value::Null,
        })
    };
    let disp_pct = |p: f64| -> Value {
        if live_disps.is_empty() {
            Value::Null
        } else {
            let idx = ((live_disps.len() - 1) as f64 * p).round() as usize;
            json!(live_disps[idx.min(live_disps.len() - 1)])
        }
    };
    let live_hosts_infected = orgs
        .iter()
        .filter(|o| w.patho.hosts.get(&o.id).is_some_and(|h| h.is_infected()))
        .count();
    let mut arena_json = arena_capacity_audit(w);
    if let Some(obj) = arena_json.as_object_mut() {
        obj.insert(
            "endpoint_world_counts".to_string(),
            json!({
                "live_hosts_infected": live_hosts_infected,
                "dormant_spores_total": w.life.spores.len(),
            }),
        );
    }
    json!({
        "r2_flags": {
            "use_prepaid_stroke_escrow": w.life.use_prepaid_stroke_escrow,
            "use_settled_interoception": w.life.use_settled_interoception,
            "disable_sh_linear_slip": w.life.disable_sh_linear_slip(),
            "use_physical_modal_admission": w.life.use_physical_modal_admission,
            "disable_fixed_rollout_candidates": w.life.disable_fixed_rollout_candidates,
            "use_funded_target_slew": w.life.use_funded_target_slew,
        },
        "strict_tier1_cohort": strict_json,
        "cohort_weights": {
            "used_fallback": used_fallback,
            "organisms": cohort_weights,
        },
        "physical_causal_assay": {
            "available": !causal_idx.is_empty(),
            "strict_n": strict_idx.len(),
            "assay_n": causal_idx.len(),
            "used_fallback": used_fallback,
            "report": causal_report,
        },
        "physical_causal_flat_null": {
            "available": !causal_idx.is_empty(),
            "strict_n": strict_idx.len(),
            "assay_n": causal_idx.len(),
            "used_fallback": used_fallback,
            "report": causal_flat,
        },
        "causal_preloaded_32": causal_preloaded_32,
        "stroke_counters": stroke_counters,
        "modal_sway_audit": {
            "active_count": active_sway_count,
            "rej_active_cap": w.life.modal_conv_diag.rej_active_cap,
            "rej_active_cap_eligible": w.life.modal_conv_diag.rej_active_cap_eligible,
            "rej_active_cap_unique_orgs": w.life.modal_conv_diag.rej_active_cap_unique_orgs,
            "built_node_mismatch_count": built_node_mismatch_count,
            "built_nodes_lt_count": built_nodes_lt_count,
            "built_nodes_eq_count": built_nodes_eq_count,
            "built_nodes_gt_count": built_nodes_gt_count,
            "geom_sig_mismatch_count": geom_sig_mismatch_count,
            "disp_gt_1e4_count": disp_gt_1e4_count,
            "disp_gt_1e3_count": disp_gt_1e3_count,
            "disp_le_1e6_count": disp_le_1e6_count,
            "live_disp_min_m": disp_pct(0.0),
            "live_disp_p50_m": disp_pct(0.50),
            "live_disp_p90_m": disp_pct(0.90),
            "live_disp_max_m": disp_pct(1.0),
            "live_disp_mean_m": if live_disps.is_empty() {
                Value::Null
            } else {
                json!(live_disp_sum / (live_disps.len() as f64))
            },
            "sample_256t_probe": modal_probe,
        },
        "arena_capacity_audit": arena_json,
    })
}

#[inline]
fn is_stage3_state(nodes: usize, anchored: bool, muscle: f64, neural: f64) -> bool {
    nodes >= 3 && !anchored && muscle >= 0.08 && neural > 0.02
}

fn brain_row_nonzero(
    w_reflex: &[[f32; sim_life::brain::N_AFF]; sim_life::brain::N_ACT],
    w_act: &[[f32; sim_life::brain::N_LAT]; sim_life::brain::N_ACT],
    row: usize,
) -> bool {
    w_reflex[row].iter().any(|&v| v.abs() > 1e-6) || w_act[row].iter().any(|&v| v.abs() > 1e-6)
}

#[derive(Default)]
struct SplitMatrixCounts {
    drive_only: usize,
    turn_only: usize,
    both: usize,
    neither: usize,
    any_drive: usize,
    any_turn: usize,
}

impl SplitMatrixCounts {
    fn add(&mut self, drv: bool, trn: bool) {
        if drv {
            self.any_drive += 1;
        }
        if trn {
            self.any_turn += 1;
        }
        match (drv, trn) {
            (true, true) => self.both += 1,
            (true, false) => self.drive_only += 1,
            (false, true) => self.turn_only += 1,
            (false, false) => self.neither += 1,
        }
    }

    fn total(&self) -> usize {
        self.drive_only + self.turn_only + self.both + self.neither
    }

    fn to_json(&self) -> Value {
        json!({
            "drive_only": self.drive_only,
            "turn_only": self.turn_only,
            "both": self.both,
            "neither": self.neither,
            "any_drive": self.any_drive,
            "any_turn": self.any_turn,
        })
    }
}

#[derive(Default)]
struct CohortOutcomeAgg {
    count: usize,
    censored_40k: usize,
    alive_40k: usize,
    spore_40k: usize,
    silent_spore_expiries: usize,
    reproduced_count: usize,
    reproduced_after_stage2_count: usize,
    reproduced_after_stage3_count: usize,
    reproduced_after_stroke_count: usize,
    offspring_total: u64,
    saw_cap_denied_stage3_count: usize,
    saw_cap_denied_stroke_count: usize,
    ever_encysted_count: usize,
    reawakened_count: usize,
    death_causes: BTreeMap<String, usize>,
    paid_strokes_sum: u64,
    paid_stroke_uj_sum: i64,
    paid_strokes_per_org: Vec<u64>,
    ever_virally_involved_count: usize,
    viral_lysis_deaths: usize,
    nonzero_hijack_deaths: usize,
    nonzero_dmg_deaths: usize,
    hijacked_umol: i64,
    cleared_umol: i64,
    salvaged_umol: i64,
    rupture_loss_umol: i64,
    autoimmune_loss_umol: i64,
    replication_atp_uj: i64,
    immune_atp_uj: i64,
    total_patho_atp_uj: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutcomeStrokeScope {
    AllPaidStage4Repro,
    StrictStage4Only,
    AnyPaidIncludingRepro,
}

impl CohortOutcomeAgg {
    fn record(
        &mut self,
        tr: &D5bLineageTrack,
        kind: TrackRetireKind,
        death_cause: Option<protocol::DeathCause>,
        st: Option<&sim_world::HostPathoCladeStats>,
        actively_infected_40k: bool,
        scope: OutcomeStrokeScope,
    ) {
        self.count += 1;
        match kind {
            TrackRetireKind::CensoredAlive40k => {
                self.censored_40k += 1;
                self.alive_40k += 1;
            }
            TrackRetireKind::CensoredSpore40k => {
                self.censored_40k += 1;
                self.spore_40k += 1;
            }
            TrackRetireKind::SilentSporeExpiry => {
                self.silent_spore_expiries += 1;
            }
            TrackRetireKind::Died => {
                let label = death_cause
                    .map(|c| format!("{c:?}"))
                    .unwrap_or_else(|| "Unknown".to_string());
                *self.death_causes.entry(label).or_insert(0) += 1;
            }
        }
        if tr.offspring_total > 0 {
            self.reproduced_count += 1;
        }
        if tr.reproduced_after_stage2 {
            self.reproduced_after_stage2_count += 1;
        }
        if tr.reproduced_after_stage3 {
            self.reproduced_after_stage3_count += 1;
        }
        let repro_stroke = match scope {
            OutcomeStrokeScope::AnyPaidIncludingRepro => tr.reproduced_after_any_stroke,
            OutcomeStrokeScope::AllPaidStage4Repro | OutcomeStrokeScope::StrictStage4Only => {
                tr.reproduced_after_stroke
            }
        };
        if repro_stroke {
            self.reproduced_after_stroke_count += 1;
        }
        self.offspring_total += u64::from(tr.offspring_total);
        if tr.saw_cap_denied_stage3 {
            self.saw_cap_denied_stage3_count += 1;
        }
        let saw_cap_stroke = match scope {
            OutcomeStrokeScope::AnyPaidIncludingRepro => tr.saw_cap_denied_any_stroke,
            OutcomeStrokeScope::AllPaidStage4Repro | OutcomeStrokeScope::StrictStage4Only => {
                tr.saw_cap_denied_stroke
            }
        };
        if saw_cap_stroke {
            self.saw_cap_denied_stroke_count += 1;
        }
        if tr.ever_encysted {
            self.ever_encysted_count += 1;
        }
        if tr.reawakened {
            self.reawakened_count += 1;
        }
        let (strokes, uj) = match scope {
            OutcomeStrokeScope::StrictStage4Only => {
                (tr.stage4_paid_strokes_count, tr.stage4_total_paid_stroke_uj)
            }
            OutcomeStrokeScope::AllPaidStage4Repro | OutcomeStrokeScope::AnyPaidIncludingRepro => {
                (tr.paid_strokes_count, tr.total_paid_stroke_uj)
            }
        };
        self.paid_strokes_sum += strokes;
        self.paid_stroke_uj_sum += uj;
        if strokes > 0 {
            self.paid_strokes_per_org.push(strokes);
        }

        let (hij, clr, sal, rup, aut, rep_atp, imm_atp, tot_atp, lys_dmg, aut_dmg) = st
            .map(|s| {
                (
                    s.hijacked_umol,
                    s.cleared_umol,
                    s.salvaged_umol,
                    s.rupture_loss_umol,
                    s.autoimmune_loss_umol,
                    s.replication_atp_uj,
                    s.immune_atp_uj,
                    s.atp_uj,
                    s.lysis_damage,
                    s.autoimmune_damage,
                )
            })
            .unwrap_or((0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0));
        self.hijacked_umol += hij;
        self.cleared_umol += clr;
        self.salvaged_umol += sal;
        self.rupture_loss_umol += rup;
        self.autoimmune_loss_umol += aut;
        self.replication_atp_uj += rep_atp;
        self.immune_atp_uj += imm_atp;
        self.total_patho_atp_uj += tot_atp;

        let is_lysis_death = death_cause == Some(protocol::DeathCause::ViralLysis);
        if is_lysis_death {
            self.viral_lysis_deaths += 1;
        }
        let virally_involved =
            actively_infected_40k || is_lysis_death || hij > 0 || clr > 0 || rup > 0 || rep_atp > 0;
        if virally_involved {
            self.ever_virally_involved_count += 1;
        }
        if kind == TrackRetireKind::Died {
            if hij > 0 {
                self.nonzero_hijack_deaths += 1;
            }
            if lys_dmg > 0.0 || aut_dmg > 0.0 {
                self.nonzero_dmg_deaths += 1;
            }
        }
    }

    fn to_json(&self) -> Value {
        let mut strokes_sorted = self.paid_strokes_per_org.clone();
        strokes_sorted.sort_unstable();
        let median_strokes = if strokes_sorted.is_empty() {
            0.0
        } else {
            strokes_sorted[(strokes_sorted.len() - 1) / 2] as f64
        };
        let p90_strokes = if strokes_sorted.is_empty() {
            0.0
        } else {
            let idx = ((strokes_sorted.len() - 1) as f64 * 0.90).round() as usize;
            strokes_sorted[idx] as f64
        };
        json!({
            "count": self.count,
            "censored_40k": self.censored_40k,
            "alive_40k": self.alive_40k,
            "spore_40k": self.spore_40k,
            "silent_spore_expiries": self.silent_spore_expiries,
            "reproduced_count": self.reproduced_count,
            "reproduced_after_stage2_count": self.reproduced_after_stage2_count,
            "reproduced_after_stage3_count": self.reproduced_after_stage3_count,
            "reproduced_after_stroke_count": self.reproduced_after_stroke_count,
            "offspring_total": self.offspring_total,
            "saw_cap_denied_stage3_count": self.saw_cap_denied_stage3_count,
            "saw_cap_denied_stroke_count": self.saw_cap_denied_stroke_count,
            "ever_encysted_count": self.ever_encysted_count,
            "reawakened_count": self.reawakened_count,
            "death_causes": self.death_causes,
            "paid_strokes_sum": self.paid_strokes_sum,
            "paid_stroke_uj_sum": self.paid_stroke_uj_sum,
            "mean_paid_strokes": if self.count > 0 { self.paid_strokes_sum as f64 / self.count as f64 } else { 0.0 },
            "median_paid_strokes_among_movers": median_strokes,
            "p90_paid_strokes_among_movers": p90_strokes,
            "viral_burden": {
                "ever_virally_involved_count": self.ever_virally_involved_count,
                "viral_lysis_deaths": self.viral_lysis_deaths,
                "nonzero_hijack_deaths": self.nonzero_hijack_deaths,
                "nonzero_lysis_or_autoimmune_dmg_deaths": self.nonzero_dmg_deaths,
                "hijacked_umol": self.hijacked_umol,
                "cleared_umol": self.cleared_umol,
                "salvaged_umol": self.salvaged_umol,
                "rupture_loss_umol": self.rupture_loss_umol,
                "autoimmune_loss_umol": self.autoimmune_loss_umol,
                "replication_atp_uj": self.replication_atp_uj,
                "immune_atp_uj": self.immune_atp_uj,
                "total_patho_atp_uj": self.total_patho_atp_uj,
            }
        })
    }
}

struct D5bFunnelTracker {
    seed: u64,
    active: BTreeMap<u64, D5bLineageTrack>,
    births_post_t0: u64,
    sexual_births_post_t0: u64,
    clonal_births_post_t0: u64,
    mutated_births_post_t0: u64,
    complementary_recomb_opps: u64,
    same_tick_newborn_deaths: u64,
    unmatched_deaths: u64,
    silent_spore_expiries: u64,
    stage1_count: usize,
    stage2_count: usize,
    stage3_count: usize,
    stage4_count: usize,
    any_paid_stroke_count: usize,
    any_paid_stroke_non_stage4_count: usize,
    any_paid_stroke_never_stage3_count: usize,
    rollout_only_paid_stroke_orgs: usize,
    paid_without_drive_weight_orgs: usize,
    missing_s3_brain_obs: usize,
    paid_stroke_events_total: u64,
    nonpositive_fresh_payment_rejected: u64,
    paid_stroke_uj_total: i64,
    post_t0_paid_stroke_events: u64,
    post_t0_paid_stroke_uj: i64,
    stage4_paid_stroke_events: u64,
    stage4_paid_stroke_uj: i64,
    eq_1uj_stroke_events: u64,
    eq_2uj_stroke_events: u64,
    b3_to_5uj_stroke_events: u64,
    gt5uj_stroke_events: u64,
    genome_split: SplitMatrixCounts,
    live_entry_split: SplitMatrixCounts,
    live_ever_split: SplitMatrixCounts,
    inherited_bite_s3: usize,
    inherited_vocal_s3: usize,
    stage3_only_records: Vec<Value>,
    strict_stage4_records: Vec<Value>,
    any_paid_records: Vec<Value>,
    stage1_outcomes: CohortOutcomeAgg,
    stage2_outcomes: CohortOutcomeAgg,
    stage3_outcomes: CohortOutcomeAgg,
    stage4_outcomes: CohortOutcomeAgg,
    any_paid_outcomes: CohortOutcomeAgg,
    stage2_org_ticks: u64,
    distinct_stage2_parents: std::collections::BTreeSet<u64>,
    distinct_multi_unanchored_parents: std::collections::BTreeSet<u64>,
    org_loci_len: BTreeMap<u64, usize>,
    snapshotted_s3_ids: std::collections::BTreeSet<u64>,
    duplications_observed_s2: u64,
    true_duplications_s2: u64,
    duplications_observed_s3: u64,
    stage3_entry_snapshots: Vec<Value>,
    pred_gate_total_samples: u64,
    pred_gate_nodes_ge_2: u64,
    pred_gate_neural_gt_0: u64,
    pred_gate_neural_gt_002: u64,
    pred_gate_neural_gt_1e4: u64,
    pred_gate_muscle_ge_004: u64,
    pred_gate_muscle_ge_008: u64,
    pred_gate_gut_ge_005: u64,
    pred_gate_gut_ge_006: u64,
    pred_gate_action2_gt_0: u64,
    pred_gate_action2_gt_002: u64,
    pred_gate_atp_ge_8000: u64,
    pred_gate_bite_eligible: u64,
}

impl D5bFunnelTracker {
    fn blank_track(
        id: u64,
        parent_a: u64,
        parent_b: u64,
        born_post_t0: bool,
        tick: u64,
    ) -> D5bLineageTrack {
        D5bLineageTrack {
            id,
            parent_a,
            parent_b,
            birth_tick: tick,
            obs_ticks: 0,
            born_post_t0,
            stage1_checked: !born_post_t0,
            stage1_birth: false,
            g_computed: false,
            g_drive_now: false,
            g_turn_now: false,
            g_bite_now: false,
            g_vocal_now: false,
            s3_brain_recorded: false,
            stage2_matured_tick: None,
            stage3_neuro_tick: None,
            stage4_stroke_tick: None,
            first_any_stroke_tick: None,
            paid_strokes_count: 0,
            total_paid_stroke_uj: 0,
            stage4_paid_strokes_count: 0,
            stage4_total_paid_stroke_uj: 0,
            stage4_eq_1uj_strokes: 0,
            stage4_eq_2uj_strokes: 0,
            stage4_3_to_5uj_strokes: 0,
            stage4_gt5uj_strokes: 0,
            g_drive_entry: false,
            g_turn_entry: false,
            g_bite_entry: false,
            g_vocal_entry: false,
            l_drive_entry: false,
            l_turn_entry: false,
            l_drive_ever: false,
            l_turn_ever: false,
            any_paid_l_drive_ever: false,
            any_paid_l_turn_ever: false,
            expressed_drive_ever_any: false,
            expressed_turn_ever_any: false,
            eq_1uj_strokes: 0,
            eq_2uj_strokes: 0,
            b3_to_5uj_strokes: 0,
            gt5uj_strokes: 0,
            ever_encysted: false,
            in_spore_now: false,
            reawakened: false,
            offspring_total: 0,
            reproduced_after_stage2: false,
            reproduced_after_stage3: false,
            reproduced_after_stroke: false,
            reproduced_after_any_stroke: false,
            saw_cap_denied_stage3: false,
            saw_cap_denied_stroke: false,
            saw_cap_denied_any_stroke: false,
            had_weight_driven_stroke: false,
            had_drive_weight_stroke: false,
            last_seen_tick: tick,
        }
    }

    fn new(w0: &World) -> Self {
        let mut active = BTreeMap::new();
        let mut org_loci_len = BTreeMap::new();
        for o in &w0.life.organisms {
            active.insert(
                o.id,
                Self::blank_track(o.id, o.parent, o.second_parent, false, w0.tick),
            );
            org_loci_len.insert(o.id, o.genome.loci.len());
        }
        for sp in &w0.life.spores {
            let mut tr = Self::blank_track(sp.id, sp.parent, 0, false, w0.tick);
            tr.ever_encysted = true;
            tr.in_spore_now = true;
            active.insert(sp.id, tr);
        }
        Self {
            seed: w0.seed,
            active,
            births_post_t0: 0,
            sexual_births_post_t0: 0,
            clonal_births_post_t0: 0,
            mutated_births_post_t0: 0,
            complementary_recomb_opps: 0,
            same_tick_newborn_deaths: 0,
            unmatched_deaths: 0,
            silent_spore_expiries: 0,
            stage1_count: 0,
            stage2_count: 0,
            stage3_count: 0,
            stage4_count: 0,
            any_paid_stroke_count: 0,
            any_paid_stroke_non_stage4_count: 0,
            any_paid_stroke_never_stage3_count: 0,
            rollout_only_paid_stroke_orgs: 0,
            paid_without_drive_weight_orgs: 0,
            missing_s3_brain_obs: 0,
            paid_stroke_events_total: 0,
            nonpositive_fresh_payment_rejected: 0,
            paid_stroke_uj_total: 0,
            post_t0_paid_stroke_events: 0,
            post_t0_paid_stroke_uj: 0,
            stage4_paid_stroke_events: 0,
            stage4_paid_stroke_uj: 0,
            eq_1uj_stroke_events: 0,
            eq_2uj_stroke_events: 0,
            b3_to_5uj_stroke_events: 0,
            gt5uj_stroke_events: 0,
            genome_split: SplitMatrixCounts::default(),
            live_entry_split: SplitMatrixCounts::default(),
            live_ever_split: SplitMatrixCounts::default(),
            inherited_bite_s3: 0,
            inherited_vocal_s3: 0,
            stage3_only_records: Vec::new(),
            strict_stage4_records: Vec::new(),
            any_paid_records: Vec::new(),
            stage1_outcomes: CohortOutcomeAgg::default(),
            stage2_outcomes: CohortOutcomeAgg::default(),
            stage3_outcomes: CohortOutcomeAgg::default(),
            stage4_outcomes: CohortOutcomeAgg::default(),
            any_paid_outcomes: CohortOutcomeAgg::default(),
            stage2_org_ticks: 0,
            distinct_stage2_parents: std::collections::BTreeSet::new(),
            distinct_multi_unanchored_parents: std::collections::BTreeSet::new(),
            org_loci_len,
            snapshotted_s3_ids: std::collections::BTreeSet::new(),
            duplications_observed_s2: 0,
            true_duplications_s2: 0,
            duplications_observed_s3: 0,
            stage3_entry_snapshots: Vec::new(),
            pred_gate_total_samples: 0,
            pred_gate_nodes_ge_2: 0,
            pred_gate_neural_gt_0: 0,
            pred_gate_neural_gt_002: 0,
            pred_gate_neural_gt_1e4: 0,
            pred_gate_muscle_ge_004: 0,
            pred_gate_muscle_ge_008: 0,
            pred_gate_gut_ge_005: 0,
            pred_gate_gut_ge_006: 0,
            pred_gate_action2_gt_0: 0,
            pred_gate_action2_gt_002: 0,
            pred_gate_atp_ge_8000: 0,
            pred_gate_bite_eligible: 0,
        }
    }

    fn retire_track(
        &mut self,
        tr: D5bLineageTrack,
        kind: TrackRetireKind,
        death_cause: Option<protocol::DeathCause>,
        w: &World,
    ) {
        if !tr.born_post_t0 {
            return;
        }
        if tr.paid_strokes_count > 0 && !tr.had_weight_driven_stroke {
            self.rollout_only_paid_stroke_orgs += 1;
        }
        if tr.paid_strokes_count > 0 && !tr.had_drive_weight_stroke {
            self.paid_without_drive_weight_orgs += 1;
        }
        if tr.first_any_stroke_tick.is_some() && tr.stage4_stroke_tick.is_none() {
            self.any_paid_stroke_non_stage4_count += 1;
            if tr.stage3_neuro_tick.is_none() {
                self.any_paid_stroke_never_stage3_count += 1;
            }
        }
        if tr.stage3_neuro_tick.is_some() || tr.paid_strokes_count > 0 {
            let rec = || {
                json!({
                    "seed": self.seed,
                    "child_id": tr.id,
                    "parent_a": tr.parent_a,
                    "parent_b": tr.parent_b,
                    "birth_tick": tr.birth_tick,
                    "last_seen_tick": tr.last_seen_tick,
                    "obs_ticks": tr.obs_ticks,
                    "stage2_tick": tr.stage2_matured_tick,
                    "stage3_tick": tr.stage3_neuro_tick,
                    "stage4_tick": tr.stage4_stroke_tick,
                    "first_any_stroke_tick": tr.first_any_stroke_tick,
                    "inherited_drive": tr.g_drive_entry || tr.g_drive_now,
                    "inherited_turn": tr.g_turn_entry || tr.g_turn_now,
                    "inherited_bite": tr.g_bite_entry || tr.g_bite_now,
                    "inherited_vocal": tr.g_vocal_entry || tr.g_vocal_now,
                    "expressed_drive_ever": tr.expressed_drive_ever_any,
                    "expressed_turn_ever": tr.expressed_turn_ever_any,
                    "expressed_drive_ever_neural_gt02": tr.l_drive_ever,
                    "expressed_turn_ever_neural_gt02": tr.l_turn_ever,
                    "any_paid_l_drive_ever": tr.any_paid_l_drive_ever,
                    "any_paid_l_turn_ever": tr.any_paid_l_turn_ever,
                    "paid_strokes": tr.paid_strokes_count,
                    "eq_1uj_strokes": tr.eq_1uj_strokes,
                    "eq_2uj_strokes": tr.eq_2uj_strokes,
                    "3_to_5uj_strokes": tr.b3_to_5uj_strokes,
                    "gt5uj_strokes": tr.gt5uj_strokes,
                    "paid_uj": tr.total_paid_stroke_uj,
                    "stage4_paid_strokes": tr.stage4_paid_strokes_count,
                    "stage4_eq_1uj_strokes": tr.stage4_eq_1uj_strokes,
                    "stage4_eq_2uj_strokes": tr.stage4_eq_2uj_strokes,
                    "stage4_3_to_5uj_strokes": tr.stage4_3_to_5uj_strokes,
                    "stage4_gt5uj_strokes": tr.stage4_gt5uj_strokes,
                    "stage4_paid_uj": tr.stage4_total_paid_stroke_uj,
                    "reproduced_after_stage4_stroke": tr.reproduced_after_stroke,
                    "reproduced_after_any_stroke": tr.reproduced_after_any_stroke,
                })
            };
            if tr.stage4_stroke_tick.is_some() && self.strict_stage4_records.len() < 256 {
                self.strict_stage4_records.push(rec());
            }
            if tr.paid_strokes_count > 0 {
                if self.any_paid_records.len() < 256 {
                    self.any_paid_records.push(rec());
                }
            } else if tr.stage3_neuro_tick.is_some() && self.stage3_only_records.len() < 128 {
                self.stage3_only_records.push(rec());
            }
        }
        let st = w.patho_clade_log.as_ref().and_then(|m| m.get(&tr.id));
        let active_inf = !matches!(kind, TrackRetireKind::Died | TrackRetireKind::SilentSporeExpiry)
            && w.patho.hosts.get(&tr.id).is_some_and(|h| h.is_infected());
        if tr.stage1_birth {
            self.stage1_outcomes.record(
                &tr,
                kind,
                death_cause,
                st,
                active_inf,
                OutcomeStrokeScope::AllPaidStage4Repro,
            );
        }
        if tr.stage2_matured_tick.is_some() {
            self.stage2_outcomes.record(
                &tr,
                kind,
                death_cause,
                st,
                active_inf,
                OutcomeStrokeScope::AllPaidStage4Repro,
            );
        }
        if tr.stage3_neuro_tick.is_some() {
            if tr.s3_brain_recorded {
                self.genome_split.add(tr.g_drive_entry, tr.g_turn_entry);
                self.live_entry_split.add(tr.l_drive_entry, tr.l_turn_entry);
                self.live_ever_split.add(tr.l_drive_ever, tr.l_turn_ever);
                if tr.g_bite_entry {
                    self.inherited_bite_s3 += 1;
                }
                if tr.g_vocal_entry {
                    self.inherited_vocal_s3 += 1;
                }
            } else {
                self.missing_s3_brain_obs += 1;
            }
            self.stage3_outcomes.record(
                &tr,
                kind,
                death_cause,
                st,
                active_inf,
                OutcomeStrokeScope::AllPaidStage4Repro,
            );
        }
        if tr.stage4_stroke_tick.is_some() {
            self.stage4_outcomes.record(
                &tr,
                kind,
                death_cause,
                st,
                active_inf,
                OutcomeStrokeScope::StrictStage4Only,
            );
        }
        if tr.first_any_stroke_tick.is_some() {
            self.any_paid_outcomes.record(
                &tr,
                kind,
                death_cause,
                st,
                active_inf,
                OutcomeStrokeScope::AnyPaidIncludingRepro,
            );
        }
    }

    fn promote_parent_from_birth(&mut self, pid: u64, p_s2: bool, p_s3: bool, t: u64) {
        if pid == 0 {
            return;
        }
        if let Some(tr) = self.active.get_mut(&pid) {
            if tr.born_post_t0 && tr.stage1_birth {
                if tr.stage2_matured_tick.is_none() && p_s2 {
                    tr.stage2_matured_tick = Some(t);
                    self.stage2_count += 1;
                }
                if tr.stage2_matured_tick.is_some() && p_s3 && tr.stage3_neuro_tick.is_none() {
                    tr.stage3_neuro_tick = Some(t);
                    self.stage3_count += 1;
                }
            }
        }
    }

    fn credit_parent(&mut self, pid: u64) {
        if pid == 0 {
            return;
        }
        if let Some(p) = self.active.get_mut(&pid) {
            p.offspring_total += 1;
            if p.stage2_matured_tick.is_some() {
                p.reproduced_after_stage2 = true;
            }
            if p.stage3_neuro_tick.is_some() {
                p.reproduced_after_stage3 = true;
            }
            if p.stage4_stroke_tick.is_some() {
                p.reproduced_after_stroke = true;
            }
            if p.first_any_stroke_tick.is_some() {
                p.reproduced_after_any_stroke = true;
            }
        }
    }

    fn advance_stage_from_event(
        tr: &mut D5bLineageTrack,
        stage2_count: &mut usize,
        stage3_count: &mut usize,
        t: u64,
        s2_now: bool,
        s3_now: bool,
        l_drive: bool,
        l_turn: bool,
    ) {
        if !tr.born_post_t0 || !tr.stage1_birth {
            return;
        }
        if tr.stage2_matured_tick.is_none() && s2_now {
            tr.stage2_matured_tick = Some(t);
            *stage2_count += 1;
        }
        if tr.stage2_matured_tick.is_some() && s3_now && tr.stage3_neuro_tick.is_none() {
            tr.stage3_neuro_tick = Some(t);
            *stage3_count += 1;
        }
        if tr.stage3_neuro_tick.is_some() {
            if !tr.s3_brain_recorded && tr.g_computed {
                tr.s3_brain_recorded = true;
                tr.g_drive_entry = tr.g_drive_now;
                tr.g_turn_entry = tr.g_turn_now;
                tr.g_bite_entry = tr.g_bite_now;
                tr.g_vocal_entry = tr.g_vocal_now;
                tr.l_drive_entry = l_drive;
                tr.l_turn_entry = l_turn;
            }
            tr.l_drive_ever |= l_drive;
            tr.l_turn_ever |= l_turn;
        }
    }

    fn observe_tick(&mut self, w: &World, t: u64) {
        // 1. Phase 5: event-time attribution of every `paid > 0` muscular stroke using flags
        // and brain-row state captured synchronously at ATP payment before Phase 6.
        for ev in &w.life.last_step_paid_strokes {
            if ev.paid_uj <= 0 {
                self.nonpositive_fresh_payment_rejected += 1;
                continue;
            }
            self.paid_stroke_events_total += 1;
            self.paid_stroke_uj_total += ev.paid_uj;
            match ev.paid_uj {
                1 => self.eq_1uj_stroke_events += 1,
                2 => self.eq_2uj_stroke_events += 1,
                3..=5 => self.b3_to_5uj_stroke_events += 1,
                _ => self.gt5uj_stroke_events += 1,
            }
            if let Some(tr) = self.active.get_mut(&ev.org_id) {
                tr.paid_strokes_count += 1;
                tr.total_paid_stroke_uj += ev.paid_uj;
                match ev.paid_uj {
                    1 => tr.eq_1uj_strokes += 1,
                    2 => tr.eq_2uj_strokes += 1,
                    3..=5 => tr.b3_to_5uj_strokes += 1,
                    _ => tr.gt5uj_strokes += 1,
                }
                tr.any_paid_l_drive_ever |= ev.l_drive;
                tr.any_paid_l_turn_ever |= ev.l_turn;
                tr.expressed_drive_ever_any |= ev.l_drive;
                tr.expressed_turn_ever_any |= ev.l_turn;
                tr.had_weight_driven_stroke |= ev.l_drive || ev.l_turn;
                tr.had_drive_weight_stroke |= ev.l_drive;
                if tr.born_post_t0 {
                    self.post_t0_paid_stroke_events += 1;
                    self.post_t0_paid_stroke_uj += ev.paid_uj;
                    if tr.first_any_stroke_tick.is_none() {
                        tr.first_any_stroke_tick = Some(t);
                        self.any_paid_stroke_count += 1;
                    }
                    let s2_now = ev.nodes >= 3 && !ev.anchored;
                    let s3_now = s2_now && ev.muscle_ge_008 && ev.neural_gt_002;
                    if tr.stage1_birth {
                        Self::advance_stage_from_event(
                            tr,
                            &mut self.stage2_count,
                            &mut self.stage3_count,
                            t,
                            s2_now,
                            s3_now,
                            ev.l_drive,
                            ev.l_turn,
                        );
                        if s3_now {
                            self.stage4_paid_stroke_events += 1;
                            self.stage4_paid_stroke_uj += ev.paid_uj;
                            tr.stage4_paid_strokes_count += 1;
                            tr.stage4_total_paid_stroke_uj += ev.paid_uj;
                            match ev.paid_uj {
                                1 => tr.stage4_eq_1uj_strokes += 1,
                                2 => tr.stage4_eq_2uj_strokes += 1,
                                3..=5 => tr.stage4_3_to_5uj_strokes += 1,
                                _ => tr.stage4_gt5uj_strokes += 1,
                            }
                            if tr.stage4_stroke_tick.is_none() {
                                tr.stage4_stroke_tick = Some(t);
                                self.stage4_count += 1;
                            }
                        }
                    }
                }
            }
        }

        // 1b. Pre-birth Phase-6 growth & regeneration lifecycle stage events (strictly BEFORE
        // Step 2 births so parents maturing in Phase 6 get `reproduced_after_stage2/3` credit).
        for ev in &w.life.last_step_lifecycle_stages {
            if let Some(tr) = self.active.get_mut(&ev.org_id) {
                Self::advance_stage_from_event(
                    tr,
                    &mut self.stage2_count,
                    &mut self.stage3_count,
                    t,
                    ev.s2,
                    ev.s3,
                    ev.l_drive,
                    ev.l_turn,
                );
            }
        }

        // 2. Phase 6b: committed births (AFTER Phase 6 growth & Phase 5 strokes so parents
        // maturing in Phase 6 or stroking in Phase 5 get accurate same-tick reproduction flags).
        let mut born_this_tick = std::collections::BTreeSet::new();
        let mut birth_parent_loci: BTreeMap<
            u64,
            (Option<usize>, Option<usize>, u64, u64, bool, bool, bool, bool),
        > = BTreeMap::new();
        for ev in &w.life.last_step_births {
            self.births_post_t0 += 1;
            if ev.parent_b != 0 {
                self.sexual_births_post_t0 += 1;
            } else {
                self.clonal_births_post_t0 += 1;
            }
            if ev.mutated {
                self.mutated_births_post_t0 += 1;
            }
            if ev.complementary_recomb_opp {
                self.complementary_recomb_opps += 1;
            }
            born_this_tick.insert(ev.child_id);
            let pa_loci = self.org_loci_len.get(&ev.parent_a).copied();
            let pb_loci = if ev.parent_b != 0 {
                self.org_loci_len.get(&ev.parent_b).copied()
            } else {
                None
            };
            let pa_was_s2 = ev.parent_a != 0
                && (ev.parent_a_s2
                    || self
                        .active
                        .get(&ev.parent_a)
                        .is_some_and(|p| p.stage2_matured_tick.is_some()));
            let pb_was_s2 = ev.parent_b != 0
                && (ev.parent_b_s2
                    || self
                        .active
                        .get(&ev.parent_b)
                        .is_some_and(|p| p.stage2_matured_tick.is_some()));
            if pa_was_s2 {
                self.distinct_stage2_parents.insert(ev.parent_a);
            }
            if pb_was_s2 {
                self.distinct_stage2_parents.insert(ev.parent_b);
            }
            if ev.parent_a != 0 && (ev.parent_a_multi_unanchored || pa_was_s2) {
                self.distinct_multi_unanchored_parents.insert(ev.parent_a);
            }
            if ev.parent_b != 0 && (ev.parent_b_multi_unanchored || pb_was_s2) {
                self.distinct_multi_unanchored_parents.insert(ev.parent_b);
            }
            birth_parent_loci.insert(
                ev.child_id,
                (
                    pa_loci,
                    pb_loci,
                    ev.parent_a,
                    ev.parent_b,
                    pa_was_s2,
                    ev.parent_a_s3,
                    pb_was_s2,
                    ev.parent_b_s3,
                ),
            );
            self.promote_parent_from_birth(ev.parent_a, ev.parent_a_s2, ev.parent_a_s3, t);
            self.credit_parent(ev.parent_a);
            if ev.parent_b != 0 && ev.parent_b != ev.parent_a {
                self.promote_parent_from_birth(ev.parent_b, ev.parent_b_s2, ev.parent_b_s3, t);
                self.credit_parent(ev.parent_b);
            }
            let mut ctr = Self::blank_track(ev.child_id, ev.parent_a, ev.parent_b, true, t);
            ctr.stage1_checked = true;
            ctr.stage1_birth = ev.child_stage1;
            if ctr.stage1_birth {
                self.stage1_count += 1;
            }
            self.active.insert(ev.child_id, ctr);
        }

        // 2b. Post-birth pathogen-step pre-removal events (`last_step_patho_death_stages`):
        // processed AFTER Step 2 births so a non-S3 parent that reproduces in Phase 6b and only
        // qualifies for S3 later during `step_patho_coupled` (e.g. via HGT) before dying is
        // recorded in Stage 3 without retroactively crediting `reproduced_after_stage3`.
        for ev in &w.life.last_step_patho_death_stages {
            if let Some(tr) = self.active.get_mut(&ev.org_id) {
                Self::advance_stage_from_event(
                    tr,
                    &mut self.stage2_count,
                    &mut self.stage3_count,
                    t,
                    ev.s2,
                    ev.s3,
                    ev.l_drive,
                    ev.l_turn,
                );
            }
        }

        // 3. End-of-tick live organism & dormant spore state reconciliation (canonical S3 predicate).
        for o in &w.life.organisms {
            if !self.active.contains_key(&o.id) {
                self.births_post_t0 += 1;
                self.credit_parent(o.parent);
                if o.second_parent != 0 && o.second_parent != o.parent {
                    self.credit_parent(o.second_parent);
                }
                self.active.insert(
                    o.id,
                    Self::blank_track(o.id, o.parent, o.second_parent, true, t),
                );
            }
            let tr = self.active.get_mut(&o.id).expect("track inserted above");
            if !tr.stage1_checked {
                tr.stage1_checked = true;
                tr.stage1_birth = o.graph.nodes.len() >= 3 && o.expr.muscle >= 0.08;
                if tr.stage1_birth {
                    self.stage1_count += 1;
                }
            }
            if tr.in_spore_now {
                tr.reawakened = true;
                tr.in_spore_now = false;
            }
            tr.obs_ticks += 1;
            tr.last_seen_tick = t;
            if tr.born_post_t0 && tr.stage1_birth {
                if !tr.g_computed || (t % 16 == 0 && !tr.s3_brain_recorded) {
                    let bg = sim_life::brain::PredictiveForebrain::from_genome(&o.genome);
                    tr.g_computed = true;
                    tr.g_drive_now = brain_row_nonzero(&bg.w_reflex, &bg.w_act, 0);
                    tr.g_turn_now = brain_row_nonzero(&bg.w_reflex, &bg.w_act, 1);
                    tr.g_bite_now = brain_row_nonzero(&bg.w_reflex, &bg.w_act, 2);
                    tr.g_vocal_now = brain_row_nonzero(&bg.w_reflex, &bg.w_act, 3);
                }
                if tr.stage2_matured_tick.is_none() && o.nodes >= 3 && !o.sessile_anchored {
                    tr.stage2_matured_tick = Some(t);
                    self.stage2_count += 1;
                }
                if tr.stage2_matured_tick.is_some()
                    && is_stage3_state(o.nodes, o.sessile_anchored, o.expr.muscle, o.expr.neural)
                    && tr.stage3_neuro_tick.is_none()
                {
                    tr.stage3_neuro_tick = Some(t);
                    self.stage3_count += 1;
                }
                if tr.stage3_neuro_tick.is_some() {
                    if !tr.s3_brain_recorded {
                        tr.s3_brain_recorded = true;
                        tr.g_drive_entry = tr.g_drive_now;
                        tr.g_turn_entry = tr.g_turn_now;
                        tr.g_bite_entry = tr.g_bite_now;
                        tr.g_vocal_entry = tr.g_vocal_now;
                        tr.l_drive_entry = brain_row_nonzero(&o.brain.w_reflex, &o.brain.w_act, 0);
                        tr.l_turn_entry = brain_row_nonzero(&o.brain.w_reflex, &o.brain.w_act, 1);
                    }
                    tr.l_drive_ever |= brain_row_nonzero(&o.brain.w_reflex, &o.brain.w_act, 0);
                    tr.l_turn_ever |= brain_row_nonzero(&o.brain.w_reflex, &o.brain.w_act, 1);
                }
                tr.expressed_drive_ever_any |= brain_row_nonzero(&o.brain.w_reflex, &o.brain.w_act, 0);
                tr.expressed_turn_ever_any |= brain_row_nonzero(&o.brain.w_reflex, &o.brain.w_act, 1);
            }
            let tr_is_s2 = tr.stage2_matured_tick.is_some();
            let tr_is_s3 = tr.stage3_neuro_tick.is_some();
            if tr_is_s2 {
                self.stage2_org_ticks += 1;
            }
            let child_loci = o.genome.loci.len();
            if let Some(&(pa_loci, pb_loci, pa, pb, pa_s2, pa_s3, pb_s2, pb_s3)) =
                birth_parent_loci.get(&o.id)
            {
                let gained = pa_loci.is_some_and(|pl| child_loci > pl)
                    || pb_loci.is_some_and(|pl| child_loci > pl);
                if gained {
                    if pa_s2 || pb_s2 {
                        self.duplications_observed_s2 += 1;
                    }
                    let max_pl = match (pa_loci, pb_loci) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (Some(a), None) if pb == 0 => Some(a),
                        _ => None,
                    };
                    if max_pl.is_some_and(|mpl| child_loci > mpl) && (pa_s2 || pb_s2) {
                        self.true_duplications_s2 += 1;
                    }
                    let pa_was_s3 = pa != 0
                        && (pa_s3
                            || self
                                .active
                                .get(&pa)
                                .is_some_and(|p| p.stage3_neuro_tick.is_some()));
                    let pb_was_s3 = pb != 0
                        && (pb_s3
                            || self
                                .active
                                .get(&pb)
                                .is_some_and(|p| p.stage3_neuro_tick.is_some()));
                    if pa_was_s3 || pb_was_s3 {
                        self.duplications_observed_s3 += 1;
                    }
                }
            }
            self.org_loci_len.insert(o.id, child_loci);
            if tr_is_s3
                && !self.snapshotted_s3_ids.contains(&o.id)
                && self.stage3_entry_snapshots.len() < 32
            {
                self.snapshotted_s3_ids.insert(o.id);
                let w_act_nnz = o
                    .brain
                    .w_act
                    .iter()
                    .flatten()
                    .filter(|&&x| x != 0.0)
                    .count();
                let w_act_max_abs = o
                    .brain
                    .w_act
                    .iter()
                    .flatten()
                    .fold(0.0f64, |m, &x| m.max(f64::from(x.abs())));
                let w_reflex_nnz = o
                    .brain
                    .w_reflex
                    .iter()
                    .flatten()
                    .filter(|&&x| x != 0.0)
                    .count();
                let w_reflex_max_abs = o
                    .brain
                    .w_reflex
                    .iter()
                    .flatten()
                    .fold(0.0f64, |m, &x| m.max(f64::from(x.abs())));
                self.stage3_entry_snapshots.push(json!({
                    "org_id": o.id,
                    "tick": t,
                    "loci_len": child_loci,
                    "nodes": o.nodes,
                    "muscle": o.expr.muscle,
                    "neural": o.expr.neural,
                    "gut": o.expr.gut,
                    "photo": o.expr.photo,
                    "adhesion": o.expr.adhesion,
                    "structure": o.expr.structure,
                    "w_act_nnz": w_act_nnz,
                    "w_act_max_abs": w_act_max_abs,
                    "w_reflex_nnz": w_reflex_nnz,
                    "w_reflex_max_abs": w_reflex_max_abs,
                    "atp_uj": o.atp_uj,
                    "biomass": o.biomass,
                    "infected": w.patho.hosts.get(&o.id).is_some_and(|h| h.is_infected()),
                }));
            }
            {
                self.pred_gate_total_samples += 1;
                if o.nodes >= 2 {
                    self.pred_gate_nodes_ge_2 += 1;
                }
                if o.expr.neural > 0.0 {
                    self.pred_gate_neural_gt_0 += 1;
                }
                if o.expr.neural > 0.02 {
                    self.pred_gate_neural_gt_002 += 1;
                }
                if o.expr.neural > 1e-4 {
                    self.pred_gate_neural_gt_1e4 += 1;
                }
                if o.expr.muscle >= 0.04 {
                    self.pred_gate_muscle_ge_004 += 1;
                }
                if o.expr.muscle >= 0.08 {
                    self.pred_gate_muscle_ge_008 += 1;
                }
                if o.expr.gut >= 0.05 {
                    self.pred_gate_gut_ge_005 += 1;
                }
                if o.expr.gut >= 0.06 {
                    self.pred_gate_gut_ge_006 += 1;
                }
                if o.action_vec[2] > 0.0 {
                    self.pred_gate_action2_gt_0 += 1;
                }
                if o.action_vec[2] > 0.02 {
                    self.pred_gate_action2_gt_002 += 1;
                }
                if o.atp_uj >= 8_000 {
                    self.pred_gate_atp_ge_8000 += 1;
                }
                if o.is_live_bite_eligible() {
                    self.pred_gate_bite_eligible += 1;
                }
            }
        }

        for sp in &w.life.spores {
            if let Some(tr) = self.active.get_mut(&sp.id) {
                tr.ever_encysted = true;
                tr.in_spore_now = true;
                tr.last_seen_tick = t;
            }
        }

        // Per-organism cap-denial attribution (marks ONLY organisms denied a birth slot).
        for &denied_id in &w.life.last_step_cap_denied {
            if let Some(tr) = self.active.get_mut(&denied_id) {
                if tr.stage3_neuro_tick.is_some() {
                    tr.saw_cap_denied_stage3 = true;
                }
                if tr.stage4_stroke_tick.is_some() {
                    tr.saw_cap_denied_stroke = true;
                }
                if tr.first_any_stroke_tick.is_some() {
                    tr.saw_cap_denied_any_stroke = true;
                }
            }
        }

        // 4. Retire dead organisms / spores cleanly via lossless last_step_deaths.
        for dr in &w.last_step_deaths {
            self.org_loci_len.remove(&dr.id);
            if born_this_tick.contains(&dr.id) {
                self.same_tick_newborn_deaths += 1;
            }
            if let Some(tr) = self.active.remove(&dr.id) {
                self.retire_track(tr, TrackRetireKind::Died, Some(dr.cause), w);
            } else {
                self.unmatched_deaths += 1;
            }
        }

        // 5. Periodic sweep if any track vanished without a DeathRecord (e.g. silent spore expiry).
        if t % 1_000 == 0 {
            let stale_ids: Vec<u64> = self
                .active
                .iter()
                .filter_map(|(&id, tr)| (tr.last_seen_tick < t).then_some(id))
                .collect();
            for id in stale_ids {
                if let Some(tr) = self.active.remove(&id) {
                    if tr.born_post_t0 {
                        self.silent_spore_expiries += 1;
                    }
                    self.retire_track(tr, TrackRetireKind::SilentSporeExpiry, None, w);
                }
            }
        }
    }

    fn finalize(mut self, w: &World, ticks: u64) -> Value {
        let rem: Vec<u64> = self.active.keys().copied().collect();
        for id in rem {
            if let Some(tr) = self.active.remove(&id) {
                let kind = if tr.last_seen_tick < ticks {
                    if tr.born_post_t0 {
                        self.silent_spore_expiries += 1;
                    }
                    TrackRetireKind::SilentSporeExpiry
                } else if tr.in_spore_now {
                    TrackRetireKind::CensoredSpore40k
                } else {
                    TrackRetireKind::CensoredAlive40k
                };
                self.retire_track(tr, kind, None, w);
            }
        }
        assert_eq!(self.stage1_outcomes.count, self.stage1_count);
        assert_eq!(self.stage2_outcomes.count, self.stage2_count);
        assert_eq!(self.stage3_outcomes.count, self.stage3_count);
        assert_eq!(self.stage4_outcomes.count, self.stage4_count);
        assert_eq!(self.any_paid_outcomes.count, self.any_paid_stroke_count);
        assert_eq!(
            self.stage4_count + self.any_paid_stroke_non_stage4_count,
            self.any_paid_stroke_count
        );
        assert_eq!(
            self.genome_split.total() + self.missing_s3_brain_obs,
            self.stage3_count
        );
        assert_eq!(
            self.live_entry_split.total() + self.missing_s3_brain_obs,
            self.stage3_count
        );
        assert_eq!(
            self.live_ever_split.total() + self.missing_s3_brain_obs,
            self.stage3_count
        );
        assert_eq!(
            self.eq_1uj_stroke_events
                + self.eq_2uj_stroke_events
                + self.b3_to_5uj_stroke_events
                + self.gt5uj_stroke_events,
            self.paid_stroke_events_total
        );
        let pred_gate_org_samples = json!({
            "total_samples": self.pred_gate_total_samples,
            "nodes_ge_2": self.pred_gate_nodes_ge_2,
            "neural_gt_0": self.pred_gate_neural_gt_0,
            "neural_gt_002": self.pred_gate_neural_gt_002,
            "neural_gt_1e4": self.pred_gate_neural_gt_1e4,
            "muscle_ge_004": self.pred_gate_muscle_ge_004,
            "muscle_ge_008": self.pred_gate_muscle_ge_008,
            "gut_ge_005": self.pred_gate_gut_ge_005,
            "gut_ge_006": self.pred_gate_gut_ge_006,
            "action2_gt_0": self.pred_gate_action2_gt_0,
            "action2_gt_002": self.pred_gate_action2_gt_002,
            "atp_ge_8000": self.pred_gate_atp_ge_8000,
            "bite_eligible": self.pred_gate_bite_eligible,
        });
        let stage3_weight_splits = json!({
            "genome_derived": self.genome_split.to_json(),
            "inherited_bite_s3": self.inherited_bite_s3,
            "inherited_vocal_s3": self.inherited_vocal_s3,
            "live_plastic_entry": self.live_entry_split.to_json(),
            "live_plastic_ever": self.live_ever_split.to_json(),
        });
        let mut out = json!({
            "births_post_t0": self.births_post_t0,
            "same_tick_newborn_deaths": self.same_tick_newborn_deaths,
            "unmatched_deaths": self.unmatched_deaths,
            "aborted_newborn_deaths": self.same_tick_newborn_deaths + self.unmatched_deaths,
            "silent_spore_expiries": self.silent_spore_expiries,
            "stage1_birth_motile_graph3_mus008": self.stage1_count,
            "stage2_matured_nodes3_unanchored": self.stage2_count,
            "stage3_neuromuscular_neural002": self.stage3_count,
            "stage4_paid_stroke_positive": self.stage4_count,
            "any_paid_stroke_count": self.any_paid_stroke_count,
            "missing_s3_brain_obs": self.missing_s3_brain_obs,
            "paid_stroke_events_total": self.paid_stroke_events_total,
            "paid_stroke_uj_total": self.paid_stroke_uj_total,
            "post_t0_paid_stroke_events": self.post_t0_paid_stroke_events,
            "post_t0_paid_stroke_uj": self.post_t0_paid_stroke_uj,
            "stage4_paid_stroke_events": self.stage4_paid_stroke_events,
            "stage4_paid_stroke_uj": self.stage4_paid_stroke_uj,
            "stage3_weight_splits": stage3_weight_splits,
            "stage3_only_records_count": self.stage3_only_records.len(),
            "stage3_only_records": self.stage3_only_records,
            "strict_stage4_records_count": self.strict_stage4_records.len(),
            "strict_stage4_records": self.strict_stage4_records,
            "stage4_paid_records_count": self.strict_stage4_records.len(),
            "stage4_paid_records": self.strict_stage4_records,
            "any_paid_records_count": self.any_paid_records.len(),
            "any_paid_records": self.any_paid_records,
            "stage1_outcomes": self.stage1_outcomes.to_json(),
            "stage2_outcomes": self.stage2_outcomes.to_json(),
            "stage3_outcomes": self.stage3_outcomes.to_json(),
            "stage4_outcomes": self.stage4_outcomes.to_json(),
            "any_paid_outcomes": self.any_paid_outcomes.to_json(),
            "stage2_org_ticks": self.stage2_org_ticks,
            "distinct_stage2_parents": self.distinct_stage2_parents.len(),
            "duplications_observed_s2": self.duplications_observed_s2,
            "duplications_observed_s3": self.duplications_observed_s3,
            "stage3_entry_snapshots": self.stage3_entry_snapshots,
            "pred_gate_org_samples": pred_gate_org_samples,
        });
        if let Some(obj) = out.as_object_mut() {
            obj.insert(
                "any_paid_stroke_non_stage4_count".to_string(),
                json!(self.any_paid_stroke_non_stage4_count),
            );
            obj.insert(
                "any_paid_stroke_never_stage3_count".to_string(),
                json!(self.any_paid_stroke_never_stage3_count),
            );
            obj.insert("eq_1uj_stroke_events".to_string(), json!(self.eq_1uj_stroke_events));
            obj.insert("eq_2uj_stroke_events".to_string(), json!(self.eq_2uj_stroke_events));
            obj.insert("3_to_5uj_stroke_events".to_string(), json!(self.b3_to_5uj_stroke_events));
            obj.insert("gt5uj_stroke_events".to_string(), json!(self.gt5uj_stroke_events));
            obj.insert(
                "nonpositive_fresh_payment_rejected".to_string(),
                json!(self.nonpositive_fresh_payment_rejected),
            );
            obj.insert(
                "escrow_only_stroke_ticks".to_string(),
                json!(w.life.stroke_escrow_only_ticks),
            );
            obj.insert("strict_stage4_records_cap".to_string(), json!(256usize));
            obj.insert(
                "strict_stage4_records_truncated".to_string(),
                json!(self.strict_stage4_records.len() < self.stage4_count),
            );
            obj.insert(
                "strict_stage4_records_omitted".to_string(),
                json!(self.stage4_count.saturating_sub(self.strict_stage4_records.len())),
            );
            obj.insert("any_paid_records_cap".to_string(), json!(256usize));
            obj.insert(
                "any_paid_records_truncated".to_string(),
                json!(self.any_paid_records.len() < self.any_paid_stroke_count),
            );
            obj.insert(
                "any_paid_records_omitted".to_string(),
                json!(self.any_paid_stroke_count.saturating_sub(self.any_paid_records.len())),
            );
            obj.insert("sexual_births_post_t0".to_string(), json!(self.sexual_births_post_t0));
            obj.insert("clonal_births_post_t0".to_string(), json!(self.clonal_births_post_t0));
            obj.insert("mutated_births_post_t0".to_string(), json!(self.mutated_births_post_t0));
            obj.insert("complementary_recomb_opps".to_string(), json!(self.complementary_recomb_opps));
            obj.insert(
                "distinct_multi_unanchored_parents".to_string(),
                json!(self.distinct_multi_unanchored_parents.len()),
            );
            obj.insert(
                "any_post_t0_paid_stroke_orgs".to_string(),
                json!(self.any_paid_stroke_count),
            );
            obj.insert(
                "any_post_t0_paid_stroke_events".to_string(),
                json!(self.post_t0_paid_stroke_events),
            );
            obj.insert(
                "any_post_t0_paid_stroke_uj".to_string(),
                json!(self.post_t0_paid_stroke_uj),
            );
            obj.insert(
                "any_post_t0_paid_records_count".to_string(),
                json!(self.any_paid_records.len()),
            );
            obj.insert(
                "rollout_only_paid_stroke_orgs".to_string(),
                json!(self.rollout_only_paid_stroke_orgs),
            );
            obj.insert(
                "paid_without_drive_weight_orgs".to_string(),
                json!(self.paid_without_drive_weight_orgs),
            );
            obj.insert(
                "true_duplications_s2".to_string(),
                json!(self.true_duplications_s2),
            );
        }
        out
    }
}

fn slice_mean_p90(vals: &[f64]) -> Option<(f64, f64)> {
    if vals.is_empty() {
        return None;
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() - 1) as f64 * 0.90).round() as usize;
    Some((mean, s[idx]))
}

fn summarize_tissue_stratum(profiles: &[sim_life::TissueProfileAudit]) -> Value {
    let n = profiles.len();
    let summarize_vec3 = |get: fn(&sim_life::TissueProfileAudit) -> [f64; 3]| -> Value {
        let mut cols = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
        for p in profiles {
            let v = get(p);
            cols[0].push(v[0]);
            cols[1].push(v[1]);
            cols[2].push(v[2]);
        }
        let fmt_col = |vals: &[f64]| -> Value {
            match slice_mean_p90(vals) {
                Some((m, p)) => json!({ "mean": m, "p90": p }),
                None => json!({ "mean": Value::Null, "p90": Value::Null }),
            }
        };
        json!({
            "muscle": fmt_col(&cols[0]),
            "neural": fmt_col(&cols[1]),
            "gut": fmt_col(&cols[2]),
        })
    };
    let mut gut_used = Vec::with_capacity(n);
    let mut fallback_cnt = 0usize;
    for p in profiles {
        gut_used.push(p.actual_gut_used);
        if p.gut_used_root_fallback {
            fallback_cnt += 1;
        }
    }
    let (gum_val, gup_val) = match slice_mean_p90(&gut_used) {
        Some((m, p)) => (json!(m), json!(p)),
        None => (Value::Null, Value::Null),
    };
    let fallback_val = if n > 0 {
        json!(fallback_cnt as f64 / n as f64)
    } else {
        Value::Null
    };
    json!({
        "count": n,
        "expr": summarize_vec3(|p| p.expr),
        "root_post_diff": summarize_vec3(|p| p.root_post_diff),
        "built_vol": summarize_vec3(|p| p.built_vol),
        "planned_vol": summarize_vec3(|p| p.planned_vol),
        "actual_gut_used_mean": gum_val,
        "actual_gut_used_p90": gup_val,
        "gut_root_fallback_frac": fallback_val,
    })
}

fn build_d5b_tissue_stratified(organisms: &[sim_life::Organism]) -> Value {
    let mut s_1 = Vec::new();
    let mut s_2 = Vec::new();
    let mut s_ge3 = Vec::new();
    let mut s_ge3_unanc = Vec::new();
    let mut s_ge3_anc = Vec::new();
    for o in organisms {
        let tp = sim_life::audit_organism_tissue_profile(o);
        match o.nodes {
            1 => s_1.push(tp),
            2 => s_2.push(tp),
            _ => {
                s_ge3.push(tp);
                if o.sessile_anchored {
                    s_ge3_anc.push(tp);
                } else {
                    s_ge3_unanc.push(tp);
                }
            }
        }
    }
    json!({
        "nodes_1": summarize_tissue_stratum(&s_1),
        "nodes_2": summarize_tissue_stratum(&s_2),
        "nodes_ge3": summarize_tissue_stratum(&s_ge3),
        "nodes_ge3_unanchored": summarize_tissue_stratum(&s_ge3_unanc),
        "nodes_ge3_anchored": summarize_tissue_stratum(&s_ge3_anc),
    })
}

fn json_path_f64(root: &Value, path: &[&str]) -> Option<f64> {
    let mut cur = root;
    for &k in path {
        cur = cur.get(k)?;
    }
    cur.as_f64().or_else(|| cur.as_i64().map(|v| v as f64))
}

fn vec_stats_5(vals: &[f64]) -> Value {
    if vals.is_empty() {
        return json!({
            "n": 0,
            "contributing_seeds": 0,
            "sum": Value::Null,
            "min": Value::Null,
            "p25": Value::Null,
            "median": Value::Null,
            "p75": Value::Null,
            "max": Value::Null,
        });
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let sum: f64 = s.iter().sum();
    let q = |p: f64| -> f64 {
        let pos = (s.len() - 1) as f64 * p;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let w = pos - lo as f64;
        s[lo] * (1.0 - w) + s[hi] * w
    };
    json!({
        "n": s.len(),
        "contributing_seeds": s.len(),
        "sum": sum,
        "min": s[0],
        "p25": q(0.25),
        "median": q(0.50),
        "p75": q(0.75),
        "max": s[s.len() - 1],
    })
}

fn aggregate_d5b_across_seeds(seed_reports: &[Value]) -> Value {
    let agg_path = |path: &[&str]| -> Value {
        let vals: Vec<f64> = seed_reports
            .iter()
            .filter_map(|sr| json_path_f64(sr, path))
            .collect();
        vec_stats_5(&vals)
    };
    let strata_names = ["nodes_1", "nodes_2", "nodes_ge3", "nodes_ge3_unanchored", "nodes_ge3_anchored"];
    let mut tissue_agg = serde_json::Map::new();
    for st in strata_names {
        let mut st_map = serde_json::Map::new();
        st_map.insert("count".to_string(), agg_path(&["d5b_tissue_stratified", st, "count"]));
        st_map.insert("actual_gut_used_mean".to_string(), agg_path(&["d5b_tissue_stratified", st, "actual_gut_used_mean"]));
        st_map.insert("gut_root_fallback_frac".to_string(), agg_path(&["d5b_tissue_stratified", st, "gut_root_fallback_frac"]));
        for field in ["expr", "root_post_diff", "built_vol", "planned_vol"] {
            let mut fmap = serde_json::Map::new();
            for tis in ["muscle", "neural", "gut"] {
                fmap.insert(
                    tis.to_string(),
                    agg_path(&["d5b_tissue_stratified", st, field, tis, "mean"]),
                );
            }
            st_map.insert(field.to_string(), Value::Object(fmap));
        }
        tissue_agg.insert(st.to_string(), Value::Object(st_map));
    }
    let mut funnel = serde_json::Map::new();
    for key in [
        "births_post_t0",
        "sexual_births_post_t0",
        "clonal_births_post_t0",
        "mutated_births_post_t0",
        "complementary_recomb_opps",
        "distinct_stage2_parents",
        "distinct_multi_unanchored_parents",
        "same_tick_newborn_deaths",
        "unmatched_deaths",
        "stage1_birth_motile_graph3_mus008",
        "stage2_matured_nodes3_unanchored",
        "stage3_neuromuscular_neural002",
        "stage4_paid_stroke_positive",
        "any_paid_stroke_count",
        "any_paid_stroke_non_stage4_count",
        "any_paid_stroke_never_stage3_count",
        "any_post_t0_paid_stroke_orgs",
        "any_post_t0_paid_stroke_events",
        "any_post_t0_paid_stroke_uj",
        "rollout_only_paid_stroke_orgs",
        "paid_without_drive_weight_orgs",
        "true_duplications_s2",
        "paid_stroke_events_total",
        "nonpositive_fresh_payment_rejected",
        "escrow_only_stroke_ticks",
        "paid_stroke_uj_total",
        "post_t0_paid_stroke_events",
        "post_t0_paid_stroke_uj",
        "stage4_paid_stroke_events",
        "stage4_paid_stroke_uj",
        "eq_1uj_stroke_events",
        "eq_2uj_stroke_events",
        "3_to_5uj_stroke_events",
        "gt5uj_stroke_events",
    ] {
        funnel.insert(key.to_string(), agg_path(&["d5b_funnel", key]));
    }
    funnel.insert("stage3_reproduced".to_string(), agg_path(&["d5b_funnel", "stage3_outcomes", "reproduced_count"]));
    funnel.insert("stage4_reproduced_after_stroke".to_string(), agg_path(&["d5b_funnel", "stage4_outcomes", "reproduced_after_stroke_count"]));
    funnel.insert("stage4_censored_40k".to_string(), agg_path(&["d5b_funnel", "stage4_outcomes", "censored_40k"]));
    funnel.insert("stage4_viral_involved".to_string(), agg_path(&["d5b_funnel", "stage4_outcomes", "viral_burden", "ever_virally_involved_count"]));
    funnel.insert("stage4_viral_lysis_deaths".to_string(), agg_path(&["d5b_funnel", "stage4_outcomes", "viral_burden", "viral_lysis_deaths"]));
    funnel.insert("stage4_saw_cap_denied_stroke".to_string(), agg_path(&["d5b_funnel", "stage4_outcomes", "saw_cap_denied_stroke_count"]));
    json!({
        "funnel": Value::Object(funnel),
        "tissue_stratified": Value::Object(tissue_agg),
    })
}

fn cohort_ablation_audit(
    organisms: &[sim_life::Organism],
    seed: u64,
    use_prepaid_escrow: bool,
    disable_fixed_rollout: bool,
    use_funded_target_slew: bool,
    use_settled_intero: bool,
) -> Value {
    let (tier, idx) = sim_life::select_taxis_cohort_indices(organisms);
    if idx.is_empty() {
        return json!({
            "available": false,
            "tier": tier,
            "cohort_len": 0usize,
            "flags": {
                "use_prepaid_stroke_escrow": use_prepaid_escrow,
                "disable_fixed_rollout_candidates": disable_fixed_rollout,
                "use_funded_target_slew": use_funded_target_slew,
                "use_settled_interoception": use_settled_intero,
            },
        });
    }
    let eval_arm = |orgs: &[sim_life::Organism], eta: f64, mode: sim_life::TaxisTransferMode| {
        let mut arms = serde_json::Map::new();
        for (name, l_m, c_m) in [
            ("combined", 1.0, 1.0),
            ("light_only", 1.0, 0.0),
            ("chem_only", 0.0, 1.0),
            ("opposed", 1.0, -1.0),
        ] {
            let (d, t) = sim_life::taxis_assay_cohort_opts_r2(
                orgs,
                tier,
                &idx,
                seed,
                1.0,
                eta,
                l_m,
                c_m,
                mode,
                use_prepaid_escrow,
                disable_fixed_rollout,
                use_funded_target_slew,
                use_settled_intero,
            );
            arms.insert(
                name.to_string(),
                json!({
                    "v_ratio": d.v_ratio,
                    "taxis_gain": d.taxis_gain,
                    "dx_real": d.dx_real,
                    "dx_shuf": d.dx_shuf,
                    "telemetry": t,
                }),
            );
        }
        Value::Object(arms)
    };
    let mut no_hunger = organisms.to_vec();
    for &i in &idx {
        no_hunger[i].brain.w_reflex[1][1] = 0.0;
    }
    let mut no_scalar = no_hunger.clone();
    for &i in &idx {
        no_scalar[i].brain.w_reflex[1][0] = 0.0;
    }
    let mut zero_chem = organisms.to_vec();
    for &i in &idx {
        zero_chem[i].brain.w_reflex[1][5] = 0.0;
    }
    let mut zero_chem_drive = organisms.to_vec();
    for &i in &idx {
        zero_chem_drive[i].brain.w_reflex[0][5] = 0.0;
    }
    let mut flip_chem = organisms.to_vec();
    for &i in &idx {
        flip_chem[i].brain.w_reflex[1][5] = -flip_chem[i].brain.w_reflex[1][5];
    }
    let mut flip_light = organisms.to_vec();
    for &i in &idx {
        flip_light[i].brain.w_reflex[1][2] = -flip_light[i].brain.w_reflex[1][2];
        flip_light[i].brain.w_reflex[1][3] = -flip_light[i].brain.w_reflex[1][3];
    }
    let mut zero_light = organisms.to_vec();
    for &i in &idx {
        zero_light[i].brain.w_reflex[1][2] = 0.0;
        zero_light[i].brain.w_reflex[1][3] = 0.0;
    }
    let mut zero_retinal_drive = organisms.to_vec();
    for &i in &idx {
        zero_retinal_drive[i].brain.w_reflex[0][2] = 0.0;
        zero_retinal_drive[i].brain.w_reflex[0][3] = 0.0;
    }
    let mut zero_retinal_drive_flip_light = zero_retinal_drive.clone();
    for &i in &idx {
        zero_retinal_drive_flip_light[i].brain.w_reflex[1][2] =
            -zero_retinal_drive_flip_light[i].brain.w_reflex[1][2];
        zero_retinal_drive_flip_light[i].brain.w_reflex[1][3] =
            -zero_retinal_drive_flip_light[i].brain.w_reflex[1][3];
    }
    let mut zero_latent_drive = organisms.to_vec();
    for &i in &idx {
        zero_latent_drive[i].brain.w_act[0].fill(0.0);
    }
    let mut zero_latent_turn = organisms.to_vec();
    for &i in &idx {
        zero_latent_turn[i].brain.w_act[1].fill(0.0);
    }
    let mut add_back = no_hunger.clone();
    for &i in &idx {
        add_back[i].brain.w_reflex[1][1] = organisms[i].brain.w_reflex[1][1];
    }
    let (d_intact_eta0, _) = sim_life::taxis_assay_cohort_opts_r2(
        organisms,
        tier,
        &idx,
        seed,
        1.0,
        0.0,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanTransfer,
        use_prepaid_escrow,
        disable_fixed_rollout,
        use_funded_target_slew,
        use_settled_intero,
    );
    let (d_addback_eta0, _) = sim_life::taxis_assay_cohort_opts_r2(
        &add_back,
        tier,
        &idx,
        seed,
        1.0,
        0.0,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanTransfer,
        use_prepaid_escrow,
        disable_fixed_rollout,
        use_funded_target_slew,
        use_settled_intero,
    );
    let cohort_weights: Vec<Value> = idx
        .iter()
        .take(32)
        .map(|&i| {
            let o = &organisms[i];
            let max_w_act1 = o.brain.w_act[1].iter().map(|v| f64::from(*v).abs()).fold(0.0f64, f64::max);
            let max_w_ref1 = o.brain.w_reflex[1].iter().map(|v| f64::from(*v).abs()).fold(0.0f64, f64::max);
            json!({
                "id": o.id,
                "nodes": o.nodes,
                "loci": o.genome.loci.len(),
                "pigment_nm": o.genome.pigment_nm,
                "photo": (o.expr.photo * 1000.0).round() / 1000.0,
                "gut": (o.expr.gut * 1000.0).round() / 1000.0,
                "muscle": (o.expr.muscle * 1000.0).round() / 1000.0,
                "neural": (o.expr.neural * 1000.0).round() / 1000.0,
                "max_w_act1": max_w_act1,
                "max_w_ref1": max_w_ref1,
                "w_drv0": o.brain.w_reflex[0][0],
                "w_trn": [
                    o.brain.w_reflex[1][0],
                    o.brain.w_reflex[1][1],
                    o.brain.w_reflex[1][2],
                    o.brain.w_reflex[1][3],
                    o.brain.w_reflex[1][5],
                ],
            })
        })
        .collect();
    json!({
        "available": true,
        "tier": tier,
        "cohort_len": idx.len(),
        "flags": {
            "use_prepaid_stroke_escrow": use_prepaid_escrow,
            "disable_fixed_rollout_candidates": disable_fixed_rollout,
            "use_funded_target_slew": use_funded_target_slew,
            "use_settled_interoception": use_settled_intero,
        },
        "add_back_bit_identical": d_intact_eta0.taxis_gain.to_bits() == d_addback_eta0.taxis_gain.to_bits()
            && d_intact_eta0.v_ratio.to_bits() == d_addback_eta0.v_ratio.to_bits(),
        "intact_eta0": eval_arm(organisms, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "intact_cad4": eval_arm(organisms, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "no_hunger_turn_eta0": eval_arm(&no_hunger, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "no_hunger_turn_cad4": eval_arm(&no_hunger, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "no_scalar_turn_eta0": eval_arm(&no_scalar, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "no_scalar_turn_cad4": eval_arm(&no_scalar, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "zero_chem_turn_eta0": eval_arm(&zero_chem, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_chem_turn_cad4": eval_arm(&zero_chem, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "flip_chem_turn_eta0": eval_arm(&flip_chem, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "flip_chem_turn_cad4": eval_arm(&flip_chem, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "zero_chem_drive_eta0": eval_arm(&zero_chem_drive, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_chem_drive_cad4": eval_arm(&zero_chem_drive, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "flip_light_turn_eta0": eval_arm(&flip_light, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_light_turn_eta0": eval_arm(&zero_light, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_retinal_drive_eta0": eval_arm(&zero_retinal_drive, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_retinal_drive_flip_light_turn_eta0": eval_arm(&zero_retinal_drive_flip_light, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_latent_drive_eta0": eval_arm(&zero_latent_drive, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_latent_drive_cad4": eval_arm(&zero_latent_drive, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "zero_latent_turn_eta0": eval_arm(&zero_latent_turn, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_latent_turn_cad4": eval_arm(&zero_latent_turn, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "reset_cad4": eval_arm(organisms, 0.0, sim_life::TaxisTransferMode::GenomeResetCadence4),
        "reset_legacy": eval_arm(organisms, 0.0, sim_life::TaxisTransferMode::GenomeReset),
        "cohort_head": cohort_weights,
    })
}

fn pred_funnel_json(life: &sim_life::Life) -> Value {
    let c = life.pred_contacts;
    let inv = if c > 0 { 1.0 / c as f64 } else { 0.0 };
    json!({
        "attempts": life.pred_attempts,
        "contacts": c,
        "penetrations": life.pred_penetrations,
        "bites": life.pred_bites,
        "deaths": life.predation_deaths,
        "contact_mean_bite_power": life.pred_contact_bite_power_sum * inv,
        "contact_mean_thresh": life.pred_contact_thresh_sum * inv,
        "contact_mean_gut": life.pred_contact_gut_sum * inv,
        "contact_mean_neural": life.pred_contact_neural_sum * inv,
        "failed_bite_atp_uj": life.pred_failed_bite_atp_uj,
        "sweep_diag": life.pred_sweep_diag,
    })
}

fn population_genetic_audit(organisms: &[sim_life::Organism], seed: u64) -> Value {
    let mut pig_hist = BTreeMap::<u16, usize>::new();
    let mut pig_sum = 0u64;
    let mut pig_380 = 0usize;
    let mut motile_with_trn_gt005 = Vec::new();
    let mut motile_without_trn = Vec::new();
    let mut node_buckets = BTreeMap::<usize, (usize, usize)>::new();
    let (mut light_pos, mut light_neg, mut light_rc_pos, mut light_rc_neg, mut light_net_pos, mut light_net_neg, mut chem_pos, mut chem_neg, mut both_pos) =
        (0usize, 0, 0, 0, 0, 0, 0, 0, 0);
    let mut trn_loci_hist = BTreeMap::<usize, usize>::new();
    for (i, o) in organisms.iter().enumerate() {
        *pig_hist.entry(o.genome.pigment_nm / 50 * 50).or_default() += 1;
        pig_sum += u64::from(o.genome.pigment_nm);
        if o.genome.pigment_nm == 380 {
            pig_380 += 1;
        }
        let has_trn = o.brain.w_reflex[1].iter().any(|w| f64::from(*w).abs() > 0.05);
        if o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08 && o.expr.neural > 0.02 {
            let l2 = f64::from(o.brain.w_reflex[1][2]);
            let l3 = f64::from(o.brain.w_reflex[1][3]);
            let l_net = l2 + l3;
            let l5 = f64::from(o.brain.w_reflex[1][5]);
            if l2 > 0.05 { light_pos += 1; } else if l2 < -0.05 { light_neg += 1; }
            if l3 > 0.05 { light_rc_pos += 1; } else if l3 < -0.05 { light_rc_neg += 1; }
            if l_net > 0.05 { light_net_pos += 1; } else if l_net < -0.05 { light_net_neg += 1; }
            if l5 > 0.05 { chem_pos += 1; } else if l5 < -0.05 { chem_neg += 1; }
            if l_net > 0.05 && l5 > 0.05 { both_pos += 1; }
            *trn_loci_hist.entry(o.genome.loci.len()).or_default() += 1;
            let e = node_buckets.entry(o.nodes).or_default();
            e.0 += 1;
            if has_trn {
                e.1 += 1;
                motile_with_trn_gt005.push(i);
            } else {
                motile_without_trn.push(i);
            }
        }
    }
    motile_with_trn_gt005.sort_unstable_by_key(|&i| (std::cmp::Reverse(organisms[i].nodes), organisms[i].id));
    motile_with_trn_gt005.truncate(32);
    motile_without_trn.sort_unstable_by_key(|&i| (std::cmp::Reverse(organisms[i].nodes), organisms[i].id));
    motile_without_trn.truncate(32);
    let (diag_with_trn, tel_with_trn) = sim_life::taxis_assay_cohort_opts(
        organisms, 1, &motile_with_trn_gt005, seed, 1.0, 0.05, 1.0, 1.0, sim_life::TaxisTransferMode::CleanTransfer,
    );
    let (diag_with_trn_l, _) = sim_life::taxis_assay_cohort_opts(
        organisms, 1, &motile_with_trn_gt005, seed, 1.0, 0.05, 1.0, 0.0, sim_life::TaxisTransferMode::CleanTransfer,
    );
    let (diag_with_trn_c, _) = sim_life::taxis_assay_cohort_opts(
        organisms, 1, &motile_with_trn_gt005, seed, 1.0, 0.05, 0.0, 1.0, sim_life::TaxisTransferMode::CleanTransfer,
    );
    let (diag_without_trn, tel_without_trn) = sim_life::taxis_assay_cohort_opts(
        organisms,
        1,
        &motile_without_trn,
        seed,
        1.0,
        0.05,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanTransfer,
    );
    let (compat_within_top, compat_cross_trn) = if let Some(&a) = motile_without_trn.first() {
        let same_bindin = motile_with_trn_gt005
            .iter()
            .filter(|&&b| (organisms[a].genome.surface_tags[2] ^ organisms[b].genome.surface_tags[2]).count_ones() <= 7)
            .count();
        let full_compat = motile_with_trn_gt005
            .iter()
            .filter(|&&b| {
                (organisms[a].genome.surface_tags[2] ^ organisms[b].genome.surface_tags[2]).count_ones() <= 7
                    && organisms[a].genome.distance(&organisms[b].genome) < 0.30
            })
            .count();
        let mean_dist = if motile_with_trn_gt005.is_empty() {
            -1.0
        } else {
            motile_with_trn_gt005
                .iter()
                .map(|&b| organisms[a].genome.distance(&organisms[b].genome))
                .sum::<f64>()
                / motile_with_trn_gt005.len() as f64
        };
        (same_bindin, (full_compat, mean_dist))
    } else {
        (0, (0, -1.0))
    };
    json!({
        "mean_pigment_nm": pig_sum as f64 / organisms.len().max(1) as f64,
        "pigment_380_count": pig_380,
        "pigment_50nm_bins": pig_hist,
        "motile_loci_hist": trn_loci_hist,
        "motile_turn_signs": {
            "light_pos": light_pos,
            "light_neg": light_neg,
            "light_rc_pos": light_rc_pos,
            "light_rc_neg": light_rc_neg,
            "light_net_pos": light_net_pos,
            "light_net_neg": light_net_neg,
            "chem_pos": chem_pos,
            "chem_neg": chem_neg,
            "both_pos": both_pos,
        },
        "motile_by_nodes_total_vs_wref1_gt005": node_buckets,
        "motile_with_trn_top32": { "n": motile_with_trn_gt005.len(), "diag": diag_with_trn, "light_only": diag_with_trn_l.taxis_gain, "chem_only": diag_with_trn_c.taxis_gain, "tel": tel_with_trn },
        "motile_without_trn_top32": { "n": motile_without_trn.len(), "diag": diag_without_trn, "tel": tel_without_trn },
        "cross_group_compat_from_top_no_trn": {
            "bindin_ok": compat_within_top,
            "full_compat": compat_cross_trn.0,
            "mean_genome_dist": compat_cross_trn.1,
        },
    })
}

fn diagnose_live_ecology(w0: &World, ticks: u64) -> Value {
    // 2x2 factorial SAME-FOUNDER 4-way causal fork across identical aquatic motile founders:
    // arm 0 = (+chem, +light), arm 1 = (-chem, +light), arm 2 = (+chem, -light), arm 3 = (-chem, -light).
    // Tracks dormant spore encystment/germination and terminal-tick DeathRecord/Spore fixed/ingested totals,
    // plus stratified paired contrasts split by each founder's native signed weights.
    let start_tick = w0.tick;
    let sea0 = w0.geo.sea_level_m(start_tick);
    let (_, cohort_idx) = sim_life::select_taxis_cohort_indices(&w0.life.organisms);
    let cohort_set: std::collections::BTreeSet<u64> =
        cohort_idx.iter().map(|&i| w0.life.organisms[i].id).collect();
    struct FounderInfo {
        id: u64,
        in_cohort: bool,
        mag_c: f32,
        mag_l: f32,
        mag_l_rc: f32,
        native_c: f32,
        native_l: f32,
        native_chem_drive: f32,
    }
    let mut founders = Vec::new();
    let mut terrestrial_excluded_n = 0usize;
    let mut rc_only_light_n = 0usize;
    let mut init_age_sum = 0.0f64;
    let mut init_mass_sum = 0.0f64;
    let mut phase_counts = [0usize; 4];
    for o in &w0.life.organisms {
        let native_c = o.brain.w_reflex[1][5];
        let native_l = o.brain.w_reflex[1][2] + o.brain.w_reflex[1][3];
        let mag_c = native_c.abs();
        let mag_l = o.brain.w_reflex[1][2].abs();
        let mag_l_rc = o.brain.w_reflex[1][3].abs();
        if o.land.is_none()
            && !o.sessile_anchored
            && o.nodes >= 3
            && o.expr.muscle >= 0.08
            && o.expr.neural > 0.02
            && (f64::from(mag_c) > 0.05
                || f64::from(mag_l) > 0.05
                || f64::from(mag_l_rc) > 0.05)
        {
            if w0.geo.elevation_m(o.cell % CELLS, start_tick) >= sea0 {
                terrestrial_excluded_n += 1;
                continue;
            }
            if f64::from(mag_l) <= 0.05 && f64::from(mag_l_rc) > 0.05 {
                rc_only_light_n += 1;
            }
            let age = start_tick.saturating_sub(o.birth_tick);
            init_age_sum += age as f64;
            init_mass_sum += o.biomass as f64;
            phase_counts[(o.id % 4) as usize] += 1;
            founders.push(FounderInfo {
                id: o.id,
                in_cohort: cohort_set.contains(&o.id),
                mag_c,
                mag_l,
                mag_l_rc,
                native_c,
                native_l,
                native_chem_drive: o.brain.w_reflex[0][5],
            });
        }
    }
    let n_founders = founders.len();
    let founder_idx: BTreeMap<u64, usize> =
        founders.iter().enumerate().map(|(i, f)| (f.id, i)).collect();
    let founders_ref = &founders;
    let founder_idx_ref = &founder_idx;

    struct ArmOutcome {
        end_tick: u64,
        world_births_delta: u64,
        observed_new_births_total: u64,
        d_prey_ingested: u64,
        d_bed_detritus_ingested: u64,
        d_pelagic_detritus_ingested: u64,
        samples: usize,
        survivors: usize,
        spores_at_end: usize,
        encystments: usize,
        germinations: usize,
        deaths: usize,
        vent_deaths: usize,
        death_causes: BTreeMap<String, usize>,
        p1_births: usize,
        p2_births: usize,
        sexual_participations: usize,
        clonal_births: usize,
        demog_credit: f64,
        f1_demog_survivors: f64,
        total_fixed_all: u64,
        total_ingested_all: u64,
        cell_pop_sum: f64,
        pred_sum: f64,
        det_cell_sum: f64,
        det_clip_n: usize,
        o2_sum: f64,
        z_sum: f64,
        biomass_sum: f64,
        f_alive_ticks: Vec<f64>,
        f_survived: Vec<f64>,
        f_demog_credit: Vec<f64>,
        f_fixed_delta: Vec<f64>,
        f_ingested_delta: Vec<f64>,
        f_det_mean: Vec<f64>,
        f_o2_mean: Vec<f64>,
        f_z_mean: Vec<f64>,
    }

    let outcomes: Vec<ArmOutcome> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..6usize)
            .map(|arm| {
                sc.spawn(move || -> ArmOutcome {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .stack_size(8 * 1024 * 1024)
                        .build()
                        .expect("diagnose_live_ecology thread pool");
                    pool.install(|| {
                        let mut w = w0.clone();
                        let mut seen_births: std::collections::BTreeSet<u64> =
                            w.life.organisms.iter().map(|o| o.id).collect();
                        let mut alive_set: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
                        let mut spore_set: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
                        let mut prev_fixed = vec![0u64; n_founders];
                        let mut prev_ingested = vec![0u64; n_founders];
                        for o in &mut w.life.organisms {
                            if let Some(&fi) = founder_idx_ref.get(&o.id) {
                                if arm < 4 {
                                    let c_sign = if (arm & 1) == 0 { 1.0f32 } else { -1.0f32 };
                                    let l_sign = if (arm & 2) == 0 { 1.0f32 } else { -1.0f32 };
                                    o.brain.w_reflex[1][5] *= c_sign;
                                    o.brain.w_reflex[1][2] *= l_sign;
                                    o.brain.w_reflex[1][3] *= l_sign;
                                } else if arm == 4 {
                                    o.brain.w_reflex[0][5] = 0.0;
                                } else {
                                    o.brain.w_reflex[0][5] *= -1.0f32;
                                }
                                alive_set.insert(o.id);
                                prev_fixed[fi] = o.fixed;
                                prev_ingested[fi] = o.ingested;
                            }
                        }

                        let mut f_alive_ticks = vec![0usize; n_founders];
                        let mut f_demog_credit = vec![0.0f64; n_founders];
                        let mut f_fixed_delta = vec![0u64; n_founders];
                        let mut f_ingested_delta = vec![0u64; n_founders];
                        let mut f_det_sum = vec![0.0f64; n_founders];
                        let mut f_o2_sum = vec![0.0f64; n_founders];
                        let mut f_z_sum = vec![0.0f64; n_founders];

                        let mut f1_credit = BTreeMap::<u64, f64>::new();
                        let mut p1_births = 0usize;
                        let mut p2_births = 0usize;
                        let mut sexual_participations = 0usize;
                        let mut clonal_births = 0usize;
                        let mut demog_credit = 0.0f64;
                        let mut encystments = 0usize;
                        let mut germinations = 0usize;
                        let mut deaths = 0usize;
                        let mut vent_deaths = 0usize;
                        let mut death_causes = BTreeMap::<String, usize>::new();
                        let mut det_cell_sum = 0.0f64;
                        let mut det_clip_n = 0usize;
                        let mut o2_sum = 0.0f64;
                        let mut pred_sum = 0.0f64;
                        let mut cell_pop_sum = 0.0f64;
                        let mut z_sum = 0.0f64;
                        let mut biomass_sum = 0.0f64;
                        let mut total_fixed_all = 0u64;
                        let mut total_ingested_all = 0u64;
                        let mut samples = 0usize;
                        let mut observed_new_births_total = 0u64;
                        let world_births_before = w.life.births;
                        let prey_ingested_before = w.life.prey_ingested;
                        let bed_det_before = w.life.bed_detritus_ingested;
                        let pel_det_before = w.life.pelagic_detritus_ingested;

                        let mut pred_in_cell = vec![0usize; CELLS];
                        let mut pop_in_cell = vec![0usize; CELLS];

                        for _ in 0..ticks {
                            pred_in_cell.fill(0);
                            pop_in_cell.fill(0);
                            for o in &w.life.organisms {
                                let c = o.cell % CELLS;
                                pop_in_cell[c] += 1;
                                if o.land.is_none()
                                    && o.nodes >= 3
                                    && o.expr.gut >= 0.12
                                    && o.expr.muscle >= 0.08
                                {
                                    pred_in_cell[c] += 1;
                                }
                            }
                            let mut alive_before = BTreeMap::<u64, usize>::new();
                            for o in &w.life.organisms {
                                if alive_set.contains(&o.id) {
                                    let fi = founder_idx_ref[&o.id];
                                    alive_before.insert(o.id, fi);
                                    let c = o.cell % CELLS;
                                    let det = w.life.cell_detritus()[c] as f64;
                                    let o2 = w.ocean_chem.o2()[c] as f64;
                                    f_alive_ticks[fi] += 1;
                                    f_det_sum[fi] += det;
                                    f_o2_sum[fi] += o2;
                                    f_z_sum[fi] += o.position[2];

                                    det_cell_sum += det;
                                    if det >= 80.0 {
                                        det_clip_n += 1;
                                    }
                                    o2_sum += o2;
                                    let is_self_pred = usize::from(
                                        o.land.is_none()
                                            && o.nodes >= 3
                                            && o.expr.gut >= 0.12
                                            && o.expr.muscle >= 0.08,
                                    );
                                    pred_sum += pred_in_cell[c].saturating_sub(is_self_pred) as f64;
                                    cell_pop_sum += pop_in_cell[c] as f64;
                                    z_sum += o.position[2];
                                    biomass_sum += o.biomass as f64;
                                    samples += 1;
                                }
                            }
                            w.step().expect("diagnose_live_ecology world step");
                            let mut after_ids = std::collections::BTreeSet::<u64>::new();
                            let spore_map: BTreeMap<u64, &sim_life::DormantSpore> = if spore_set.is_empty() && alive_before.is_empty() {
                                BTreeMap::new()
                            } else {
                                w.life.spores.iter().filter(|s| founder_idx_ref.contains_key(&s.id)).map(|s| (s.id, s)).collect()
                            };
                            for o in &w.life.organisms {
                                after_ids.insert(o.id);
                                if spore_set.remove(&o.id) {
                                    alive_set.insert(o.id);
                                    germinations += 1;
                                }
                                if alive_set.contains(&o.id) {
                                    let fi = founder_idx_ref[&o.id];
                                    let df = o.fixed.saturating_sub(prev_fixed[fi]);
                                    let di = o.ingested.saturating_sub(prev_ingested[fi]);
                                    prev_fixed[fi] = o.fixed;
                                    prev_ingested[fi] = o.ingested;
                                    f_fixed_delta[fi] += df;
                                    f_ingested_delta[fi] += di;
                                    total_fixed_all += df;
                                    total_ingested_all += di;
                                }
                                if o.birth_tick > start_tick && seen_births.insert(o.id) {
                                    observed_new_births_total += 1;
                                    let f1 = alive_before.get(&o.parent).copied();
                                    let f2 = (o.second_parent != 0)
                                        .then(|| alive_before.get(&o.second_parent).copied())
                                        .flatten();
                                    let mut credit = 0.0f64;
                                    if o.second_parent == 0 {
                                        if let Some(fi) = f1 {
                                            p1_births += 1;
                                            clonal_births += 1;
                                            demog_credit += 1.0;
                                            f_demog_credit[fi] += 1.0;
                                            credit = 1.0;
                                        }
                                    } else {
                                        if let Some(fi) = f1 {
                                            p1_births += 1;
                                            sexual_participations += 1;
                                            demog_credit += 0.5;
                                            f_demog_credit[fi] += 0.5;
                                            credit += 0.5;
                                        }
                                        if let Some(fi) = f2 {
                                            p2_births += 1;
                                            sexual_participations += 1;
                                            demog_credit += 0.5;
                                            f_demog_credit[fi] += 0.5;
                                            credit += 0.5;
                                        }
                                    }
                                    if credit > 0.0 {
                                        f1_credit.insert(o.id, credit);
                                    }
                                }
                            }
                            for (id, fi) in alive_before {
                                if !after_ids.contains(&id) {
                                    alive_set.remove(&id);
                                    if let Some(&sp) = spore_map.get(&id) {
                                        encystments += 1;
                                        spore_set.insert(id);
                                        let df = sp.fixed.saturating_sub(prev_fixed[fi]);
                                        let di = sp.ingested.saturating_sub(prev_ingested[fi]);
                                        prev_fixed[fi] = sp.fixed;
                                        prev_ingested[fi] = sp.ingested;
                                        f_fixed_delta[fi] += df;
                                        f_ingested_delta[fi] += di;
                                        total_fixed_all += df;
                                        total_ingested_all += di;
                                    } else {
                                        deaths += 1;
                                        if let Some(dc) =
                                            w.last_step_deaths.iter().find(|d| d.id == id)
                                        {
                                            let df = dc.fixed.saturating_sub(prev_fixed[fi]);
                                            let di = dc.ingested.saturating_sub(prev_ingested[fi]);
                                            prev_fixed[fi] = dc.fixed;
                                            prev_ingested[fi] = dc.ingested;
                                            f_fixed_delta[fi] += df;
                                            f_ingested_delta[fi] += di;
                                            total_fixed_all += df;
                                            total_ingested_all += di;
                                            *death_causes.entry(format!("{:?}", dc.cause)).or_default() += 1;
                                            if w.geo.site(dc.cell, w.tick).is_some_and(|s| s.vent) {
                                                vent_deaths += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let mut f1_demog_survivors = 0.0f64;
                        for o in &w.life.organisms {
                            if !alive_set.contains(&o.id) {
                                if let Some(&cr) = f1_credit.get(&o.id) {
                                    f1_demog_survivors += cr;
                                }
                            }
                        }
                        let f_survived: Vec<f64> = founders_ref
                            .iter()
                            .map(|f| if alive_set.contains(&f.id) || spore_set.contains(&f.id) { 1.0 } else { 0.0 })
                            .collect();
                        let f_alive_f: Vec<f64> = f_alive_ticks.iter().map(|&v| v as f64).collect();
                        let f_det_mean: Vec<f64> = (0..n_founders)
                            .map(|i| f_det_sum[i] / f_alive_ticks[i].max(1) as f64)
                            .collect();
                        let f_o2_mean: Vec<f64> = (0..n_founders)
                            .map(|i| f_o2_sum[i] / f_alive_ticks[i].max(1) as f64)
                            .collect();
                        let f_z_mean: Vec<f64> = (0..n_founders)
                            .map(|i| f_z_sum[i] / f_alive_ticks[i].max(1) as f64)
                            .collect();

                        ArmOutcome {
                            end_tick: w.tick,
                            world_births_delta: w.life.births.saturating_sub(world_births_before),
                            observed_new_births_total,
                            d_prey_ingested: w.life.prey_ingested.saturating_sub(prey_ingested_before),
                            d_bed_detritus_ingested: w
                                .life
                                .bed_detritus_ingested
                                .saturating_sub(bed_det_before),
                            d_pelagic_detritus_ingested: w
                                .life
                                .pelagic_detritus_ingested
                                .saturating_sub(pel_det_before),
                            samples,
                            survivors: alive_set.len(),
                            spores_at_end: spore_set.len(),
                            encystments,
                            germinations,
                            deaths,
                            vent_deaths,
                            death_causes,
                            p1_births,
                            p2_births,
                            sexual_participations,
                            clonal_births,
                            demog_credit,
                            f1_demog_survivors,
                            total_fixed_all,
                            total_ingested_all,
                            cell_pop_sum,
                            pred_sum,
                            det_cell_sum,
                            det_clip_n,
                            o2_sum,
                            z_sum,
                            biomass_sum,
                            f_alive_ticks: f_alive_f,
                            f_survived,
                            f_demog_credit,
                            f_fixed_delta: f_fixed_delta.iter().map(|&v| v as f64).collect(),
                            f_ingested_delta: f_ingested_delta.iter().map(|&v| v as f64).collect(),
                            f_det_mean,
                            f_o2_mean,
                            f_z_mean,
                        }
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    fn contrast_stats(vals: &[f64]) -> Value {
        let n = vals.len();
        if n == 0 {
            return json!({ "n": 0, "mean": 0.0, "se": 0.0, "n_pos": 0, "n_neg": 0, "n_zero": 0 });
        }
        let mean = vals.iter().sum::<f64>() / n as f64;
        let se = if n >= 2 {
            let var = vals.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1) as f64;
            libm::sqrt(var / n as f64)
        } else {
            0.0
        };
        let (mut pos, mut neg, mut zero) = (0usize, 0usize, 0usize);
        for &v in vals {
            if v > 1e-12 {
                pos += 1;
            } else if v < -1e-12 {
                neg += 1;
            } else {
                zero += 1;
            }
        }
        json!({ "n": n, "mean": mean, "se": se, "n_pos": pos, "n_neg": neg, "n_zero": zero })
    }
    let summarize_metric = |indices: &[usize], extract: &dyn Fn(&ArmOutcome, usize) -> f64| -> Value {
        let mut c_vals = Vec::with_capacity(indices.len());
        let mut l_vals = Vec::with_capacity(indices.len());
        let mut i_vals = Vec::with_capacity(indices.len());
        for &fi in indices {
            let m0 = extract(&outcomes[0], fi);
            let m1 = extract(&outcomes[1], fi);
            let m2 = extract(&outcomes[2], fi);
            let m3 = extract(&outcomes[3], fi);
            c_vals.push(0.5 * ((m0 + m2) - (m1 + m3)));
            l_vals.push(0.5 * ((m0 + m1) - (m2 + m3)));
            i_vals.push(0.5 * ((m0 - m1) - (m2 - m3)));
        }
        json!({
            "chem_main": contrast_stats(&c_vals),
            "light_main": contrast_stats(&l_vals),
            "interaction": contrast_stats(&i_vals),
        })
    };
    let summarize_subset = |indices: &[usize]| -> Value {
        json!({
            "n": indices.len(),
            "alive_ticks": summarize_metric(indices, &|a, fi| a.f_alive_ticks[fi]),
            "survived": summarize_metric(indices, &|a, fi| a.f_survived[fi]),
            "demog_credit": summarize_metric(indices, &|a, fi| a.f_demog_credit[fi]),
            "fixed_delta": summarize_metric(indices, &|a, fi| a.f_fixed_delta[fi]),
            "ingested_delta": summarize_metric(indices, &|a, fi| a.f_ingested_delta[fi]),
            "det_mean": summarize_metric(indices, &|a, fi| a.f_det_mean[fi]),
            "o2_mean": summarize_metric(indices, &|a, fi| a.f_o2_mean[fi]),
            "z_mean": summarize_metric(indices, &|a, fi| a.f_z_mean[fi]),
        })
    };
    let all_idx: Vec<usize> = (0..n_founders).collect();
    let cohort_overlap_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f.in_cohort)
        .map(|(i, _)| i)
        .collect();
    let nonzero_chem_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f64::from(f.mag_c) > 0.05)
        .map(|(i, _)| i)
        .collect();
    let nonzero_light_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f64::from(f.mag_l) > 0.05 || f64::from(f.mag_l_rc) > 0.05)
        .map(|(i, _)| i)
        .collect();
    let native_chem_pos_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f.native_c > 0.05)
        .map(|(i, _)| i)
        .collect();
    let native_chem_neg_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f.native_c < -0.05)
        .map(|(i, _)| i)
        .collect();
    let native_light_pos_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f.native_l > 0.05)
        .map(|(i, _)| i)
        .collect();
    let native_light_neg_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f.native_l < -0.05)
        .map(|(i, _)| i)
        .collect();

    let directional_diff = |indices: &[usize], extract: &dyn Fn(&ArmOutcome, usize) -> f64| -> Value {
        let vals: Vec<f64> = indices
            .iter()
            .map(|&fi| 0.5 * ((extract(&outcomes[0], fi) + extract(&outcomes[2], fi)) - (extract(&outcomes[1], fi) + extract(&outcomes[3], fi))))
            .collect();
        contrast_stats(&vals)
    };

    let labels = [
        "arm0_native_chem_native_light",
        "arm1_rev_chem_native_light",
        "arm2_native_chem_rev_light",
        "arm3_rev_chem_rev_light",
        "arm4_zero_chem_drive",
        "arm5_rev_chem_drive",
    ];
    let nonzero_chem_drive_idx: Vec<usize> = founders
        .iter()
        .enumerate()
        .filter(|(_, f)| f64::from(f.native_chem_drive.abs()) > 0.05)
        .map(|(i, _)| i)
        .collect();
    let chem_drive_pair = |indices: &[usize], arm_idx: usize, extract: &dyn Fn(&ArmOutcome, usize) -> f64| -> Value {
        let vals: Vec<f64> = indices
            .iter()
            .map(|&fi| extract(&outcomes[arm_idx], fi) - extract(&outcomes[0], fi))
            .collect();
        contrast_stats(&vals)
    };
    let summarize_chem_drive_arm = |indices: &[usize], arm_idx: usize| -> Value {
        json!({
            "n": indices.len(),
            "alive_ticks": chem_drive_pair(indices, arm_idx, &|a, fi| a.f_alive_ticks[fi]),
            "survived": chem_drive_pair(indices, arm_idx, &|a, fi| a.f_survived[fi]),
            "demog_credit": chem_drive_pair(indices, arm_idx, &|a, fi| a.f_demog_credit[fi]),
            "fixed_delta": chem_drive_pair(indices, arm_idx, &|a, fi| a.f_fixed_delta[fi]),
            "ingested_delta": chem_drive_pair(indices, arm_idx, &|a, fi| a.f_ingested_delta[fi]),
        })
    };
    let mut arms = serde_json::Map::new();
    let init_mean_age = init_age_sum / n_founders.max(1) as f64;
    let init_mean_bio = init_mass_sum / n_founders.max(1) as f64;
    for u in 0..6 {
        let a = &outcomes[u];
        let s = a.samples.max(1) as f64;
        arms.insert(
            labels[u].to_string(),
            json!({
                "end_tick": a.end_tick,
                "init_n": n_founders,
                "init_mean_age": init_mean_age,
                "init_mean_biomass": init_mean_bio,
                "phase_id_mod4": phase_counts,
                "samples": a.samples,
                "survivors": a.survivors,
                "spores_at_end": a.spores_at_end,
                "encystments": a.encystments,
                "germinations": a.germinations,
                "deaths": a.deaths,
                "vent_deaths": a.vent_deaths,
                "death_causes": a.death_causes,
                "p1_births": a.p1_births,
                "p2_births": a.p2_births,
                "sexual_participations": a.sexual_participations,
                "clonal_births": a.clonal_births,
                "demog_credit_births": a.demog_credit,
                "births_per_1k_samples": 1000.0 * a.demog_credit / s,
                "f1_demog_survivors_at_end": a.f1_demog_survivors,
                "focal_total_fixed": a.total_fixed_all,
                "focal_total_ingested": a.total_ingested_all,
                "fixed_per_1k_samples": 1000.0 * a.total_fixed_all as f64 / s,
                "ingested_per_1k_samples": 1000.0 * a.total_ingested_all as f64 / s,
                "mean_cell_pop": a.cell_pop_sum / s,
                "mean_other_predators": a.pred_sum / s,
                "mean_cell_detritus": a.det_cell_sum / s,
                "frac_detritus_ge80": a.det_clip_n as f64 / s,
                "mean_cell_o2": a.o2_sum / s,
                "mean_z_m": a.z_sum / s,
                "mean_biomass": a.biomass_sum / s,
                "world_births_delta": a.world_births_delta,
                "observed_new_births_total": a.observed_new_births_total,
                "world_d_prey_ingested": a.d_prey_ingested,
                "world_d_bed_detritus_ingested": a.d_bed_detritus_ingested,
                "world_d_pelagic_detritus_ingested": a.d_pelagic_detritus_ingested,
                "d_prey_ingested": a.d_prey_ingested,
                "d_bed_detritus_ingested": a.d_bed_detritus_ingested,
                "d_pelagic_detritus_ingested": a.d_pelagic_detritus_ingested,
            }),
        );
    }
    json!({
        "design": "same_founder_6arm_turn_2x2_plus_chem_drive",
        "start_tick": start_tick,
        "ticks_simulated": ticks,
        "end_tick": outcomes[0].end_tick,
        "baseline": {
            "init_n": n_founders,
            "init_mean_age": init_mean_age,
            "init_mean_biomass": init_mean_bio,
            "cohort_overlap_n": cohort_overlap_idx.len(),
            "nonzero_chem_n": nonzero_chem_idx.len(),
            "nonzero_light_n": nonzero_light_idx.len(),
            "nonzero_chem_drive_n": nonzero_chem_drive_idx.len(),
            "native_chem_pos_n": native_chem_pos_idx.len(),
            "native_chem_neg_n": native_chem_neg_idx.len(),
            "native_light_pos_n": native_light_pos_idx.len(),
            "native_light_neg_n": native_light_neg_idx.len(),
            "rc_only_light_n": rc_only_light_n,
            "terrestrial_excluded_n": terrestrial_excluded_n,
        },
        "paired_contrasts": {
            "all_founders": summarize_subset(&all_idx),
            "cohort_overlap": summarize_subset(&cohort_overlap_idx),
            "nonzero_chem": summarize_subset(&nonzero_chem_idx),
            "nonzero_light": summarize_subset(&nonzero_light_idx),
            "native_chem_pos": summarize_subset(&native_chem_pos_idx),
            "native_chem_neg": summarize_subset(&native_chem_neg_idx),
            "native_light_pos": summarize_subset(&native_light_pos_idx),
            "native_light_neg": summarize_subset(&native_light_neg_idx),
            "chem_directional_pos_minus_neg_summary": {
                "pos_signed_founders_ingested": directional_diff(&native_chem_pos_idx, &|a, fi| a.f_ingested_delta[fi]),
                "neg_signed_founders_ingested": directional_diff(&native_chem_neg_idx, &|a, fi| a.f_ingested_delta[fi]),
                "pos_signed_founders_demog": directional_diff(&native_chem_pos_idx, &|a, fi| a.f_demog_credit[fi]),
                "neg_signed_founders_demog": directional_diff(&native_chem_neg_idx, &|a, fi| a.f_demog_credit[fi]),
            },
        },
        "chem_drive_contrasts": {
            "zero_minus_native": {
                "all_founders": summarize_chem_drive_arm(&all_idx, 4),
                "cohort_overlap": summarize_chem_drive_arm(&cohort_overlap_idx, 4),
                "nonzero_chem_drive": summarize_chem_drive_arm(&nonzero_chem_drive_idx, 4),
            },
            "rev_minus_native": {
                "all_founders": summarize_chem_drive_arm(&all_idx, 5),
                "cohort_overlap": summarize_chem_drive_arm(&cohort_overlap_idx, 5),
                "nonzero_chem_drive": summarize_chem_drive_arm(&nonzero_chem_drive_idx, 5),
            },
        },
        "arms": arms,
    })
}

fn dissect_step1q(w0: &World) -> Value {
    dissect_step1q_opts(w0, false, true)
}

fn dissect_step1q_opts(w0: &World, exp4_only: bool, include_vf: bool) -> Value {
    dissect_step1q_probe(w0, exp4_only, include_vf, None, 4000, !exp4_only)
}

fn dissect_step1q_probe(
    w0: &World,
    exp4_only: bool,
    include_vf: bool,
    hijack_cap: Option<f64>,
    exp4_steps: u64,
    include_trunc: bool,
) -> Value {
    let seed = w0.seed;
    let orgs = &w0.life.organisms;
    let (tier, cohort_idx) = sim_life::select_taxis_cohort_indices(orgs);

    // Experiment 1: 2x2 independent predictor vs policy plasticity on the taxis cohort.
    let exp1 = if !exp4_only {
        let eval_2x2 = |pred_eta: f64, policy_eta: f64| {
            let (d, t) = sim_life::taxis_assay_cohort_split_eta(
                orgs,
                tier,
                &cohort_idx,
                seed,
                1.0,
                pred_eta,
                policy_eta,
                1.0,
                1.0,
                sim_life::TaxisTransferMode::CleanTransfer,
            );
            (d, t)
        };
        let (d00, t00) = eval_2x2(0.0, 0.0);
        let (d10, t10) = eval_2x2(0.05, 0.0);
        let (d01, t01) = eval_2x2(0.0, 0.05);
        let (d11, t11) = eval_2x2(0.05, 0.05);
        json!({
            "tier": tier,
            "cohort_n": cohort_idx.len(),
            "arm_00_pred0_policy0": { "diag": d00, "tel": t00 },
            "arm_10_pred05_policy0": { "diag": d10, "tel": t10 },
            "arm_01_pred0_policy05": { "diag": d01, "tel": t01 },
            "arm_11_pred05_policy05": { "diag": d11, "tel": t11 },
            "contrasts_taxis_gain": {
                "pred_main": 0.5 * ((d10.taxis_gain + d11.taxis_gain) - (d00.taxis_gain + d01.taxis_gain)),
                "policy_main": 0.5 * ((d01.taxis_gain + d11.taxis_gain) - (d00.taxis_gain + d10.taxis_gain)),
                "interaction": 0.5 * ((d11.taxis_gain - d10.taxis_gain) - (d01.taxis_gain - d00.taxis_gain)),
            },
            "contrasts_v_ratio": {
                "pred_main": 0.5 * ((d10.v_ratio + d11.v_ratio) - (d00.v_ratio + d01.v_ratio)),
                "policy_main": 0.5 * ((d01.v_ratio + d11.v_ratio) - (d00.v_ratio + d10.v_ratio)),
            },
        })
    } else {
        Value::Null
    };

    // Experiment 2a: Full live water-column depth/density/contact/expression census.
    let sea = w0.geo.sea_level_m(w0.tick);
    let exp2 = if !exp4_only {
    struct CensusAcc {
        depths: Vec<f64>,
        near_surf_2cm: usize,
        near_bed_25cm: usize,
        pos_buoyant: usize,
        neg_buoyant: usize,
        rho_sum: f64,
        contact_sum: f64,
        photo_sum: f64,
        gut_sum: f64,
        chemo_sum: f64,
        muscle_sum: f64,
        neural_sum: f64,
        act_sum: [f64; 4],
    }
    impl CensusAcc {
        fn new() -> Self {
            Self {
                depths: Vec::new(),
                near_surf_2cm: 0,
                near_bed_25cm: 0,
                pos_buoyant: 0,
                neg_buoyant: 0,
                rho_sum: 0.0,
                contact_sum: 0.0,
                photo_sum: 0.0,
                gut_sum: 0.0,
                chemo_sum: 0.0,
                muscle_sum: 0.0,
                neural_sum: 0.0,
                act_sum: [0.0; 4],
            }
        }
        fn push(&mut self, o: &sim_life::Organism, depth_frac: f64, sea_d: f64, bed_h: f64) {
            self.depths.push(depth_frac);
            if sea_d <= 0.02 {
                self.near_surf_2cm += 1;
            }
            if bed_h < 0.25 {
                self.near_bed_25cm += 1;
            }
            let (rho, _) = o.live_density_and_radius_m();
            if rho < 1025.0 {
                self.pos_buoyant += 1;
            } else if rho > 1025.0 {
                self.neg_buoyant += 1;
            }
            self.rho_sum += rho;
            self.contact_sum += o.contact_force;
            self.photo_sum += o.expr.photo;
            self.gut_sum += o.expr.gut;
            self.chemo_sum += o.expr.chemo;
            self.muscle_sum += o.expr.muscle;
            self.neural_sum += o.expr.neural;
            for d in 0..4 {
                self.act_sum[d] += o.action_vec[d];
            }
        }
        fn summarize(&mut self) -> Value {
            let n = self.depths.len();
            if n == 0 {
                return json!({ "n": 0 });
            }
            self.depths.sort_by(|a, b| a.total_cmp(b));
            let pct = |q: f64| self.depths[((self.depths.len() - 1) as f64 * q).round() as usize];
            let nf = n as f64;
            json!({
                "n": n,
                "depth_frac_p10": pct(0.10),
                "depth_frac_p50": pct(0.50),
                "depth_frac_p90": pct(0.90),
                "frac_within_2cm_surface": self.near_surf_2cm as f64 / nf,
                "frac_within_25cm_bed": self.near_bed_25cm as f64 / nf,
                "frac_pos_buoyant": self.pos_buoyant as f64 / nf,
                "frac_neg_buoyant": self.neg_buoyant as f64 / nf,
                "mean_density_kg_m3": self.rho_sum / nf,
                "mean_contact_force_n": self.contact_sum / nf,
                "mean_photo": self.photo_sum / nf,
                "mean_gut": self.gut_sum / nf,
                "mean_chemo": self.chemo_sum / nf,
                "mean_muscle": self.muscle_sum / nf,
                "mean_neural": self.neural_sum / nf,
                "mean_action_vec": [
                    self.act_sum[0] / nf,
                    self.act_sum[1] / nf,
                    self.act_sum[2] / nf,
                    self.act_sum[3] / nf,
                ],
            })
        }
    }
    let mut c_all = CensusAcc::new();
    let mut c_mot = CensusAcc::new();
    let mut c_pho = CensusAcc::new();
    let mut c_het = CensusAcc::new();
    let mut c_fhet = CensusAcc::new();
    for o in orgs {
        if o.land.is_some() || o.biomass <= 0 {
            continue;
        }
        let elev = w0.geo.elevation_m(o.cell % CELLS, w0.tick);
        if elev >= sea {
            continue;
        }
        let col_d = (sea - elev).max(1e-6);
        let sea_d = (sea - o.position[2]).max(0.0);
        let bed_h = (o.position[2] - elev).max(0.0);
        let depth_frac = (sea_d / col_d).clamp(0.0, 1.0);
        c_all.push(o, depth_frac, sea_d, bed_h);
        if o.nodes >= 3 && o.expr.muscle >= 0.08 && !o.sessile_anchored {
            c_mot.push(o, depth_frac, sea_d, bed_h);
        }
        if o.expr.photo > o.expr.gut + o.expr.chemo {
            c_pho.push(o, depth_frac, sea_d, bed_h);
        }
        if o.expr.gut > o.expr.photo && o.expr.gut >= 0.12 {
            c_het.push(o, depth_frac, sea_d, bed_h);
        }
        if o.ingested > o.fixed {
            c_fhet.push(o, depth_frac, sea_d, bed_h);
        }
    }

    // Experiment 2b: 256-tick 3D water-column physics replay (native_brain vs forced_straight_thrust vs zero_actuation).
    let replay_arm = |arm_mode: usize| -> Value {
        let step_env = sim_life::mechanics::StepEnv {
            water: sim_life::mechanics::MediumProps::water(),
            air: sim_life::mechanics::MediumProps::air(0.6),
            sea_level_m: 0.0,
            ground_z_m: -4.0,
            ground_mu: 0.0,
            gravity_ms2: 9.81,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let mut n_tested = 0usize;
        let (mut z_end_sum, mut z_min_sum, mut z_max_sum) = (0.0, 0.0, 0.0);
        let (mut bed_hits, mut surf_traps) = (0usize, 0usize);
        let (mut spd_sum, mut turn_abs_sum, mut paid_atp_sum) = (0.0, 0.0, 0.0);
        for &idx in &cohort_idx {
            let o = &orgs[idx];
            let n_act = o.nodes.min(o.graph.nodes.len()).min(sim_life::development::MAX_NODES);
            if n_act < 2 {
                continue;
            }
            n_tested += 1;
            let pitched = sim_life::mechanics::rest_body_axis(&o.graph, n_act)[2].abs() > 0.5;
            let mut body = sim_life::mechanics::Mechanics::default();
            body.swim_pitched = pitched;
            for _ in 0..n_act {
                body.append_with_yaw(&o.graph, [0.0; 3], 0.0);
            }
            let fwd = body.cached_rest_forward_angle(&o.graph);
            body.rotate_about_center_z(o.heading_rad - fwd);
            let mc0 = body.center();
            body.translate([-mc0[0], -mc0[1], -2.0 - mc0[2]]);
            let mut brain = o.brain.forebrain.clone();
            brain.set_action_vec(o.action_vec);
            let mut cpg = o.cpg.clone();
            let neural_rec = libm::tanh(16.0 * o.expr.neural.max(0.0));
            let muscle_gain = libm::tanh(10.0 * o.expr.muscle.max(0.0));
            let mut prev_act = brain.action_vec();
            let mut z_min = -2.0f64;
            let mut z_max = -2.0f64;
            let mut org_spd = 0.0;
            let mut org_turn = 0.0;
            let mut replay_atp_uj = o.atp_uj.max(0);
            let mut replay_biomass = o.biomass;
            let min_bio = n_act as i64 * sim_life::NODE_MASS;
            let mut paid_atp_org = 0i64;
            for t in 0..256usize {
                if arm_mode == 0
                    && t % 16 == 0
                    && replay_atp_uj < 2 * sim_life::MAINTENANCE_UJ
                    && replay_biomass > min_bio
                {
                    replay_biomass -= 1;
                    replay_atp_uj += sim_life::RESPIRATORY_YIELD_UJ;
                }
                let c_now = body.center();
                let z = c_now[2];
                let d_surf = (0.0 - z).max(0.0);
                let par_z = 1.0 * libm::exp(-sim_life::K_PAR_DEPTH * d_surf);
                let h_bed = (z + 4.0).max(0.0);
                let det_z = sim_life::detritus_bed_plume_wet(z, -4.0, 0.0);
                let mut s = protocol::LocalSensoryInput::default();
                s.photons = [par_z, par_z * 0.9, par_z * 0.8, par_z * 0.6, par_z * 0.3];
                s.eye_hexels = [par_z as f32; 16];
                s.chemicals[0] = par_z * o.expr.photo;
                s.chemicals[1] = 0.5 * det_z;
                s.temperature_k = 291.0;
                s.reserves = (o.brain.last_sense.reserves).clamp(0.05, 0.98);
                s.damage = o.damage;
                let (drive_raw, turn_raw) = match arm_mode {
                    0 => {
                        if o.expr.neural > 1e-4 {
                            brain.observe_full(
                                &s,
                                prev_act,
                                0.05,
                                o.expr.neural,
                                o.genome.plan_horizon,
                                sim_life::mechanics::DT,
                            );
                        }
                        prev_act = brain.action_vec();
                        (prev_act[0] * neural_rec, prev_act[1] * neural_rec)
                    }
                    1 => (0.85 * neural_rec.max(0.5), 0.0),
                    _ => (0.0, 0.0),
                };
                org_turn += turn_raw.abs();
                cpg.step_intero(drive_raw, turn_raw, s.reserves, sim_life::mechanics::DT);
                let funded = if arm_mode == 0 {
                    let f = sim_life::compute_funded_actuation_with_turn(
                        cpg.amplitude,
                        muscle_gain,
                        cpg.turn,
                        n_act,
                        replay_atp_uj,
                    );
                    replay_atp_uj -= f.paid_uj;
                    paid_atp_org += f.paid_uj;
                    f
                } else {
                    sim_life::compute_funded_actuation_with_turn(
                        cpg.amplitude,
                        muscle_gain,
                        cpg.turn,
                        n_act,
                        i64::MAX,
                    )
                };
                let (delta, _yaw, _fwd, z_lo, z_hi) = body.step_3d_driven_cpg_bounds(
                    &o.graph,
                    &cpg.outputs,
                    funded.act_scale,
                    funded.turn_bias,
                    &step_env,
                );
                if z_hi - z_lo < 4.0 {
                    if z_lo < -4.0 {
                        body.translate([0.0, 0.0, -4.0 - z_lo]);
                    } else if z_hi > 0.0 {
                        body.translate([0.0, 0.0, 0.0 - z_hi]);
                    }
                } else if z_lo < -4.0 {
                    body.translate([0.0, 0.0, -4.0 - z_lo]);
                }
                let mc = body.center();
                z_min = z_min.min(mc[2]);
                z_max = z_max.max(mc[2]);
                org_spd += libm::sqrt(delta[0] * delta[0] + delta[1] * delta[1]) / sim_life::mechanics::DT;
                let _ = (t, h_bed);
            }
            let z_end = body.center()[2];
            z_end_sum += z_end;
            z_min_sum += z_min;
            z_max_sum += z_max;
            if z_end <= -3.75 {
                bed_hits += 1;
            }
            if z_end >= -0.05 {
                surf_traps += 1;
            }
            spd_sum += org_spd / 256.0;
            turn_abs_sum += org_turn / 256.0;
            paid_atp_sum += paid_atp_org as f64;
        }
        let nf = n_tested.max(1) as f64;
        json!({
            "n_tested": n_tested,
            "funded_atp": arm_mode == 0,
            "mean_paid_atp_uj": paid_atp_sum / nf,
            "mean_z_end": z_end_sum / nf,
            "mean_z_min": z_min_sum / nf,
            "mean_z_max": z_max_sum / nf,
            "frac_reached_bed": bed_hits as f64 / nf,
            "frac_surface_trapped": surf_traps as f64 / nf,
            "mean_speed_ms": spd_sum / nf,
            "mean_abs_turn_cmd": turn_abs_sum / nf,
        })
    };
        json!({
            "live_census": {
                "all_wet": c_all.summarize(),
                "motile_ge3_mus08": c_mot.summarize(),
                "photo_dom": c_pho.summarize(),
                "hetero_dom": c_het.summarize(),
                "func_het": c_fhet.summarize(),
            },
            "water_column_replay_256t": {
                "native_brain": replay_arm(0),
                "forced_straight_thrust": replay_arm(1),
                "zero_actuation": replay_arm(2),
            },
        })
    } else {
        Value::Null
    };

    // Clean empty-world pathogen & microbiome reset used strictly by `exp4_first_passage_probe`
    // (`w_iso` has zero living organisms/spores and zero aggregates).
    let clear_all_patho_for_isolated_probe = |w: &mut World| {
        let total_particles = w.ledger.amount(Pool::Particles, Species::Organic);
        if total_particles > 0 {
            w.ledger
                .transfer(Pool::Particles, Pool::Crust, Species::Organic, total_particles)
                .expect("clear patho particles for isolated probe");
        }
        w.patho = sim_patho::PathoWorld::new(CELLS);
        w.last_registered_host_id = u64::MAX;
        assert_eq!(w.ledger.amount(Pool::Particles, Species::Organic), 0);
        assert_eq!(w.patho.particle_total(), 0);
    };

    // Matched virus-free sequestration for live-ecosystem forks (`exp3` and `exp4`):
    // sequesters extracellular & intracellular viral mass only (`Pool::Particles -> Pool::Crust`)
    // while preserving commensal microbiomes, host immune memory (`mem_cd8`/`mem_antibodies`),
    // and basal immune upkeep, with `excision_enabled = false`.
    let sequester_viruses_matched = |w: &mut World| {
        w.patho
            .sequester_viruses_only(&mut w.ledger)
            .expect("sequester viruses only");
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DissectPathoMode {
        EndemicTruncatingSalvage,
        EndemicRemainderSalvage,
        MatchedVirusFree,
    }

    impl DissectPathoMode {
        fn label(self) -> &'static str {
            match self {
                Self::EndemicTruncatingSalvage => "endemic_truncating_salvage",
                Self::EndemicRemainderSalvage => "endemic_remainder_salvage",
                Self::MatchedVirusFree => "matched_virus_free",
            }
        }

        fn apply(self, w: &mut World, seq: &dyn Fn(&mut World)) {
            match self {
                Self::EndemicTruncatingSalvage => {
                    w.patho.legacy_truncating_salvage = true;
                }
                Self::EndemicRemainderSalvage => {
                    w.patho.legacy_truncating_salvage = false;
                }
                Self::MatchedVirusFree => {
                    w.patho.legacy_truncating_salvage = false;
                    seq(w);
                }
            }
        }
    }

    // Experiment 3: Dark-bed heterotroph invasion assay (4,000 ticks on funded & audited checkpoint forks),
    // evaluated across 3 paired pathogen modes (endemic truncating salvage, endemic remainder salvage,
    // and matched virus-free sequestration) using the exact 5-node heterotroph swimmer body (`target_nodes = 5`).
    let mut shelf_det: Vec<(usize, i64, f64)> = (0..CELLS)
        .filter_map(|c| {
            let elev = w0.geo.elevation_m(c, w0.tick);
            let bd = w0.life.bed_detritus(c);
            if elev < sea - 0.5 && elev > -8.0 && bd >= 60 {
                Some((c, bd, elev))
            } else {
                None
            }
        })
        .collect();
    shelf_det.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    shelf_det.truncate(8);

    let exp3 = if !exp4_only {
        let make_static_het_genome = || -> protocol::Genome {
        let mut g = sim_life::development::basal(false);
        g.loci[0].weights = [-24000, -24000, 28000, -18000, -18000, 6000, -3200, -4000];
        g.loci[1].weights[4] = 2000;
        g
    };
    let make_motile_het_genome = |chem_pos_sign: bool| -> protocol::Genome {
        let mut g = sim_life::development::anguilliform_swimmer_fixture();
        g.loci.retain(|l| l.innovation < 2);
        g.loci[0].weights[0] = -24000;
        g.loci[0].weights[1] = -24000;
        g.loci[0].weights[2] = 28000;
        g.loci[0].weights[3] = 20000;
        g.loci[0].weights[4] = 12000;
        g.loci[0].weights[6] = 1800;
        g.loci[1].weights[4] = -6000;
        let mut cis_drv = [[0i16; 8]; 2];
        cis_drv[0][0] = 24000;
        g.loci.push(protocol::GeneLocus {
            innovation: 2,
            weights: [0; 8],
            neural_cis: cis_drv,
            neural_flip_mask: 0,
        });
        let mut cis_chem = [[0i16; 8]; 2];
        cis_chem[0][5] = 24000;
        g.loci.push(protocol::GeneLocus {
            innovation: if chem_pos_sign { 18 } else { 18 | (1 << 26) },
            weights: [0; 8],
            neural_cis: cis_chem,
            neural_flip_mask: 0,
        });
        g
    };

    let run_invasion_arm = |arm_kind: usize, mode: DissectPathoMode| -> Value {
        let mut w = w0.clone();
        mode.apply(&mut w, &sequester_viruses_matched);
        w.life.track_ecology_ledger = true;
        w.patho_clade_log = Some(BTreeMap::new());
        let mut founder_ids = std::collections::BTreeSet::<u64>::new();
        let mut clade_ids = std::collections::BTreeSet::<u64>::new();
        let mut meta_acc: BTreeMap<u64, (u64, u64, u64, u64)> = BTreeMap::new();
        let mut seeded_count = 0usize;
        let mass_per = 32i64;
        if arm_kind > 0 && !shelf_det.is_empty() {
            let g_template = match arm_kind {
                1 => make_static_het_genome(),
                2 => make_motile_het_genome(true),
                _ => make_motile_het_genome(false),
            };
            let target_nodes = if arm_kind == 1 { 1 } else { 5 };
            for &(c, _, elev) in &shelf_det {
                for rep in 0..2 {
                    if w.life.organisms.len() >= protocol::FREE_CAP || w.life.bed_detritus(c) < mass_per {
                        break;
                    }
                    let offset = if rep == 0 { -0.25 } else { 0.25 };
                    if let Ok(id) = w.life.inject_detrital_founder(
                        &mut w.ledger,
                        w.tick,
                        c,
                        [offset, 0.0, elev + 0.02],
                        g_template.clone(),
                        target_nodes,
                        mass_per,
                    ) {
                        founder_ids.insert(id);
                        clade_ids.insert(id);
                        meta_acc.insert(id, (0, 0, 0, 0));
                        seeded_count += 1;
                    }
                }
            }
        }
        let init_audit_ok = w.audit().is_ok();
        let mut audit_all_ok = init_audit_ok;
        let bed_ing0 = w.life.bed_detritus_ingested;
        let pel_ing0 = w.life.pelagic_detritus_ingested;
        let ing0 = w.life.ingested;
        let mut total_ingested_clade = 0u64;
        let mut total_oxidized_clade = 0u64;
        let mut total_fermented_clade = 0u64;
        let mut total_fixed_clade = 0u64;
        let mut clade_bite_loss_umol = 0i64;
        let mut clade_external_mate_inflow_umol = 0i64;
        let mut death_causes: BTreeMap<String, usize> = BTreeMap::new();
        let mut death_count = 0usize;
        let mut death_biomass_sum = 0i64;
        let mut cross_clade_hybrid_births = 0usize;
        let mut ticks_completed = 0u64;
        let mut snapshots = Vec::new();
        for step_k in 1..=4000u64 {
            if w.step().is_err() {
                audit_all_ok = false;
                break;
            }
            ticks_completed = step_k;
            for &(oid, loss) in &w.life.last_step_external_losses {
                if clade_ids.contains(&oid) {
                    clade_bite_loss_umol += loss;
                }
            }
            for ev in &w.life.last_step_births {
                let p1_in = clade_ids.contains(&ev.parent_a);
                let p2_in = ev.parent_b != 0 && clade_ids.contains(&ev.parent_b);
                if p1_in || p2_in {
                    if ev.parent_b != 0 && (p1_in ^ p2_in) {
                        cross_clade_hybrid_births += 1;
                        clade_external_mate_inflow_umol += if p1_in { ev.mass_b } else { ev.mass_a };
                    }
                    clade_ids.insert(ev.child_id);
                    meta_acc.entry(ev.child_id).or_insert((0, 0, 0, 0));
                }
            }
            for o in &w.life.organisms {
                let p1_in = clade_ids.contains(&o.parent);
                let p2_in = o.second_parent != 0 && clade_ids.contains(&o.second_parent);
                if clade_ids.contains(&o.id) || p1_in || p2_in {
                    clade_ids.insert(o.id);
                    let entry = meta_acc.entry(o.id).or_insert((0, 0, 0, 0));
                    let di = if o.ingested >= entry.0 { o.ingested - entry.0 } else { o.ingested };
                    let dox = if o.oxidized >= entry.1 { o.oxidized - entry.1 } else { o.oxidized };
                    let df = if o.fermented >= entry.2 { o.fermented - entry.2 } else { o.fermented };
                    let dfx = if o.fixed >= entry.3 { o.fixed - entry.3 } else { o.fixed };
                    total_ingested_clade += di;
                    total_oxidized_clade += dox;
                    total_fermented_clade += df;
                    total_fixed_clade += dfx;
                    *entry = (o.ingested, o.oxidized, o.fermented, o.fixed);
                }
            }
            for sp in &w.life.spores {
                if clade_ids.contains(&sp.id) || clade_ids.contains(&sp.parent) {
                    clade_ids.insert(sp.id);
                    let entry = meta_acc.entry(sp.id).or_insert((0, 0, 0, 0));
                    if sp.ingested > entry.0 {
                        total_ingested_clade += sp.ingested - entry.0;
                        entry.0 = sp.ingested;
                    }
                    if sp.oxidized > entry.1 {
                        total_oxidized_clade += sp.oxidized - entry.1;
                        entry.1 = sp.oxidized;
                    }
                    if sp.fermented > entry.2 {
                        total_fermented_clade += sp.fermented - entry.2;
                        entry.2 = sp.fermented;
                    }
                    if sp.fixed > entry.3 {
                        total_fixed_clade += sp.fixed - entry.3;
                        entry.3 = sp.fixed;
                    }
                }
            }
            for dr in &w.last_step_deaths {
                if clade_ids.contains(&dr.id) {
                    *death_causes.entry(format!("{:?}", dr.cause)).or_insert(0usize) += 1;
                    death_count += 1;
                    death_biomass_sum += dr.biomass;
                    let entry = meta_acc.entry(dr.id).or_insert((0, 0, 0, 0));
                    if dr.ingested > entry.0 {
                        total_ingested_clade += dr.ingested - entry.0;
                        entry.0 = dr.ingested;
                    }
                    if dr.oxidized > entry.1 {
                        total_oxidized_clade += dr.oxidized - entry.1;
                        entry.1 = dr.oxidized;
                    }
                    if dr.fermented > entry.2 {
                        total_fermented_clade += dr.fermented - entry.2;
                        entry.2 = dr.fermented;
                    }
                    if dr.fixed > entry.3 {
                        total_fixed_clade += dr.fixed - entry.3;
                        entry.3 = dr.fixed;
                    }
                }
            }
            if step_k % 500 == 0 {
                if w.audit().is_err() {
                    audit_all_ok = false;
                }
                if matches!(step_k, 500 | 1000 | 2000 | 4000) {
                    let mut clade_alive = 0usize;
                    let mut clade_ing = 0u64;
                    let mut clade_fix = 0u64;
                    for o in &w.life.organisms {
                        if clade_ids.contains(&o.id) {
                            clade_alive += 1;
                            clade_ing += o.ingested;
                            clade_fix += o.fixed;
                        }
                    }
                    let m = w.life.metrics();
                    snapshots.push(json!({
                        "elapsed_ticks": step_k,
                        "world_tick": w.tick,
                        "population": m.population,
                        "heterotroph_count": m.heterotroph_count,
                        "autotroph_count": m.autotroph_count,
                        "clade_alive": clade_alive,
                        "clade_live_ingested": clade_ing,
                        "clade_live_fixed": clade_fix,
                        "d_ingested": w.life.ingested.saturating_sub(ing0),
                        "d_bed_detritus_ingested": w.life.bed_detritus_ingested.saturating_sub(bed_ing0),
                        "d_pelagic_detritus_ingested": w.life.pelagic_detritus_ingested.saturating_sub(pel_ing0),
                        "audit_ok": audit_all_ok,
                    }));
                }
            }
        }
        let mut clade_alive = 0usize;
        let mut clade_living_founders = 0usize;
        let mut live_clade_biomass = 0i64;
        for o in &w.life.organisms {
            if clade_ids.contains(&o.id) {
                clade_alive += 1;
                if founder_ids.contains(&o.id) {
                    clade_living_founders += 1;
                }
                live_clade_biomass += o.biomass;
            }
        }
        let clade_living_descendants = clade_alive.saturating_sub(clade_living_founders);
        let mut clade_spores = 0usize;
        let mut spore_clade_biomass = 0i64;
        for sp in &w.life.spores {
            if clade_ids.contains(&sp.id) || clade_ids.contains(&sp.parent) {
                clade_spores += 1;
                spore_clade_biomass += sp.biomass;
            }
        }
        let clade_patho_stats = w
            .patho_clade_log
            .as_ref()
            .map(|log| {
                let mut acc = sim_world::HostPathoCladeStats::default();
                for id in &clade_ids {
                    if let Some(st) = log.get(id) {
                        acc.excised_umol += st.excised_umol;
                        acc.hijacked_umol += st.hijacked_umol;
                        acc.cleared_umol += st.cleared_umol;
                        acc.salvaged_umol += st.salvaged_umol;
                        acc.autoimmune_loss_umol += st.autoimmune_loss_umol;
                        acc.rupture_loss_umol += st.rupture_loss_umol;
                        acc.replication_atp_uj += st.replication_atp_uj;
                        acc.immune_atp_uj += st.immune_atp_uj;
                        acc.atp_uj += st.atp_uj;
                        acc.lysis_damage += st.lysis_damage;
                        acc.autoimmune_damage += st.autoimmune_damage;
                    }
                }
                acc
            })
            .unwrap_or_default();
        let expected_founders = if arm_kind == 0 { 0usize } else { 2 * shelf_det.len() };
        let seeded_biomass = (seeded_count as i64) * mass_per;
        let clade_inflows = seeded_biomass
            + total_fixed_clade as i64
            + total_ingested_clade as i64
            + clade_patho_stats.salvaged_umol
            + clade_external_mate_inflow_umol;
        let clade_outflows = live_clade_biomass
            + spore_clade_biomass
            + death_biomass_sum
            + total_oxidized_clade as i64
            + 2 * total_fermented_clade as i64
            + clade_bite_loss_umol
            + clade_patho_stats.excised_umol
            + clade_patho_stats.hijacked_umol
            + clade_patho_stats.rupture_loss_umol
            + clade_patho_stats.autoimmune_loss_umol;
        let organic_budget_residual = clade_inflows - clade_outflows;
        let clade_total_ever = clade_ids.len();
        let mut obj = match json!({
            "patho_mode": mode.label(),
            "virus_free": mode == DissectPathoMode::MatchedVirusFree,
            "ticks_completed": ticks_completed,
            "expected_founders": expected_founders,
            "seeded": seeded_count,
            "seeded_biomass": seeded_biomass,
            "init_audit_ok": init_audit_ok,
            "audit_all_ok": audit_all_ok,
            "clade_total_ever": clade_total_ever,
            "descendants_ever": clade_total_ever.saturating_sub(seeded_count),
            "clade_alive": clade_alive,
            "clade_living_founders": clade_living_founders,
            "clade_living_descendants": clade_living_descendants,
            "clade_spores": clade_spores,
            "live_clade_biomass": live_clade_biomass,
            "spore_clade_biomass": spore_clade_biomass,
            "death_count": death_count,
            "death_causes": death_causes,
            "death_biomass_sum": death_biomass_sum,
            "cross_clade_hybrid_births": cross_clade_hybrid_births,
            "clade_bite_loss_umol": clade_bite_loss_umol,
            "clade_external_mate_inflow_umol": clade_external_mate_inflow_umol,
            "total_ingested_clade": total_ingested_clade,
            "total_fixed_clade": total_fixed_clade,
            "total_oxidized_clade": total_oxidized_clade,
            "total_fermented_clade": total_fermented_clade,
        }) {
            Value::Object(m) => m,
            _ => unreachable!(),
        };
        obj.insert("clade_viral_cleared_umol".to_string(), json!(clade_patho_stats.cleared_umol));
        obj.insert("clade_viral_salvaged_umol".to_string(), json!(clade_patho_stats.salvaged_umol));
        obj.insert("clade_viral_hijacked_umol".to_string(), json!(clade_patho_stats.hijacked_umol));
        obj.insert("clade_viral_rupture_loss_umol".to_string(), json!(clade_patho_stats.rupture_loss_umol));
        obj.insert("clade_viral_autoimmune_loss_umol".to_string(), json!(clade_patho_stats.autoimmune_loss_umol));
        obj.insert("clade_viral_replication_atp_uj".to_string(), json!(clade_patho_stats.replication_atp_uj));
        obj.insert("clade_immune_atp_uj".to_string(), json!(clade_patho_stats.immune_atp_uj));
        obj.insert("clade_total_patho_atp_uj".to_string(), json!(clade_patho_stats.atp_uj));
        obj.insert("clade_patho_stats".to_string(), json!(clade_patho_stats));
        obj.insert("organic_budget_residual".to_string(), json!(organic_budget_residual));
        obj.insert("snapshots".to_string(), json!(snapshots));
        Value::Object(obj)
    };

    let inv_modes = [
        DissectPathoMode::EndemicRemainderSalvage,
        DissectPathoMode::EndemicTruncatingSalvage,
        DissectPathoMode::MatchedVirusFree,
    ];
    let inv_specs: Vec<(DissectPathoMode, usize)> = inv_modes
        .iter()
        .copied()
        .flat_map(|m| (0..4usize).map(move |arm_k| (m, arm_k)))
        .collect();
    let mut outcomes_inv = Vec::with_capacity(inv_specs.len());
    for batch in inv_specs.chunks(4) {
        let batch_out: Vec<Value> = std::thread::scope(|sc| {
            let handles: Vec<_> = batch
                .iter()
                .map(|&(mode, arm_kind)| {
                    sc.spawn(move || {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(2)
                            .stack_size(8 * 1024 * 1024)
                            .build()
                            .expect("dissect_step1q exp3 thread pool");
                        pool.install(|| run_invasion_arm(arm_kind, mode))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        outcomes_inv.extend(batch_out);
    }
    let exp3_block = |base: usize| -> Value {
        json!({
            "baseline": outcomes_inv[base],
            "static_benthic_het": outcomes_inv[base + 1],
            "motile_benthic_het_pos": outcomes_inv[base + 2],
            "motile_benthic_het_neg": outcomes_inv[base + 3],
        })
    };
        json!({
            "top_shelf_cells_used": shelf_det.iter().map(|&(c, bd, elev)| json!({ "cell": c, "bed_det": bd, "elev_m": elev })).collect::<Vec<_>>(),
            "baseline": outcomes_inv[0],
            "static_benthic_het": outcomes_inv[1],
            "motile_benthic_het_pos": outcomes_inv[2],
            "motile_benthic_het_neg": outcomes_inv[3],
            "endemic_remainder_salvage": exp3_block(0),
            "endemic_truncating_salvage": exp3_block(4),
            "matched_virus_free": exp3_block(8),
        })
    } else {
        Value::Null
    };

    // Experiment 4: Matched within-body fitness crossover on the exact same 5-node heterotroph genome
    // (`motor_on/off` x `intact/blind/reversed` x `patchy_depleted/uniform_matched`) under BOTH live
    // endemic pathogens and clean virus-free conditions, plus isolated first-passage kinematics probe
    // across d in [0.15, 0.25, 0.375].
    let make_clean_5node_het_genome = || -> protocol::Genome {
        let mut g = sim_life::development::anguilliform_swimmer_fixture();
        g.loci.retain(|l| l.innovation < 2);
        g.loci[0].weights[0] = -24000;
        g.loci[0].weights[1] = -24000;
        g.loci[0].weights[2] = 28000;
        g.loci[0].weights[3] = 20000;
        g.loci[0].weights[4] = 12000;
        g.loci[0].weights[6] = 1800;
        g.loci[1].weights[4] = -6000;
        let mut cis_drv = [[0i16; 8]; 2];
        cis_drv[0][0] = 24000;
        g.loci.push(protocol::GeneLocus {
            innovation: 2,
            weights: [0; 8],
            neural_cis: cis_drv,
            neural_flip_mask: 0,
        });
        let mut cis_chem = [[0i16; 8]; 2];
        cis_chem[0][5] = 24000;
        g.loci.push(protocol::GeneLocus {
            innovation: 18,
            weights: [0; 8],
            neural_cis: cis_chem,
            neural_flip_mask: 0,
        });
        g
    };
    let g_template = make_clean_5node_het_genome();
    let template_dev_birth = sim_life::development::develop(&g_template, 1.0, 0.0);
    let template_dev_adult = sim_life::development::develop(&g_template, 0.8, 0.2);
    let template_dev_dark = sim_life::development::develop(&g_template, 0.0, 0.0);
    assert_eq!(template_dev_birth.nodes.len(), 5, "exp4 template must develop 5 nodes at (1.0, 0.0)");
    assert_eq!(template_dev_adult.nodes.len(), 5, "exp4 template must develop 5 nodes at (0.8, 0.2)");
    assert_eq!(template_dev_dark.nodes.len(), 5, "exp4 template must develop 5 nodes at (0.0, 0.0)");
    let template_kinematics = {
        let g = &template_dev_birth;
        let n = g.nodes.len().min(sim_life::development::MAX_NODES);
        let mut mc = sim_life::mechanics::Mechanics::from_graph(g, [0.0; 3]);
        mc.swim_pitched = sim_life::mechanics::rest_body_axis(g, n)[2].abs() > 0.5;
        let rest_fwd_deg = mc.cached_rest_forward_angle(g).to_degrees();
        let turn_sign = mc.cached_turn_sign(g);
        let still_env = sim_life::mechanics::StepEnv {
            water: sim_life::mechanics::MediumProps::water(),
            air: sim_life::mechanics::MediumProps::vacuum(),
            sea_level_m: 1e6,
            ground_z_m: -1e6,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let bed_env = sim_life::mechanics::StepEnv {
            water: sim_life::mechanics::MediumProps::water(),
            air: sim_life::mechanics::MediumProps::vacuum(),
            sea_level_m: 0.0,
            ground_z_m: -3.0,
            ground_mu: 0.0,
            gravity_ms2: 9.81,
            current: [0.0; 3],
            wind: [0.0; 3],
        };
        let probe_turn = 0.3575 * 0.85;
        let measure_yaw_8_64 = |env: &sim_life::mechanics::StepEnv, z_off: f64, cmd: f64, ph0: f64| -> f64 {
            let mut m = sim_life::mechanics::Mechanics::from_graph(g, [0.0, 0.0, z_off]);
            m.swim_pitched = sim_life::mechanics::rest_body_axis(g, n)[2].abs() > 0.5;
            let mut cpg = sim_life::brain::SegmentCpg::default();
            cpg.phase = ph0;
            let mut prev = 0.0;
            let mut primed = false;
            let mut yaw_acc = 0.0;
            for step_idx in 0..64usize {
                cpg.step_intero(0.8, 0.0, 0.5, sim_life::mechanics::DT);
                let (_, yaw_opt, _) = m.step_3d_driven_cpg(g, &cpg.outputs, 0.85, cmd, env);
                if let Some(y) = yaw_opt {
                    if primed && step_idx >= 8 {
                        let dy = (y - prev + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                            - std::f64::consts::PI;
                        yaw_acc += dy;
                    }
                    prev = y;
                    primed = true;
                } else {
                    primed = false;
                }
            }
            yaw_acc
        };
        let eval_env = |env: &sim_life::mechanics::StepEnv, z_off: f64| -> (f64, f64, Value) {
            let yp0 = measure_yaw_8_64(env, z_off, probe_turn, 0.0);
            let ypp = measure_yaw_8_64(env, z_off, probe_turn, std::f64::consts::PI);
            let y00 = measure_yaw_8_64(env, z_off, 0.0, 0.0);
            let y0p = measure_yaw_8_64(env, z_off, 0.0, std::f64::consts::PI);
            let yn0 = measure_yaw_8_64(env, z_off, -probe_turn, 0.0);
            let ynp = measure_yaw_8_64(env, z_off, -probe_turn, std::f64::consts::PI);
            let pos_avg = 0.5 * (yp0 + ypp);
            let zero_avg = 0.5 * (y00 + y0p);
            let neg_avg = 0.5 * (yn0 + ynp);
            (
                pos_avg,
                neg_avg,
                json!({
                    "pos_yaw_rad": pos_avg,
                    "zero_yaw_rad": zero_avg,
                    "neg_yaw_rad": neg_avg,
                    "pos_ph0": yp0,
                    "neg_phPI": ynp,
                }),
            )
        };
        let (st_pos, st_neg, still_json) = eval_env(&still_env, 0.0);
        let (bd_pos, bd_neg, bed_json) = eval_env(&bed_env, -2.98);
        assert!(
            st_pos < -0.05 && st_neg > 0.05,
            "5-node template still_g0 wrong polarity: pos={st_pos} neg={st_neg}"
        );
        assert!(
            bd_pos < -0.5 && bd_neg > 0.5,
            "5-node template bed_g981 wrong polarity: pos={bd_pos} neg={bd_neg}"
        );
        json!({
            "nodes": n,
            "rest_fwd_deg": rest_fwd_deg,
            "turn_sign": turn_sign,
            "still_g0": still_json,
            "bed_g981": bed_json,
        })
    };
    let template_expr = sim_life::development::express(&g_template);
    let intact_w_ref_15 =
        sim_life::brain::PredictiveForebrain::from_genome(&g_template).w_reflex[1][5];

    // Pathogen sequestration helper defined above Experiment 3 is reused here.

    let apply_clade_intervention = |world: &mut World,
                                    ids: &std::collections::BTreeSet<u64>,
                                    motor_on: bool,
                                    chem_mode: i8| {
        for o in &mut world.life.organisms {
            if !ids.contains(&o.id) {
                continue;
            }
            if !motor_on {
                // Propulsion-only intervention: leave bite/signal channels and w_val untouched.
                o.brain.w_reflex[0] = [0.0; sim_life::brain::N_AFF];
                o.brain.w_reflex[1] = [0.0; sim_life::brain::N_AFF];
                o.brain.elig_reflex[0] = [0.0; sim_life::brain::N_AFF];
                o.brain.elig_reflex[1] = [0.0; sim_life::brain::N_AFF];
                o.brain.w_act[0] = [0.0; sim_life::brain::N_LAT];
                o.brain.w_act[1] = [0.0; sim_life::brain::N_LAT];
                o.brain.elig_act[0] = [0.0; sim_life::brain::N_LAT];
                o.brain.elig_act[1] = [0.0; sim_life::brain::N_LAT];
                o.action_vec[0] = 0.0;
                o.action_vec[1] = 0.0;
            } else {
                // Symmetric active steering arms: isolate ONLY w_reflex[1][5] sign/zero.
                o.brain.w_act[1] = [0.0; sim_life::brain::N_LAT];
                o.brain.elig_act[1] = [0.0; sim_life::brain::N_LAT];
                o.brain.elig_reflex[1] = [0.0; sim_life::brain::N_AFF];
                o.brain.w_reflex[1] = [0.0; sim_life::brain::N_AFF];
                o.brain.w_reflex[1][5] = if chem_mode > 0 {
                    intact_w_ref_15
                } else if chem_mode == 0 {
                    0.0
                } else {
                    -intact_w_ref_15
                };
            }
        }
    };

    let run_crossover_arm = |motor_on: bool, chem_mode: i8, uniform: bool, mode: DissectPathoMode| -> Value {
        let mut w = w0.clone();
        mode.apply(&mut w, &sequester_viruses_matched);
        if let Some(cap) = hijack_cap {
            clamp_patho_hijack_rates(&mut w, cap);
        }
        w.life.ensure_labile_patches();
        for c in 0..CELLS {
            assert_eq!(w.life.bed_detritus(c), w0.life.bed_detritus(c), "initial bed_detritus mismatch at {c}");
            assert_eq!(w.life.labile_detritus(c), w0.life.labile_detritus(c), "initial labile_detritus mismatch at {c}");
        }
        w.life.track_ecology_ledger = true;
        w.patho_clade_log = Some(BTreeMap::new());
        let mut clade_ids = std::collections::BTreeSet::<u64>::new();
        let mut founder_ids = std::collections::BTreeSet::<u64>::new();
        let mut founder_start: BTreeMap<u64, (usize, usize, usize)> = BTreeMap::new(); // fid -> (cc, p_a, p_b)
        let mut first_rich_tick: BTreeMap<u64, u64> = BTreeMap::new();
        let mut meta_acc: BTreeMap<u64, (u64, u64, u64, u64)> = BTreeMap::new();
        let mut total_ingested_clade = 0u64;
        let mut total_oxidized_clade = 0u64;
        let mut total_fermented_clade = 0u64;
        let mut total_fixed_clade = 0u64;
        let mut clade_bite_loss_umol = 0i64;
        let mut clade_external_mate_inflow_umol = 0i64;
        let mut cross_clade_hybrid_births = 0usize;
        let mut ticks_completed = 0u64;
        let mut seeded_cells: Vec<(usize, i64)> = Vec::new();
        let mut seeded_count = 0usize;
        let mut rich_min_init = i64::MAX;
        let mut rich_max_init = i64::MIN;
        let mass_per = 32i64;
        for (idx, &(c, _, elev)) in shelf_det.iter().enumerate() {
            let y_sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            let cc = c % CELLS;
            let p_a = sim_life::Life::bed_patch_idx(-0.375, y_sign * 0.20);
            let p_b = sim_life::Life::bed_patch_idx(0.375, y_sign * 0.20);
            for offset in [-0.375f64, 0.375f64] {
                if w.life.organisms.len() >= protocol::FREE_CAP || w.life.bed_detritus(c) < mass_per {
                    break;
                }
                if let Ok(id) = w.life.inject_detrital_founder(
                    &mut w.ledger,
                    w.tick,
                    c,
                    [offset, y_sign * 0.20, elev + 0.02],
                    g_template.clone(),
                    5,
                    mass_per,
                ) {
                    founder_ids.insert(id);
                    clade_ids.insert(id);
                    founder_start.insert(id, (cc, p_a, p_b));
                    meta_acc.insert(id, (0, 0, 0, 0));
                    seeded_count += 1;
                }
            }
            for p_dep in [p_a, p_b] {
                let cur = w.life.cell_labile_patches()[cc][p_dep];
                w.life.set_patch_labile_at(cc, p_dep, cur.min(4));
            }
            for p_other in 0..sim_life::PATCH_COUNT {
                if p_other != p_a && p_other != p_b {
                    let pv = w.life.cell_labile_patches()[cc][p_other];
                    rich_min_init = rich_min_init.min(pv);
                    rich_max_init = rich_max_init.max(pv);
                }
            }
            let s_target = w.life.cell_labile_patches()[cc].iter().sum::<i64>();
            if uniform {
                w.life.set_cell_labile_at(cc, s_target);
            }
            seeded_cells.push((cc, s_target));
        }
        apply_clade_intervention(&mut w, &clade_ids, motor_on, chem_mode);
        let init_audit_ok = w.audit().is_ok();
        let mut audit_all_ok = init_audit_ok;
        let mut death_causes: BTreeMap<String, usize> = BTreeMap::new();
        let mut live_obs = 0u64;
        let mut near_bed_obs = 0u64;
        let mut h_bed_sum = 0.0f64;
        let mut death_count = 0usize;
        let mut death_tick_sum = 0u64;
        let mut death_nodes_sum = 0u64;
        let mut death_biomass_sum = 0i64;
        let mut death_surplus_sum = 0i64;
        let mut min_death_cell_o2 = i64::MAX;
        let mut n_died_o2_zero = 0usize;
        let mut max_founder_nodes_seen = 5usize;
        let mut prev_exc = w.patho.total_excisions;
        for step_k in 1..=exp4_steps {
            apply_clade_intervention(&mut w, &clade_ids, motor_on, chem_mode);
            if w.step().is_err() {
                audit_all_ok = false;
                break;
            }
            if let Some(cap) = hijack_cap {
                if w.tick % w.effective_patho_host_cadence() == 0
                    || w.patho.total_excisions != prev_exc
                {
                    clamp_patho_hijack_rates(&mut w, cap);
                    prev_exc = w.patho.total_excisions;
                }
            }
            ticks_completed = step_k;
            for &(oid, loss) in &w.life.last_step_external_losses {
                if clade_ids.contains(&oid) {
                    clade_bite_loss_umol += loss;
                }
            }
            for ev in &w.life.last_step_births {
                let p1_in = clade_ids.contains(&ev.parent_a);
                let p2_in = ev.parent_b != 0 && clade_ids.contains(&ev.parent_b);
                if p1_in || p2_in {
                    if ev.parent_b != 0 && (p1_in ^ p2_in) {
                        cross_clade_hybrid_births += 1;
                        clade_external_mate_inflow_umol += if p1_in { ev.mass_b } else { ev.mass_a };
                    }
                    clade_ids.insert(ev.child_id);
                    meta_acc.entry(ev.child_id).or_insert((0, 0, 0, 0));
                }
            }
            for o in &w.life.organisms {
                let p1_in = clade_ids.contains(&o.parent);
                let p2_in = o.second_parent != 0 && clade_ids.contains(&o.second_parent);
                if clade_ids.contains(&o.id) || p1_in || p2_in {
                    clade_ids.insert(o.id);
                    if founder_start.contains_key(&o.id) {
                        max_founder_nodes_seen = max_founder_nodes_seen.max(o.nodes);
                    }
                    let entry = meta_acc.entry(o.id).or_insert((0, 0, 0, 0));
                    let di = if o.ingested >= entry.0 {
                        o.ingested - entry.0
                    } else {
                        o.ingested
                    };
                    let dox = if o.oxidized >= entry.1 {
                        o.oxidized - entry.1
                    } else {
                        o.oxidized
                    };
                    let df = if o.fermented >= entry.2 {
                        o.fermented - entry.2
                    } else {
                        o.fermented
                    };
                    let dfx = if o.fixed >= entry.3 {
                        o.fixed - entry.3
                    } else {
                        o.fixed
                    };
                    total_ingested_clade += di;
                    total_oxidized_clade += dox;
                    total_fermented_clade += df;
                    total_fixed_clade += dfx;
                    *entry = (o.ingested, o.oxidized, o.fermented, o.fixed);
                    if o.land.is_none() {
                        let oc = o.cell % CELLS;
                        let elev = w.geo.elevation_m(oc, w.tick);
                        let r_root = o.mechanics.radii.first().copied().unwrap_or(0.005).max(0.005);
                        let h = ((o.position[2] - r_root) - elev).max(0.0);
                        h_bed_sum += h;
                        live_obs += 1;
                        if h < 0.25 {
                            near_bed_obs += 1;
                        }
                        if let Some(&(sc, pa, pb)) = founder_start.get(&o.id) {
                            if !first_rich_tick.contains_key(&o.id) {
                                let op = sim_life::Life::bed_patch_idx(o.position[0], o.position[1]);
                                let in_new_patch = oc != sc || (op != pa && op != pb);
                                if in_new_patch && w.life.cell_labile_patches()[oc][op] >= 15 {
                                    first_rich_tick.insert(o.id, step_k);
                                }
                            }
                        }
                    }
                }
            }
            for sp in &w.life.spores {
                if clade_ids.contains(&sp.id) || clade_ids.contains(&sp.parent) {
                    clade_ids.insert(sp.id);
                    let entry = meta_acc.entry(sp.id).or_insert((0, 0, 0, 0));
                    if sp.ingested > entry.0 {
                        total_ingested_clade += sp.ingested - entry.0;
                        entry.0 = sp.ingested;
                    }
                    if sp.oxidized > entry.1 {
                        total_oxidized_clade += sp.oxidized - entry.1;
                        entry.1 = sp.oxidized;
                    }
                    if sp.fermented > entry.2 {
                        total_fermented_clade += sp.fermented - entry.2;
                        entry.2 = sp.fermented;
                    }
                    if sp.fixed > entry.3 {
                        total_fixed_clade += sp.fixed - entry.3;
                        entry.3 = sp.fixed;
                    }
                }
            }
            for dr in &w.last_step_deaths {
                if clade_ids.contains(&dr.id) {
                    *death_causes.entry(format!("{:?}", dr.cause)).or_insert(0usize) += 1;
                    death_count += 1;
                    death_tick_sum += step_k;
                    let d_nodes = u64::from(dr.fossil.nodes);
                    death_nodes_sum += d_nodes;
                    death_biomass_sum += dr.biomass;
                    death_surplus_sum += dr.biomass - 2 * i64::from(dr.fossil.nodes);
                    let dc = dr.cell % CELLS;
                    let cell_o2 = w.ocean_chem.o2()[dc];
                    min_death_cell_o2 = min_death_cell_o2.min(cell_o2);
                    if cell_o2 <= 0 {
                        n_died_o2_zero += 1;
                    }
                    let entry = meta_acc.entry(dr.id).or_insert((0, 0, 0, 0));
                    if dr.ingested > entry.0 {
                        total_ingested_clade += dr.ingested - entry.0;
                        entry.0 = dr.ingested;
                    }
                    if dr.oxidized > entry.1 {
                        total_oxidized_clade += dr.oxidized - entry.1;
                        entry.1 = dr.oxidized;
                    }
                    if dr.fermented > entry.2 {
                        total_fermented_clade += dr.fermented - entry.2;
                        entry.2 = dr.fermented;
                    }
                    if dr.fixed > entry.3 {
                        total_fixed_clade += dr.fixed - entry.3;
                        entry.3 = dr.fixed;
                    }
                }
            }
            apply_clade_intervention(&mut w, &clade_ids, motor_on, chem_mode);
            if uniform && w.tick % 8 == 0 {
                for &(cc, _) in &seeded_cells {
                    w.life.homogenize_cell_labile_patches(cc);
                }
            }
        }
        if w.audit().is_err() {
            audit_all_ok = false;
        }
        let mut clade_alive = 0usize;
        let mut clade_living_founders = 0usize;
        let mut live_clade_biomass = 0i64;
        for o in &w.life.organisms {
            if clade_ids.contains(&o.id) {
                clade_alive += 1;
                if founder_ids.contains(&o.id) {
                    clade_living_founders += 1;
                }
                live_clade_biomass += o.biomass;
            }
        }
        let clade_living_descendants = clade_alive.saturating_sub(clade_living_founders);
        let mut clade_spores = 0usize;
        let mut spore_clade_biomass = 0i64;
        for sp in &w.life.spores {
            if clade_ids.contains(&sp.id) || clade_ids.contains(&sp.parent) {
                clade_spores += 1;
                spore_clade_biomass += sp.biomass;
            }
        }
        let clade_total_ever = clade_ids.len();
        let clade_patho_stats = w
            .patho_clade_log
            .as_ref()
            .map(|log| {
                let mut acc = sim_world::HostPathoCladeStats::default();
                for id in &clade_ids {
                    if let Some(st) = log.get(id) {
                        acc.excised_umol += st.excised_umol;
                        acc.hijacked_umol += st.hijacked_umol;
                        acc.cleared_umol += st.cleared_umol;
                        acc.salvaged_umol += st.salvaged_umol;
                        acc.autoimmune_loss_umol += st.autoimmune_loss_umol;
                        acc.rupture_loss_umol += st.rupture_loss_umol;
                        acc.replication_atp_uj += st.replication_atp_uj;
                        acc.immune_atp_uj += st.immune_atp_uj;
                        acc.atp_uj += st.atp_uj;
                        acc.lysis_damage += st.lysis_damage;
                        acc.autoimmune_damage += st.autoimmune_damage;
                    }
                }
                acc
            })
            .unwrap_or_default();
        let descendants_ever = clade_total_ever.saturating_sub(seeded_count);
        let seeded_biomass = (seeded_count as i64) * mass_per;
        let clade_inflows = seeded_biomass
            + total_fixed_clade as i64
            + total_ingested_clade as i64
            + clade_patho_stats.salvaged_umol
            + clade_external_mate_inflow_umol;
        let clade_outflows = live_clade_biomass
            + spore_clade_biomass
            + death_biomass_sum
            + total_oxidized_clade as i64
            + 2 * total_fermented_clade as i64
            + clade_bite_loss_umol
            + clade_patho_stats.excised_umol
            + clade_patho_stats.hijacked_umol
            + clade_patho_stats.rupture_loss_umol
            + clade_patho_stats.autoimmune_loss_umol;
        let organic_budget_residual = clade_inflows - clade_outflows;
        let founders_reached_rich = first_rich_tick.len();
        let mean_first_passage_tick = if founders_reached_rich > 0 {
            Some(first_rich_tick.values().map(|&t| t as f64).sum::<f64>() / founders_reached_rich as f64)
        } else {
            None
        };
        let expected_founders = 2 * shelf_det.len();
        let d_den = death_count.max(1) as f64;
        let mut obj = match json!({
            "patho_mode": mode.label(),
            "virus_free": mode == DissectPathoMode::MatchedVirusFree,
            "ticks_completed": ticks_completed,
            "expected_founders": expected_founders,
            "seeded": seeded_count,
            "seeded_biomass": seeded_biomass,
            "init_audit_ok": init_audit_ok,
            "audit_all_ok": audit_all_ok,
            "initial_rich_patch_min_max": [
                if rich_min_init == i64::MAX { 0 } else { rich_min_init },
                if rich_max_init == i64::MIN { 0 } else { rich_max_init }
            ],
            "clade_total_ever": clade_total_ever,
            "descendants_ever": descendants_ever,
            "clade_alive": clade_alive,
            "clade_living_founders": clade_living_founders,
            "clade_living_descendants": clade_living_descendants,
            "clade_spores": clade_spores,
            "live_clade_biomass": live_clade_biomass,
            "spore_clade_biomass": spore_clade_biomass,
            "cross_clade_hybrid_births": cross_clade_hybrid_births,
            "clade_bite_loss_umol": clade_bite_loss_umol,
            "clade_external_mate_inflow_umol": clade_external_mate_inflow_umol,
            "founders_reached_rich": founders_reached_rich,
            "mean_first_passage_tick": mean_first_passage_tick,
            "mean_depth_above_bed": if live_obs > 0 { h_bed_sum / live_obs as f64 } else { -1.0 },
            "frac_time_near_bed": if live_obs > 0 { near_bed_obs as f64 / live_obs as f64 } else { 0.0 },
        }) {
            Value::Object(m) => m,
            _ => unreachable!(),
        };
        let end_prev = w.live_viral_prevalence();
        obj.insert("end_live_prevalence".to_string(), json!(end_prev.live_prevalence));
        obj.insert("end_infected_hosts".to_string(), json!(end_prev.live_infected));
        obj.insert("end_population".to_string(), json!(end_prev.live_population));
        obj.insert("total_ingested_clade".to_string(), json!(total_ingested_clade));
        obj.insert("total_fixed_clade".to_string(), json!(total_fixed_clade));
        obj.insert("total_oxidized_clade".to_string(), json!(total_oxidized_clade));
        obj.insert("total_fermented_clade".to_string(), json!(total_fermented_clade));
        obj.insert("clade_viral_cleared_umol".to_string(), json!(clade_patho_stats.cleared_umol));
        obj.insert("clade_viral_salvaged_umol".to_string(), json!(clade_patho_stats.salvaged_umol));
        obj.insert("clade_viral_hijacked_umol".to_string(), json!(clade_patho_stats.hijacked_umol));
        obj.insert("clade_viral_rupture_loss_umol".to_string(), json!(clade_patho_stats.rupture_loss_umol));
        obj.insert("clade_viral_autoimmune_loss_umol".to_string(), json!(clade_patho_stats.autoimmune_loss_umol));
        obj.insert("clade_viral_replication_atp_uj".to_string(), json!(clade_patho_stats.replication_atp_uj));
        obj.insert("clade_immune_atp_uj".to_string(), json!(clade_patho_stats.immune_atp_uj));
        obj.insert("clade_total_patho_atp_uj".to_string(), json!(clade_patho_stats.atp_uj));
        obj.insert("clade_patho_stats".to_string(), json!(clade_patho_stats));
        obj.insert("organic_budget_residual".to_string(), json!(organic_budget_residual));
        obj.insert("death_causes".to_string(), json!(death_causes));
        obj.insert("death_count".to_string(), json!(death_count));
        obj.insert("death_biomass_sum".to_string(), json!(death_biomass_sum));
        obj.insert("mean_death_tick".to_string(), json!(if death_count > 0 { Some(death_tick_sum as f64 / d_den) } else { None }));
        obj.insert("mean_death_nodes".to_string(), json!(if death_count > 0 { Some(death_nodes_sum as f64 / d_den) } else { None }));
        obj.insert("mean_death_biomass".to_string(), json!(if death_count > 0 { Some(death_biomass_sum as f64 / d_den) } else { None }));
        obj.insert("mean_death_surplus".to_string(), json!(if death_count > 0 { Some(death_surplus_sum as f64 / d_den) } else { None }));
        obj.insert("min_death_cell_o2".to_string(), json!(if death_count > 0 { Some(min_death_cell_o2) } else { None }));
        obj.insert("n_died_o2_zero".to_string(), json!(n_died_o2_zero));
        obj.insert("max_founder_nodes_seen".to_string(), json!(max_founder_nodes_seen));
        Value::Object(obj)
    };

    let diff_arm = |a: &Value, b: &Value| -> Value {
        let gi = |v: &Value, k: &str| v[k].as_i64().unwrap_or(0);
        json!({
            "descendants_delta": gi(a, "descendants_ever") - gi(b, "descendants_ever"),
            "ingested_delta": gi(a, "total_ingested_clade") - gi(b, "total_ingested_clade"),
            "alive_delta": gi(a, "clade_alive") - gi(b, "clade_alive"),
        })
    };
    let run_crossover_suite = |mode: DissectPathoMode| -> Value {
        let cross_specs = [
            ("motor_off_uniform", false, 0i8, true),
            ("motor_on_uniform", true, 1i8, true),
            ("motor_on_blind_uniform", true, 0i8, true),
            ("motor_off_patchy", false, 0i8, false),
            ("motor_on_intact_patchy", true, 1i8, false),
            ("motor_on_blind_patchy", true, 0i8, false),
            ("motor_on_reversed_patchy", true, -1i8, false),
        ];
        let cross_arms: Vec<(&str, Value)> = std::thread::scope(|sc| {
            let handles: Vec<_> = cross_specs
                .iter()
                .map(|&(name, m_on, c_mode, unif)| {
                    sc.spawn(move || {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(1)
                            .stack_size(8 * 1024 * 1024)
                            .build()
                            .expect("dissect_step1q exp4 thread pool");
                        (name, pool.install(|| run_crossover_arm(m_on, c_mode, unif, mode)))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut exp4_map = serde_json::Map::new();
        exp4_map.insert("patho_mode".to_string(), json!(mode.label()));
        exp4_map.insert("virus_free".to_string(), json!(mode == DissectPathoMode::MatchedVirusFree));
        exp4_map.insert("template_nodes".to_string(), json!(template_dev_birth.nodes.len()));
        exp4_map.insert(
            "template_expr".to_string(),
            json!({
                "gut": template_expr.gut,
                "muscle": template_expr.muscle,
                "neural": template_expr.neural,
                "photo": template_expr.photo,
                "mineral": template_expr.mineral,
            }),
        );
        for (name, val) in cross_arms {
            exp4_map.insert(name.to_string(), val);
        }
        let get_arm = |k: &str| -> &Value {
            exp4_map.get(k).unwrap_or_else(|| panic!("missing exp4 arm {k}"))
        };
        let initial_rich_patch_min_max = get_arm("motor_on_intact_patchy")["initial_rich_patch_min_max"].clone();
        let u_motor = diff_arm(get_arm("motor_on_uniform"), get_arm("motor_off_uniform"));
        let p_motor = diff_arm(get_arm("motor_on_intact_patchy"), get_arm("motor_off_patchy"));
        let p_m_u = json!({
            "descendants_ever": p_motor["descendants_delta"].as_i64().unwrap_or(0)
                - u_motor["descendants_delta"].as_i64().unwrap_or(0),
            "clade_alive": p_motor["alive_delta"].as_i64().unwrap_or(0)
                - u_motor["alive_delta"].as_i64().unwrap_or(0),
            "total_ingested_clade": p_motor["ingested_delta"].as_i64().unwrap_or(0)
                - u_motor["ingested_delta"].as_i64().unwrap_or(0),
        });
        let uniform_taxis = diff_arm(get_arm("motor_on_uniform"), get_arm("motor_on_blind_uniform"));
        let patchy_taxis = diff_arm(get_arm("motor_on_intact_patchy"), get_arm("motor_on_blind_patchy"));
        let patchy_rev = diff_arm(get_arm("motor_on_intact_patchy"), get_arm("motor_on_reversed_patchy"));
        let patch_specific_taxis_did = json!({
            "descendants_ever": patchy_taxis["descendants_delta"].as_i64().unwrap_or(0)
                - uniform_taxis["descendants_delta"].as_i64().unwrap_or(0),
            "clade_alive": patchy_taxis["alive_delta"].as_i64().unwrap_or(0)
                - uniform_taxis["alive_delta"].as_i64().unwrap_or(0),
            "total_ingested_clade": patchy_taxis["ingested_delta"].as_i64().unwrap_or(0)
                - uniform_taxis["ingested_delta"].as_i64().unwrap_or(0),
        });
        exp4_map.insert("initial_rich_patch_min_max".to_string(), initial_rich_patch_min_max);
        exp4_map.insert("uniform_motor_on_minus_off".to_string(), u_motor);
        exp4_map.insert("patchy_motor_on_minus_off".to_string(), p_motor);
        exp4_map.insert("patchy_minus_uniform_motor_effect".to_string(), p_m_u);
        exp4_map.insert("patchy_intact_minus_blind".to_string(), patchy_taxis);
        exp4_map.insert("uniform_intact_minus_blind".to_string(), uniform_taxis);
        exp4_map.insert("patch_specific_taxis_did".to_string(), patch_specific_taxis_did);
        exp4_map.insert("patchy_intact_minus_reversed".to_string(), patchy_rev);
        Value::Object(exp4_map)
    };
    let exp4 = run_crossover_suite(DissectPathoMode::EndemicRemainderSalvage);
    let exp4_trunc = if include_trunc {
        run_crossover_suite(DissectPathoMode::EndemicTruncatingSalvage)
    } else {
        Value::Null
    };
    let exp4_vf = if !exp4_only || include_vf {
        run_crossover_suite(DissectPathoMode::MatchedVirusFree)
    } else {
        Value::Null
    };

    // Isolated first-passage kinematics & energetics probe on the cleared top shelf cell.
    let exp4_first_passage_probe = if !exp4_only {
        if let Some(&(top_c, _, top_elev)) = shelf_det.first() {
        let mut w_iso = w0.clone();
        let mut iso_host_cells: BTreeMap<u64, usize> = BTreeMap::new();
        for o in &w_iso.life.organisms {
            iso_host_cells.insert(o.id, o.cell % CELLS);
        }
        for sp in &w_iso.life.spores {
            iso_host_cells.insert(sp.id, sp.cell % CELLS);
        }
        let old_orgs: Vec<_> = w_iso.life.organisms.drain(..).collect();
        for o in old_orgs {
            let c = o.cell % CELLS;
            if o.biomass > 0 {
                w_iso
                    .ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                    .expect("iso org organic cleanup");
                w_iso.life.deposit_bed_detritus(c, o.biomass);
            }
            let ow = o.body_water_umol + o.land.as_ref().map_or(0, |l| l.water_umol);
            if ow > 0 {
                w_iso
                    .ledger
                    .transfer(Pool::Living, Pool::Fresh, Species::Water, ow)
                    .expect("iso org water cleanup");
            }
            if o.atp_uj > 0 {
                w_iso.life.spent_uj += i128::from(o.atp_uj);
            }
        }
        let old_flora: Vec<_> = w_iso.life.sessile_flora.drain(..).collect();
        for f in old_flora {
            let c = usize::from(f.cell) % CELLS;
            if f.biomass > 0 {
                w_iso
                    .ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, f.biomass)
                    .expect("iso flora organic cleanup");
                w_iso.life.deposit_bed_detritus(c, f.biomass);
            }
            if f.atp_uj > 0 {
                w_iso.life.spent_uj += i128::from(f.atp_uj);
            }
        }
        let old_spores: Vec<_> = w_iso.life.spores.drain(..).collect();
        for sp in old_spores {
            let c = sp.cell % CELLS;
            if sp.biomass > 0 {
                w_iso
                    .ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, sp.biomass)
                    .expect("iso spore organic cleanup");
                w_iso.life.deposit_bed_detritus(c, sp.biomass);
            }
        }
        let agg_sum: i64 = w_iso.life.aggregates.iter().map(|a| a.mass_umol).sum();
        let pom_sum: i64 = w_iso.life.cell_pom().iter().sum();
        assert_eq!(agg_sum, pom_sum, "iso aggregate sum must match cell_pom before clear");
        w_iso.life.aggregates.clear();
        w_iso.life.cell_pom_mut().fill(0);
        w_iso.life.pending_pelagic_claims.clear();
        clear_all_patho_for_isolated_probe(&mut w_iso);
        let _ = iso_host_cells;
        w_iso.life.ensure_labile_patches();
        let iso_audit_ok = w_iso.audit().is_ok();
        assert!(iso_audit_ok, "w_iso must audit clean after aggregate & patho clear");

        #[derive(Clone, Copy)]
        struct FpTask {
            d_idx: usize,
            arm_idx: usize,
            d_m: f64,
            y_sign: f64,
            heading: f64,
            motor_on: bool,
            chem_mode: i8,
        }
        #[derive(Clone, Copy, Default)]
        struct FpRes {
            d_idx: usize,
            arm_idx: usize,
            reached: bool,
            reached_fed: bool,
            first_tick: u64,
            signed_progress_m: f64,
            ingested: f64,
            end_reserve_c: f64,
            last_live_nodes: f64,
            alive: bool,
            died: bool,
            death_cause: Option<protocol::DeathCause>,
            encysted: bool,
            exited_cell: bool,
            death_tick: u64,
            audit_ok: bool,
        }
        let distances = [0.15f64, 0.25f64, 0.375f64];
        let headings = [
            0.0f64,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            3.0 * std::f64::consts::FRAC_PI_2,
        ];
        let fp_arms = [
            ("motor_off", false, 0i8),
            ("intact", true, 1i8),
            ("blind", true, 0i8),
            ("reversed", true, -1i8),
        ];
        let mut tasks = Vec::with_capacity(distances.len() * fp_arms.len() * headings.len() * 2);
        for (d_idx, &d_m) in distances.iter().enumerate() {
            for (arm_idx, &(_, m_on, c_mode)) in fp_arms.iter().enumerate() {
                for &y_sign in &[1.0f64, -1.0f64] {
                    for &heading in &headings {
                        tasks.push(FpTask {
                            d_idx,
                            arm_idx,
                            d_m,
                            y_sign,
                            heading,
                            motor_on: m_on,
                            chem_mode: c_mode,
                        });
                    }
                }
            }
        }
        let w_iso_ref = &w_iso;
        let run_fp_task = |task: FpTask| -> FpRes {
            let mut w = w_iso_ref.clone();
            let top_cc = top_c % CELLS;
            let mut audit_ok = true;
            let fid = match w.life.inject_detrital_founder(
                &mut w.ledger,
                w.tick,
                top_c,
                [0.0, task.y_sign * task.d_m, top_elev + 0.02],
                g_template.clone(),
                5,
                32,
            ) {
                Ok(id) => id,
                Err(_) => {
                    return FpRes {
                        d_idx: task.d_idx,
                        arm_idx: task.arm_idx,
                        ..Default::default()
                    };
                }
            };
            if let Some(o) = w.life.organisms.iter_mut().find(|o| o.id == fid) {
                let dh = task.heading - o.heading_rad;
                o.mechanics.rotate_about_center_z(dh);
                o.heading_rad = task.heading.rem_euclid(std::f64::consts::TAU);
            }
            for iy in 0..4usize {
                let depleted_half = if task.y_sign > 0.0 { iy >= 2 } else { iy < 2 };
                let val = if depleted_half { 4i64 } else { sim_life::PATCH_CAP };
                for ix in 0..4usize {
                    w.life.set_patch_labile_at(top_cc, iy * 4 + ix, val);
                    assert_eq!(w.life.cell_labile_patches()[top_cc][iy * 4 + ix], val);
                }
            }
            let mut clade_ids = std::collections::BTreeSet::<u64>::new();
            clade_ids.insert(fid);
            let mut meta_acc: BTreeMap<u64, (u64, u64, u64)> = BTreeMap::new();
            meta_acc.insert(fid, (0, 0, 0));
            let mut total_ing = 0u64;
            let mut founder_ing = 0u64;
            let mut fp_tick = None;
            let mut founder_ing_before_cross = 0u64;
            let mut reached_fed = false;
            let mut last_y = task.y_sign * task.d_m;
            let mut last_live_nodes = 5.0f64;
            let mut died = false;
            let mut death_cause = None;
            let mut death_tick = 0u64;
            let mut exited_cell = false;
            for step_k in 1..=1200u64 {
                apply_clade_intervention(&mut w, &clade_ids, task.motor_on, task.chem_mode);
                if w.step().is_err() {
                    audit_ok = false;
                    break;
                }
                let prev_founder_ing = founder_ing;
                for o in &w.life.organisms {
                    if clade_ids.contains(&o.id) || clade_ids.contains(&o.parent) {
                        clade_ids.insert(o.id);
                        let entry = meta_acc.entry(o.id).or_insert((0, 0, 0));
                        let di = if o.ingested >= entry.0 {
                            o.ingested - entry.0
                        } else {
                            o.ingested
                        };
                        total_ing += di;
                        if o.id == fid {
                            founder_ing += di;
                        }
                        *entry = (o.ingested, o.oxidized, o.fermented);
                        if o.id == fid {
                            last_live_nodes = o.nodes as f64;
                            if o.cell % CELLS == top_cc {
                                last_y = o.position[1];
                                if fp_tick.is_none() && o.position[1] * task.y_sign < 0.0 {
                                    let op = sim_life::Life::bed_patch_idx(o.position[0], o.position[1]);
                                    if w.life.cell_labile_patches()[top_cc][op] >= 15 {
                                        fp_tick = Some(step_k);
                                        founder_ing_before_cross = prev_founder_ing;
                                    }
                                }
                            } else {
                                exited_cell = true;
                            }
                        }
                    }
                }
                if fp_tick.is_some() && founder_ing > founder_ing_before_cross {
                    reached_fed = true;
                }
                for dr in &w.last_step_deaths {
                    if clade_ids.contains(&dr.id) {
                        let entry = meta_acc.entry(dr.id).or_insert((0, 0, 0));
                        if dr.ingested > entry.0 {
                            let di = dr.ingested - entry.0;
                            total_ing += di;
                            if dr.id == fid {
                                founder_ing += di;
                            }
                            entry.0 = dr.ingested;
                        }
                        if dr.id == fid && !died {
                            died = true;
                            death_cause = Some(dr.cause);
                            death_tick = step_k;
                            last_live_nodes = f64::from(dr.fossil.nodes);
                        }
                    }
                }
            }
            if w.audit().is_err() {
                audit_ok = false;
            }
            let f_opt = w.life.organisms.iter().find(|o| o.id == fid);
            let alive = f_opt.is_some();
            let encysted = w.life.spores.iter().any(|sp| sp.id == fid);
            if let Some(o) = f_opt {
                last_live_nodes = o.nodes as f64;
            }
            let end_reserve_c = f_opt.map_or(0.0, |o| {
                (o.biomass - 2 * o.nodes as i64) as f64
                    + (o.atp_uj as f64 / sim_life::RESPIRATORY_YIELD_UJ as f64)
            });
            FpRes {
                d_idx: task.d_idx,
                arm_idx: task.arm_idx,
                reached: fp_tick.is_some(),
                reached_fed,
                first_tick: fp_tick.unwrap_or(0),
                signed_progress_m: task.d_m - task.y_sign * last_y,
                ingested: total_ing as f64,
                end_reserve_c,
                last_live_nodes,
                alive,
                died,
                death_cause,
                encysted,
                exited_cell,
                death_tick,
                audit_ok,
            }
        };
        let n_workers = 8usize;
        let chunk_sz = tasks.len().div_ceil(n_workers);
        let all_res: Vec<FpRes> = std::thread::scope(|sc| {
            let handles: Vec<_> = tasks
                .chunks(chunk_sz)
                .map(|slice| {
                    sc.spawn(move || {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(1)
                            .stack_size(8 * 1024 * 1024)
                            .build()
                            .expect("exp4_fp thread pool");
                        pool.install(|| slice.iter().copied().map(run_fp_task).collect::<Vec<_>>())
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(tasks.len());
            for h in handles {
                out.extend(h.join().unwrap());
            }
            out
        });

        let mut by_dist = serde_json::Map::new();
        for (d_idx, &d_m) in distances.iter().enumerate() {
            let mut arm_map = serde_json::Map::new();
            for (arm_idx, &(arm_name, _, _)) in fp_arms.iter().enumerate() {
                let sub: Vec<&FpRes> = all_res
                    .iter()
                    .filter(|r| r.d_idx == d_idx && r.arm_idx == arm_idx)
                    .collect();
                let n = sub.len().max(1) as f64;
                let reached_n = sub.iter().filter(|r| r.reached).count();
                let reached_fed_n = sub.iter().filter(|r| r.reached_fed).count();
                let died_n = sub.iter().filter(|r| r.died).count();
                let mut death_causes: BTreeMap<String, usize> = BTreeMap::new();
                for r in &sub {
                    if let Some(c) = r.death_cause {
                        *death_causes.entry(format!("{c:?}")).or_insert(0) += 1;
                    }
                }
                let mean_fp_tick = if reached_n > 0 {
                    Some(
                        sub.iter()
                            .filter(|r| r.reached)
                            .map(|r| r.first_tick as f64)
                            .sum::<f64>()
                            / reached_n as f64,
                    )
                } else {
                    None
                };
                let mean_death_tick = if died_n > 0 {
                    Some(
                        sub.iter()
                            .filter(|r| r.died)
                            .map(|r| r.death_tick as f64)
                            .sum::<f64>()
                            / died_n as f64,
                    )
                } else {
                    None
                };
                arm_map.insert(
                    arm_name.to_string(),
                    json!({
                        "n_trials": sub.len(),
                        "reached_n": reached_n,
                        "first_passage_frac": reached_n as f64 / n,
                        "reached_fed_n": reached_fed_n,
                        "reached_fed_frac": reached_fed_n as f64 / n,
                        "mean_first_passage_tick": mean_fp_tick,
                        "mean_signed_progress_m": sub.iter().map(|r| r.signed_progress_m).sum::<f64>() / n,
                        "mean_ingested": sub.iter().map(|r| r.ingested).sum::<f64>() / n,
                        "mean_end_reserve_c": sub.iter().map(|r| r.end_reserve_c).sum::<f64>() / n,
                        "mean_last_live_nodes": sub.iter().map(|r| r.last_live_nodes).sum::<f64>() / n,
                        "alive_frac": sub.iter().filter(|r| r.alive).count() as f64 / n,
                        "died_frac": died_n as f64 / n,
                        "death_causes": death_causes,
                        "encysted_frac": sub.iter().filter(|r| r.encysted).count() as f64 / n,
                        "exited_cell_frac": sub.iter().filter(|r| r.exited_cell).count() as f64 / n,
                        "mean_death_tick": mean_death_tick,
                        "audit_all_ok": sub.iter().all(|r| r.audit_ok),
                    }),
                );
            }
            by_dist.insert(format!("d_{d_m}"), Value::Object(arm_map));
        }
        json!({
            "top_shelf_cell": top_c,
            "iso_audit_ok": iso_audit_ok,
            "horizon_ticks": 1200,
            "by_distance": Value::Object(by_dist),
        })
        } else {
            json!({ "skipped": "no_shelf_cells" })
        }
    } else {
        Value::Null
    };

    let gate2a_census = if exp4_only {
        let m = w0.life.metrics();
        let prev0 = w0.live_viral_prevalence();
        let ing = m.ingested as f64;
        let ing_frac = ing / (ing + m.gross_fixed as f64).max(1.0);
        let (canon_diag, canon_tel) = sim_life::taxis_assay_cohort_opts(
            orgs,
            tier,
            &cohort_idx,
            seed,
            1.0,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
        );
        let mut strata: Vec<(f64, usize)> = orgs
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o.land.is_none()
                    && !o.sessile_anchored
                    && o.nodes >= 3
                    && o.expr.muscle >= 0.08
                    && o.expr.neural > 0.02
            })
            .map(|(i, o)| (o.expr.muscle * o.expr.neural, i))
            .collect();
        let mut strata_tier = 1usize;
        if strata.len() < 4 {
            strata_tier = 3;
            strata = orgs
                .iter()
                .enumerate()
                .filter(|(_, o)| {
                    o.land.is_none()
                        && !o.sessile_anchored
                        && o.nodes >= 3
                        && o.expr.muscle > 0.0
                        && o.expr.neural > 0.0
                })
                .map(|(i, o)| (o.expr.muscle * o.expr.neural, i))
                .collect();
        }
        strata.sort_unstable_by(|&(sa, ia), &(sb, ib)| {
            sb.total_cmp(&sa)
                .then_with(|| orgs[ib].nodes.cmp(&orgs[ia].nodes))
                .then_with(|| orgs[ia].id.cmp(&orgs[ib].id))
        });
        strata.truncate(32);
        let strata_idx: Vec<usize> = strata.into_iter().map(|(_, i)| i).collect();
        let (str_diag, str_tel) = sim_life::taxis_assay_cohort_opts(
            orgs,
            strata_tier,
            &strata_idx,
            seed,
            1.0,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
        );
        let str_nf = strata_idx.len().max(1) as f64;
        let str_mean_mus = strata_idx.iter().map(|&i| orgs[i].expr.muscle).sum::<f64>() / str_nf;
        let str_mean_neu = strata_idx.iter().map(|&i| orgs[i].expr.neural).sum::<f64>() / str_nf;
        let str_mean_nodes = strata_idx.iter().map(|&i| orgs[i].nodes as f64).sum::<f64>() / str_nf;
        let max_nodes = orgs.iter().map(|o| o.nodes).max().unwrap_or(0);
        json!({
            "population": orgs.len(),
            "max_nodes": max_nodes,
            "isolated_clades": m.isolated_clades,
            "disparity": m.disparity,
            "neural_variance": m.neural_variance,
            "autotroph_count": m.autotroph_count,
            "heterotroph_count": m.heterotroph_count,
            "ingested": m.ingested,
            "gross_fixed": m.gross_fixed,
            "ingested_fraction": ing_frac,
            "live_viral_prevalence": prev0.live_prevalence,
            "live_infected": prev0.live_infected,
            "live_population": prev0.live_population,
            "dormant_infected": prev0.dormant_infected,
            "canonical_taxis": { "diag": canon_diag, "tel": canon_tel },
            "stratified_muscle_neural_taxis": {
                "strata_tier": strata_tier,
                "cohort_n": strata_idx.len(),
                "mean_muscle": str_mean_mus,
                "mean_neural": str_mean_neu,
                "mean_nodes": str_mean_nodes,
                "diag": str_diag,
                "tel": str_tel,
            }
        })
    } else {
        Value::Null
    };

    let mut report = match json!({
        "tick": w0.tick,
        "seed": seed,
        "exp1_plasticity_2x2": exp1,
        "exp2_surface_trap_and_motor_replay": exp2,
        "exp3_dark_bed_heterotroph_invasion": exp3,
        "template_kinematics": template_kinematics,
        "exp4_within_body_crossover": exp4,
        "exp4_truncating_salvage": exp4_trunc,
        "exp4_virus_free_crossover": exp4_vf,
        "exp4_first_passage_probe": exp4_first_passage_probe,
    }) {
        Value::Object(m) => m,
        _ => unreachable!(),
    };
    if exp4_only {
        report.insert("gate2a_census".to_string(), gate2a_census);
    }
    Value::Object(report)
}

fn validate_dissect_arm(
    suite: &str,
    mode: &str,
    arm: &str,
    a: &Value,
    is_baseline: bool,
    errs: &mut Vec<String>,
) {
    let label = format!("{suite}/{mode}/{arm}");
    if a["ticks_completed"].as_u64() != Some(4000) {
        errs.push(format!("{label}: ticks_completed={}", a["ticks_completed"]));
    }
    if a["init_audit_ok"].as_bool() != Some(true) {
        errs.push(format!("{label}: init_audit_ok={}", a["init_audit_ok"]));
    }
    if a["audit_all_ok"].as_bool() != Some(true) {
        errs.push(format!("{label}: audit_all_ok={}", a["audit_all_ok"]));
    }
    if a["organic_budget_residual"].as_i64() != Some(0) {
        errs.push(format!(
            "{label}: organic_budget_residual={}",
            a["organic_budget_residual"]
        ));
    }
    let seeded = a["seeded"].as_u64();
    let expected = a["expected_founders"].as_u64();
    if is_baseline {
        if seeded != Some(0) || expected != Some(0) {
            errs.push(format!(
                "{label}: baseline must have 0 founders (seeded={seeded:?}, expected={expected:?})"
            ));
        }
    } else {
        match (seeded, expected) {
            (Some(s), Some(e)) if e > 0 && s == e => {}
            _ => errs.push(format!(
                "{label}: treatment founder mismatch (seeded={seeded:?}, expected={expected:?})"
            )),
        }
    }
    let c_alive = a["clade_alive"].as_u64();
    let c_fnd = a["clade_living_founders"].as_u64();
    let c_desc = a["clade_living_descendants"].as_u64();
    match (c_alive, c_fnd, c_desc) {
        (Some(al), Some(fnd), Some(desc)) if fnd + desc == al => {}
        _ => errs.push(format!(
            "{label}: living clade mismatch alive={c_alive:?} founders={c_fnd:?} desc={c_desc:?}"
        )),
    }
    let rep = a["clade_viral_replication_atp_uj"].as_i64().unwrap_or(-1);
    let imm = a["clade_immune_atp_uj"].as_i64().unwrap_or(-1);
    let tot = a["clade_total_patho_atp_uj"].as_i64().unwrap_or(-2);
    if rep < 0 || imm < 0 || rep + imm != tot {
        errs.push(format!("{label}: ATP mismatch rep={rep} imm={imm} tot={tot}"));
    }
}

fn validate_dissect_report(out: &Value) -> Vec<String> {
    let mut errs = Vec::new();
    for mname in [
        "endemic_remainder_salvage",
        "endemic_truncating_salvage",
        "matched_virus_free",
    ] {
        for arm in [
            "baseline",
            "static_benthic_het",
            "motile_benthic_het_pos",
            "motile_benthic_het_neg",
        ] {
            let a = &out["exp3_dark_bed_heterotroph_invasion"][mname][arm];
            validate_dissect_arm("exp3", mname, arm, a, arm == "baseline", &mut errs);
        }
    }
    for kname in [
        "exp4_within_body_crossover",
        "exp4_truncating_salvage",
        "exp4_virus_free_crossover",
    ] {
        for arm in [
            "motor_off_uniform",
            "motor_on_uniform",
            "motor_on_blind_uniform",
            "motor_off_patchy",
            "motor_on_intact_patchy",
            "motor_on_blind_patchy",
            "motor_on_reversed_patchy",
        ] {
            let a = &out[kname][arm];
            validate_dissect_arm("exp4", kname, arm, a, false, &mut errs);
        }
    }
    let probe = &out["exp4_first_passage_probe"];
    if !probe.is_object() || !probe["skipped"].is_null() {
        errs.push(format!(
            "exp4_first_passage_probe invalid or skipped: {}",
            probe["skipped"]
        ));
    } else {
        if probe["iso_audit_ok"].as_bool() != Some(true) {
            errs.push(format!(
                "exp4_first_passage_probe: iso_audit_ok={}",
                probe["iso_audit_ok"]
            ));
        }
        match probe["by_distance"].as_object() {
            Some(by_d) => {
                for dist_k in ["d_0.15", "d_0.25", "d_0.375"] {
                    match by_d.get(dist_k) {
                        Some(dval) => {
                            for arm in ["motor_off", "intact", "blind", "reversed"] {
                                let aval = &dval[arm];
                                let nt = aval["n_trials"].as_u64().unwrap_or(0);
                                let aok = aval["audit_all_ok"].as_bool();
                                if nt == 0 || aok != Some(true) {
                                    errs.push(format!(
                                        "exp4_first_passage_probe/{dist_k}/{arm}: n_trials={nt} audit_all_ok={aok:?}"
                                    ));
                                }
                            }
                        }
                        None => errs.push(format!(
                            "exp4_first_passage_probe: missing required distance {dist_k}"
                        )),
                    }
                }
            }
            None => errs.push("exp4_first_passage_probe: missing or invalid by_distance".to_string()),
        }
    }
    errs
}

fn collect_lineage_subs(arena: &sim_patho::strain::StrainArena) -> Vec<[u32; 2]> {
    let mut lineage_subs = Vec::new();
    for st in arena.extant_strains() {
        if st.key_substitutions > 0 || st.neutral_substitutions > 0 {
            lineage_subs.push([st.key_substitutions, st.neutral_substitutions]);
        }
    }
    lineage_subs
}

fn anchor_adhesion_census_json(orgs: &[sim_life::Organism], w: &World) -> Value {
    let sea = w.geo.sea_level_m(w.tick);
    let one_node_anchored = orgs.iter().filter(|o| o.nodes == 1 && o.sessile_anchored).count();
    let two_node_anchored = orgs.iter().filter(|o| o.nodes == 2 && o.sessile_anchored).count();
    let multi_node_anchored = orgs.iter().filter(|o| o.nodes >= 3 && o.sessile_anchored).count();
    let total_anchored = orgs.iter().filter(|o| o.sessile_anchored).count();
    let unanchored_modal_count = orgs
        .iter()
        .filter(|o| !o.sessile_anchored && o.modal_sway.is_some())
        .count();
    let anchored_modal_count = orgs
        .iter()
        .filter(|o| o.sessile_anchored && o.modal_sway.is_some())
        .count();
    let mut wet_total = 0usize;
    let mut adh_ge_003 = 0usize;
    let mut adh_ge_005 = 0usize;
    let mut adh_ge_015 = 0usize;
    let mut adh_ge_042 = 0usize;
    let mut root_adh_gt_0 = 0usize;
    let mut root_clr_le_005 = 0usize;
    let mut root_clr_le_1um = 0usize;
    let mut z_above_bed_le_015 = 0usize;
    let mut adh_ge_003_and_z_le_015 = 0usize;
    let mut wet_latch_eligible = 0usize;
    let mut max_abs_mode_q = 0.0f64;
    let mut max_tip_disp_m = 0.0f64;
    for o in orgs {
        if o.sessile_anchored {
            if let Some(ref flora) = o.modal_sway {
                for &qm in &flora.q {
                    if qm.is_finite() {
                        max_abs_mode_q = max_abs_mode_q.max(qm.abs());
                    }
                }
                let td = flora.node_displacement(flora.tip_index());
                let tmag = libm::sqrt(td[0] * td[0] + td[1] * td[1] + td[2] * td[2]);
                if tmag.is_finite() {
                    max_tip_disp_m = max_tip_disp_m.max(tmag);
                }
            }
        }
        if o.land.is_none() {
            let cell_i = o.cell % CELLS;
            let elev = w.geo.elevation_m(cell_i, w.tick);
            if elev.is_finite() && sea.is_finite() && elev < sea {
                wet_total += 1;
                let z_above_bed = o.position[2] - elev;
                if o.expr.adhesion >= 0.03 {
                    adh_ge_003 += 1;
                }
                if o.expr.adhesion >= 0.05 {
                    adh_ge_005 += 1;
                }
                if o.expr.adhesion >= 0.15 {
                    adh_ge_015 += 1;
                }
                if o.expr.adhesion >= 0.42 {
                    adh_ge_042 += 1;
                }
                let root_adh = o
                    .graph
                    .nodes
                    .first()
                    .map_or(0.0, |nd| nd.tissue[sim_life::development::tissue::ADH]);
                if root_adh > 0.0 && o.expr.adhesion > 0.0 {
                    root_adh_gt_0 += 1;
                }
                let (z_root, r_root) =
                    if !o.mechanics.pos.is_empty() && !o.mechanics.radii.is_empty() {
                        (o.mechanics.pos[0][2], o.mechanics.radii[0])
                    } else {
                        (o.position[2], o.root_r_p_fast())
                    };
                let root_clr = sim_life::exact_bed_clearance_m(z_root, r_root, elev);
                let root_contact_005 = root_clr.is_finite() && root_clr <= 0.005;
                if root_contact_005 {
                    root_clr_le_005 += 1;
                }
                let root_contact_1um = root_clr.is_finite() && root_clr <= 1.0e-6;
                if root_contact_1um {
                    root_clr_le_1um += 1;
                }
                if z_above_bed <= 0.15 {
                    z_above_bed_le_015 += 1;
                    if o.expr.adhesion >= 0.03 {
                        adh_ge_003_and_z_le_015 += 1;
                    }
                }
                if !o.sessile_anchored && root_contact_1um {
                    let mut env_c = sim_life::EnvCell::default();
                    env_c.elevation_m = elev;
                    env_c.sea_level_m = sea;
                    env_c.current_uv = w.geo.ocean_current_uv(cell_i);
                    if sim_life::holdfast_wet_load_ratio(o, &env_c)
                        .is_some_and(|(f_max, ratio)| f_max > 0.0 && ratio <= 1.0)
                    {
                        wet_latch_eligible += 1;
                    }
                }
            }
        }
    }
    json!({
        "one_node_anchored": one_node_anchored,
        "two_node_anchored": two_node_anchored,
        "multi_node_anchored": multi_node_anchored,
        "total_anchored": total_anchored,
        "anchor_partition_matches": one_node_anchored + two_node_anchored + multi_node_anchored == total_anchored,
        "unanchored_modal_count": unanchored_modal_count,
        "anchored_modal_count": anchored_modal_count,
        "max_abs_mode_q": max_abs_mode_q,
        "max_tip_disp_m": max_tip_disp_m,
        "wet_adhesion_joint": {
            "wet_total": wet_total,
            "adh_ge_003": adh_ge_003,
            "adh_ge_005": adh_ge_005,
            "adh_ge_015": adh_ge_015,
            "adh_ge_042": adh_ge_042,
            "root_adh_gt_0": root_adh_gt_0,
            "root_clr_le_005": root_clr_le_005,
            "root_clr_le_1um": root_clr_le_1um,
            "z_above_bed_le_015": z_above_bed_le_015,
            "adh_ge_003_and_z_le_015": adh_ge_003_and_z_le_015,
            "wet_latch_eligible": wet_latch_eligible,
        }
    })
}

fn quantiles_f64(mut vals: Vec<f64>) -> Value {
    vals.retain(|x| x.is_finite());
    if vals.is_empty() {
        return json!({ "n": 0, "mean": Value::Null, "p10": Value::Null, "p50": Value::Null, "p90": Value::Null, "min": Value::Null, "max": Value::Null });
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / n as f64;
    let q = |p: f64| vals[((n - 1) as f64 * p).round() as usize];
    json!({
        "n": n,
        "mean": mean,
        "p10": q(0.10),
        "p50": q(0.50),
        "p90": q(0.90),
        "min": vals[0],
        "max": vals[n - 1],
    })
}

#[derive(Default)]
struct MutateCensusBucket {
    draws: u64,
    mutated_true: u64,
    mus_ge_008: u64,
    neu_gt_002: u64,
    gut_ge_005: u64,
    adh_ge_003: u64,
    loci_len_inc: u64,
    joint_mus008_neu002: u64,
    gained_locus_neu_gt_002: u64,
    gained_locus_neu_le_002: u64,
}

impl MutateCensusBucket {
    fn to_json(&self) -> Value {
        let d = self.draws.max(1) as f64;
        json!({
            "draws": self.draws,
            "mutated_true": self.mutated_true,
            "mus_ge_008": self.mus_ge_008,
            "neu_gt_002": self.neu_gt_002,
            "gut_ge_005": self.gut_ge_005,
            "adh_ge_003": self.adh_ge_003,
            "loci_len_inc": self.loci_len_inc,
            "joint_mus008_neu002": self.joint_mus008_neu002,
            "gained_locus_neu_gt_002": self.gained_locus_neu_gt_002,
            "gained_locus_neu_le_002": self.gained_locus_neu_le_002,
            "rate_mus_ge_008": self.mus_ge_008 as f64 / d,
            "rate_neu_gt_002": self.neu_gt_002 as f64 / d,
            "rate_gut_ge_005": self.gut_ge_005 as f64 / d,
            "rate_adh_ge_003": self.adh_ge_003 as f64 / d,
            "rate_loci_len_inc": self.loci_len_inc as f64 / d,
            "rate_joint_mus008_neu002": self.joint_mus008_neu002 as f64 / d,
        })
    }
}

fn run_step1_probe(ckpt_dir: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out)?;
    let seeds = [20261126u64, 20261127, 20261128, 20261129, 20261130];
    let mut unpacked_worlds: Vec<(u64, World, world_server::history::UnpackedWorld)> = Vec::new();
    for sd in seeds {
        let p = ckpt_dir.join(format!("pilot_{sd}_40000.gnsz"));
        let bytes = fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        let u = unpack_with_provenance(&bytes)?;
        let w = u.world.clone();
        let unanch_modal = w
            .life
            .organisms
            .iter()
            .filter(|o| !o.sessile_anchored && o.modal_sway.is_some())
            .count();
        let modal_cnt = w
            .life
            .organisms
            .iter()
            .filter(|o| o.modal_sway.is_some())
            .count();
        ensure!(unanch_modal == 0, "seed {sd}: unanchored_modal_count={unanch_modal}");
        ensure!(modal_cnt == 0, "seed {sd}: modal_sway={modal_cnt} expected 0");
        ensure!(w.ledger.totals() == w.initial, "seed {sd}: nonzero ledger drift on unpack");
        unpacked_worlds.push((sd, w, u));
    }

    // Probe 3: All-5-Seed Carbon, O2, Adhesion & Buoyancy Breakdown
    let mut probe3_seeds = Vec::new();
    for (sd, w, u) in &unpacked_worlds {
        let aa = anchor_adhesion_census_json(&w.life.organisms, w);
        let sea = w.geo.sea_level_m(w.tick);
        let orgs = &w.life.organisms;
        let mut loci_2 = 0usize;
        let mut loci_3 = 0usize;
        let mut loci_ge4 = 0usize;
        let mut muscles = Vec::with_capacity(orgs.len());
        let mut neurals = Vec::with_capacity(orgs.len());
        let mut guts = Vec::with_capacity(orgs.len());
        let mut photos = Vec::with_capacity(orgs.len());
        let mut adhesions = Vec::with_capacity(orgs.len());
        let mut structures = Vec::with_capacity(orgs.len());
        let mut biomasses = Vec::with_capacity(orgs.len());
        let mut atps = Vec::with_capacity(orgs.len());
        let mut densities = Vec::with_capacity(orgs.len());
        let mut wet_depths = Vec::with_capacity(orgs.len());
        let mut occupied_cells = std::collections::BTreeSet::new();
        for o in orgs {
            match o.genome.loci.len() {
                0..=2 => loci_2 += 1,
                3 => loci_3 += 1,
                _ => loci_ge4 += 1,
            }
            muscles.push(o.expr.muscle);
            neurals.push(o.expr.neural);
            guts.push(o.expr.gut);
            photos.push(o.expr.photo);
            adhesions.push(o.expr.adhesion);
            structures.push(o.expr.structure);
            biomasses.push(o.biomass as f64);
            atps.push(o.atp_uj as f64);
            densities.push(o.live_density_kg_m3());
            let c = o.cell % CELLS;
            occupied_cells.insert(c);
            let elev = w.geo.elevation_m(c, w.tick);
            if o.land.is_none() && elev < sea {
                wet_depths.push(sea - o.position[2]);
            }
        }
        let mut wet_o2 = Vec::new();
        let mut anoxic_o2_zero = 0usize;
        let mut shelf_det = Vec::new();
        for c in 0..CELLS {
            let elev = w.geo.elevation_m(c, w.tick);
            if elev < sea {
                let o2 = w.ocean_chem.o2()[c];
                if o2 == 0 {
                    anoxic_o2_zero += 1;
                }
                wet_o2.push(o2 as f64);
                if elev > -10.0 && elev < sea - 0.1 {
                    shelf_det.push(w.life.bed_detritus(c) as f64);
                }
            }
        }
        let occ_det: Vec<f64> = occupied_cells
            .iter()
            .map(|&c| w.life.bed_detritus(c) as f64)
            .collect();
        probe3_seeds.push(json!({
            "seed": sd,
            "tick": w.tick,
            "format_version": u.format_version,
            "provenance_notes": u.provenance_notes,
            "zero_drift": w.ledger.totals() == w.initial,
            "population": orgs.len(),
            "loci_counts": { "loci_2": loci_2, "loci_3": loci_3, "loci_ge4": loci_ge4 },
            "anchor_adhesion": aa,
            "tissues": {
                "muscle": quantiles_f64(muscles),
                "neural": quantiles_f64(neurals),
                "gut": quantiles_f64(guts),
                "photo": quantiles_f64(photos),
                "adhesion": quantiles_f64(adhesions),
                "structure": quantiles_f64(structures),
            },
            "energetics_buoyancy": {
                "biomass": quantiles_f64(biomasses),
                "atp_uj": quantiles_f64(atps),
                "density_kg_m3": quantiles_f64(densities),
                "wet_depth_m": quantiles_f64(wet_depths),
            },
            "ocean_o2_wet": {
                "wet_cells": wet_o2.len(),
                "anoxic_o2_zero": anoxic_o2_zero,
                "anoxic_frac": anoxic_o2_zero as f64 / wet_o2.len().max(1) as f64,
                "quantiles": quantiles_f64(wet_o2),
            },
            "bed_detritus": {
                "occupied_cells": quantiles_f64(occ_det),
                "shelf_cells": quantiles_f64(shelf_det),
                "cell_pom_total": w.life.cell_pom().iter().sum::<i64>(),
                "cell_labile_total": w.life.cell_labile().iter().sum::<i64>(),
            },
            "viral_prevalence": w.live_viral_prevalence().live_prevalence,
        }));
    }
    save(out, "probe3_all_seeds.json", &probe3_seeds)?;
    eprintln!("[step1-probe] probe3 done");

    // Probe 1a: 1-Step `sim_life::mutate` Accessibility Census (100 deterministic draws per live org across all 5 seeds)
    let mut b_all = MutateCensusBucket::default();
    let mut b_l2 = MutateCensusBucket::default();
    let mut b_l3 = MutateCensusBucket::default();
    let mut b_l4 = MutateCensusBucket::default();
    let mut b_s2 = MutateCensusBucket::default();
    for (sd, w, _) in &unpacked_worlds {
        for (idx, o) in w.life.organisms.iter().enumerate() {
            let plen = o.genome.loci.len();
            let is_s2 = !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08;
            for m in 0..100u64 {
                let mut g = o.genome.clone();
                let child_id = o
                    .id
                    .wrapping_mul(10_000)
                    .wrapping_add((idx as u64) * 100 + m);
                let mut_ok = sim_life::development::mutate(
                    &mut g,
                    *sd ^ 0x51A7_1B0B,
                    w.tick + 1 + m,
                    child_id,
                    1.0,
                );
                let ex = sim_life::development::express(&g);
                let gained = g.loci.len() > plen;
                let mus = ex.muscle >= 0.08;
                let neu = ex.neural > 0.02;
                let gut = ex.gut >= 0.05;
                let adh = ex.adhesion >= 0.03;
                let joint = mus && neu;
                let rec = |b: &mut MutateCensusBucket| {
                    b.draws += 1;
                    if mut_ok {
                        b.mutated_true += 1;
                    }
                    if mus {
                        b.mus_ge_008 += 1;
                    }
                    if neu {
                        b.neu_gt_002 += 1;
                    }
                    if gut {
                        b.gut_ge_005 += 1;
                    }
                    if adh {
                        b.adh_ge_003 += 1;
                    }
                    if gained {
                        b.loci_len_inc += 1;
                        if neu {
                            b.gained_locus_neu_gt_002 += 1;
                        } else {
                            b.gained_locus_neu_le_002 += 1;
                        }
                    }
                    if joint {
                        b.joint_mus008_neu002 += 1;
                    }
                };
                rec(&mut b_all);
                match plen {
                    0..=2 => rec(&mut b_l2),
                    3 => rec(&mut b_l3),
                    _ => rec(&mut b_l4),
                }
                if is_s2 {
                    rec(&mut b_s2);
                }
            }
        }
    }
    let probe1a = json!({
        "mutation_rate_cond": 1.0,
        "all": b_all.to_json(),
        "parent_loci_2": b_l2.to_json(),
        "parent_loci_3": b_l3.to_json(),
        "parent_loci_ge4": b_l4.to_json(),
        "parent_stage2_nodes3_mus008": b_s2.to_json(),
    });
    save(out, "probe1a_mutate_census.json", &probe1a)?;
    eprintln!("[step1-probe] probe1a done");

    // Probe 1b: 8,000-tick Continuation Counterfactual (`40k -> 48k`, baseline vs neutral single-locus duplication on top 32 free multi-node)
    let mut probe1b = Vec::new();
    for sd in [20261126u64, 20261130] {
        let base_w = unpacked_worlds
            .iter()
            .find(|(s, _, _)| *s == sd)
            .map(|(_, w, _)| w)
            .expect("seed world loaded");
        let run_cont = |apply_dup: bool| -> Result<Value> {
            let mut w = base_w.clone();
            let mut duplicated_count = 0usize;
            if apply_dup {
                let mut cands: Vec<(bool, f64, u64, usize)> = w
                    .life
                    .organisms
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| !o.sessile_anchored && o.nodes >= 2 && !o.genome.loci.is_empty())
                    .map(|(i, o)| {
                        (
                            o.nodes >= 3 && o.expr.muscle >= 0.08,
                            o.expr.muscle,
                            o.id,
                            i,
                        )
                    })
                    .collect();
                cands.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| b.1.total_cmp(&a.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                for (rank, (_, _, _, idx)) in cands.into_iter().take(32).enumerate() {
                    let o = &mut w.life.organisms[idx];
                    if let Some(mut cloned_locus) = o.genome.loci.last().cloned() {
                        cloned_locus.innovation = 10_000_000u32
                            .saturating_add((o.genome.loci.len() as u32) * 1_000)
                            .saturating_add(rank as u32);
                        o.genome.loci.push(cloned_locus);
                        o.expr = sim_life::development::express(&o.genome);
                        o.brain.forebrain = sim_life::brain::PredictiveForebrain::from_genome(&o.genome);
                        duplicated_count += 1;
                    }
                }
                sim(w.audit())?;
            }
            w.life.track_stroke_telemetry = true;
            w.life.track_ecology_ledger = true;
            w.patho_clade_log = Some(BTreeMap::new());
            let mut funnel = D5bFunnelTracker::new(&w);
            for t in 1..=8_000u64 {
                sim(w.step())?;
                funnel.observe_tick(&w, w.tick);
                let _ = t;
            }
            sim(w.audit())?;
            let end_tick = w.tick;
            let funnel_json = funnel.finalize(&w, end_tick);
            let motile_ge08 = w
                .life
                .organisms
                .iter()
                .filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08)
                .count();
            let neural_gt01 = w
                .life
                .organisms
                .iter()
                .filter(|o| o.expr.neural > 0.01)
                .count();
            Ok(json!({
                "seed": sd,
                "dup_counterfactual": apply_dup,
                "duplicated_count": duplicated_count,
                "end_tick": w.tick,
                "population": w.life.organisms.len(),
                "motile_ge08": motile_ge08,
                "neural_gt01": neural_gt01,
                "predation_deaths": w.life.predation_deaths,
                "zero_drift": w.ledger.totals() == w.initial,
                "anchor_adhesion": anchor_adhesion_census_json(&w.life.organisms, &w),
                "funnel": funnel_json,
            }))
        };
        let (base_res, dup_res) = std::thread::scope(|sc| {
            let h1 = sc.spawn(|| -> Result<Value> {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .stack_size(8 * 1024 * 1024)
                    .build()?;
                pool.install(|| run_cont(false))
            });
            let h2 = sc.spawn(|| -> Result<Value> {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .stack_size(8 * 1024 * 1024)
                    .build()?;
                pool.install(|| run_cont(true))
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        probe1b.push(json!({
            "seed": sd,
            "baseline": base_res?,
            "dup_counterfactual": dup_res?,
        }));
    }
    save(out, "probe1b_continuation_8k.json", &probe1b)?;
    eprintln!("[step1-probe] probe1b done");

    // Probe 2: Viral Regime Matrix (`exp4` 4k ticks on 20261126 & 20261130 + full 60k Gate 2C `viral-fork` on 20261126)
    let w26 = &unpacked_worlds[0].1;
    let w30 = &unpacked_worlds[4].1;
    let arms: [(&str, Option<f64>); 2] = [
        ("arm_c32_prod", None),
        ("arm_c32_h065", Some(0.065)),
    ];
    let mut probe2_arms = Vec::new();
    for &(arm_name, h_cap) in &arms {
        let include_vf = arm_name == "arm_c32_prod";
        let exp4_26 = dissect_step1q_probe(w26, true, include_vf, h_cap, 4_000, false);
        let exp4_30 = dissect_step1q_probe(w30, true, include_vf, h_cap, 4_000, false);
        eprintln!("[step1-probe] probe2 {arm_name} exp4 done, starting 60k viral-fork");
        let v_fname = format!("viral_2c_{arm_name}.json");
        let (_, v_report, upd) =
            run_viral_2c_inner_ext(w26, out, out, h_cap, &v_fname, false)?;
        let summarize_arm = |exp: &Value, arm_key: &str| -> Value {
            let a = &exp["exp4_within_body_crossover"][arm_key];
            json!({
                "clade_alive": a["clade_alive"],
                "descendants_ever": a["descendants_ever"],
                "total_ingested_clade": a["total_ingested_clade"],
                "viral_lysis_deaths": a["viral_lysis_deaths"],
                "mean_patho_burden": a["mean_patho_burden"],
            })
        };
        let vf_ref = |exp: &Value| -> Value {
            if include_vf {
                let a = &exp["exp4_virus_free_crossover"]["motor_on_intact_patchy"];
                json!({
                    "clade_alive": a["clade_alive"],
                    "descendants_ever": a["descendants_ever"],
                    "total_ingested_clade": a["total_ingested_clade"],
                    "viral_lysis_deaths": a["viral_lysis_deaths"],
                })
            } else {
                Value::Null
            }
        };
        let arm_val = json!({
            "arm": arm_name,
            "cadence_ticks": sim_world::PATHO_HOST_CADENCE_TICKS,
            "hijack_cap": h_cap,
            "viral_2c_file": v_fname,
            "exp4_20261126": {
                "motor_on_intact_patchy": summarize_arm(&exp4_26, "motor_on_intact_patchy"),
                "motor_off_patchy": summarize_arm(&exp4_26, "motor_off_patchy"),
                "motor_on_uniform": summarize_arm(&exp4_26, "motor_on_uniform"),
                "patchy_motor_on_minus_off": exp4_26["exp4_within_body_crossover"]["patchy_motor_on_minus_off"],
                "virus_free_intact_patchy": vf_ref(&exp4_26),
            },
            "exp4_20261130": {
                "motor_on_intact_patchy": summarize_arm(&exp4_30, "motor_on_intact_patchy"),
                "motor_off_patchy": summarize_arm(&exp4_30, "motor_off_patchy"),
                "motor_on_uniform": summarize_arm(&exp4_30, "motor_on_uniform"),
                "patchy_motor_on_minus_off": exp4_30["exp4_within_body_crossover"]["patchy_motor_on_minus_off"],
                "virus_free_intact_patchy": vf_ref(&exp4_30),
            },
            "viral_2c_summary": {
                "natural_prevalence_at_200k": v_report["natural_prevalence_at_200k"],
                "on_host_updates": upd.0,
                "on_field_updates": upd.1,
                "off_host_updates": upd.2,
                "off_field_updates": upd.3,
                "immune_on_persistence": v_report["immune_on"]["persistence_ticks"],
                "immune_on_final_infected": v_report["immune_on"]["final_infected_hosts"],
                "immune_on_final_pop": v_report["immune_on"]["final_population"],
                "immune_on_drift": v_report["immune_on"]["atomic_drift"],
                "immune_off_persistence": v_report["immune_off"]["persistence_ticks"],
                "immune_off_final_infected": v_report["immune_off"]["final_infected_hosts"],
                "immune_off_final_pop": v_report["immune_off"]["final_population"],
                "immune_off_drift": v_report["immune_off"]["atomic_drift"],
            }
        });
        save(out, &format!("probe2_arm_{arm_name}.json"), &arm_val)?;
        eprintln!("[step1-probe] probe2 {arm_name} viral_2c done");
        probe2_arms.push(arm_val);
    }

    let report = json!({
        "ckpt_dir": ckpt_dir.display().to_string(),
        "probe1_supply_and_duplication": {
            "probe1a_mutate_census": probe1a,
            "probe1b_continuation_8k": probe1b,
        },
        "probe2_viral_2x2": probe2_arms,
        "probe3_all_seeds": probe3_seeds,
    });
    save(out, "probe_report.json", &report)?;
    println!("step1-probe saved to {}", out.join("probe_report.json").display());
    Ok(())
}

fn run_part_bc_probe(ckpt_dir: &Path, out: &Path) -> Result<()> {
    use rayon::prelude::*;
    use std::collections::BTreeSet;

    fs::create_dir_all(out)?;
    let seeds = [20261126u64, 20261127, 20261128, 20261129, 20261130];
    let mut unpacked_worlds: Vec<(u64, World, world_server::history::UnpackedWorld)> = Vec::new();
    for sd in seeds {
        let p = ckpt_dir.join(format!("pilot_{sd}_40000.gnsz"));
        let bytes = fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        let u = unpack_with_provenance(&bytes)?;
        let w = u.world.clone();
        let unanch_modal = w
            .life
            .organisms
            .iter()
            .filter(|o| !o.sessile_anchored && o.modal_sway.is_some())
            .count();
        ensure!(unanch_modal == 0, "seed {sd}: unanchored_modal_count={unanch_modal}");
        ensure!(w.ledger.totals() == w.initial, "seed {sd}: nonzero ledger drift on unpack");
        unpacked_worlds.push((sd, w, u));
    }
    eprintln!("[part-bc-probe] loaded {} checkpoints cleanly", unpacked_worlds.len());

    // Sub-probe 1A: Part C1 1-birth & 2-birth mutation accessibility across all 5 seeds (rate = 1.0).
    let has_nonzero_raw_cis = |g: &protocol::Genome| -> bool {
        g.loci
            .iter()
            .any(|l| l.neural_cis.iter().flatten().any(|&v| v != 0))
    };
    let eval_cmd = |g: &protocol::Genome| -> (bool, usize, usize) {
        let b = sim_life::brain::PredictiveForebrain::from_genome(g);
        let r_nnz = b.w_reflex.iter().flatten().filter(|&&x| x != 0.0).count();
        let a_nnz = b.w_act.iter().flatten().filter(|&&x| x != 0.0).count();
        (r_nnz > 0 || a_nnz > 0, r_nnz, a_nnz)
    };

    #[derive(Default)]
    struct OneBirthAcc {
        draws: u64,
        mus_ge_008: u64,
        neu_gt_002: u64,
        stage1_birth_nodes3_mus008: u64,
        raw_cis_opened: u64,
        w_reflex_nnz_gt_0: u64,
        w_act_nnz_gt_0: u64,
        functional_cmd: u64,
        joint_mus_neu_cmd: u64,
    }
    impl OneBirthAcc {
        fn merge(&mut self, o: Self) {
            self.draws += o.draws;
            self.mus_ge_008 += o.mus_ge_008;
            self.neu_gt_002 += o.neu_gt_002;
            self.stage1_birth_nodes3_mus008 += o.stage1_birth_nodes3_mus008;
            self.raw_cis_opened += o.raw_cis_opened;
            self.w_reflex_nnz_gt_0 += o.w_reflex_nnz_gt_0;
            self.w_act_nnz_gt_0 += o.w_act_nnz_gt_0;
            self.functional_cmd += o.functional_cmd;
            self.joint_mus_neu_cmd += o.joint_mus_neu_cmd;
        }
        fn to_json(&self) -> Value {
            let d = self.draws.max(1) as f64;
            json!({
                "draws": self.draws,
                "mus_ge_008": self.mus_ge_008,
                "neu_gt_002": self.neu_gt_002,
                "stage1_birth_nodes3_mus008": self.stage1_birth_nodes3_mus008,
                "raw_cis_opened": self.raw_cis_opened,
                "w_reflex_nnz_gt_0": self.w_reflex_nnz_gt_0,
                "w_act_nnz_gt_0": self.w_act_nnz_gt_0,
                "functional_cmd": self.functional_cmd,
                "joint_mus_neu_cmd": self.joint_mus_neu_cmd,
                "rate_stage1_birth": self.stage1_birth_nodes3_mus008 as f64 / d,
                "rate_raw_cis_opened": self.raw_cis_opened as f64 / d,
                "rate_functional_cmd": self.functional_cmd as f64 / d,
                "rate_joint_mus_neu_cmd": self.joint_mus_neu_cmd as f64 / d,
            })
        }
    }
    #[derive(Default)]
    struct TwoBirthAcc {
        draws: u64,
        parents_tested: u64,
        distinct_parents_2step_joint: u64,
        draws_2step_joint: u64,
        distinct_parents_mus_then_neu_cmd: u64,
        draws_mus_then_neu_cmd: u64,
        distinct_parents_neu_cmd_then_mus: u64,
        draws_neu_cmd_then_mus: u64,
        distinct_parents_cis_first_then_joint: u64,
        draws_cis_first_then_joint: u64,
    }
    impl TwoBirthAcc {
        fn merge(&mut self, o: Self) {
            self.draws += o.draws;
            self.parents_tested += o.parents_tested;
            self.distinct_parents_2step_joint += o.distinct_parents_2step_joint;
            self.draws_2step_joint += o.draws_2step_joint;
            self.distinct_parents_mus_then_neu_cmd += o.distinct_parents_mus_then_neu_cmd;
            self.draws_mus_then_neu_cmd += o.draws_mus_then_neu_cmd;
            self.distinct_parents_neu_cmd_then_mus += o.distinct_parents_neu_cmd_then_mus;
            self.draws_neu_cmd_then_mus += o.draws_neu_cmd_then_mus;
            self.distinct_parents_cis_first_then_joint += o.distinct_parents_cis_first_then_joint;
            self.draws_cis_first_then_joint += o.draws_cis_first_then_joint;
        }
        fn to_json(&self) -> Value {
            json!({
                "draws": self.draws,
                "parents_tested": self.parents_tested,
                "distinct_parents_2step_joint": self.distinct_parents_2step_joint,
                "draws_2step_joint": self.draws_2step_joint,
                "distinct_parents_mus_then_neu_cmd": self.distinct_parents_mus_then_neu_cmd,
                "draws_mus_then_neu_cmd": self.draws_mus_then_neu_cmd,
                "distinct_parents_neu_cmd_then_mus": self.distinct_parents_neu_cmd_then_mus,
                "draws_neu_cmd_then_mus": self.draws_neu_cmd_then_mus,
                "distinct_parents_cis_first_then_joint": self.distinct_parents_cis_first_then_joint,
                "draws_cis_first_then_joint": self.draws_cis_first_then_joint,
            })
        }
    }

    let census_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(6)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let (
        one_all,
        one_l2,
        one_s2,
        parents_all_total,
        parents_all_1step_joint,
        parents_all_1step_cis,
        parents_s2_total,
        parents_s2_1step_joint,
        two_all,
        two_s2,
    ) = census_pool.install(|| {
        let mut t_all = OneBirthAcc::default();
        let mut t_l2 = OneBirthAcc::default();
        let mut t_s2 = OneBirthAcc::default();
        let mut p_all_tot = 0u64;
        let mut p_all_joint = 0u64;
        let mut p_all_cis = 0u64;
        let mut p_s2_tot = 0u64;
        let mut p_s2_joint = 0u64;
        let mut w_all = TwoBirthAcc::default();
        let mut w_s2 = TwoBirthAcc::default();
        for (sd, w, _) in &unpacked_worlds {
            let chunk_res: Vec<_> = w
                .life
                .organisms
                .par_iter()
                .enumerate()
                .map(|(idx, o)| {
                    let mut c_all = OneBirthAcc::default();
                    let mut c_l2 = OneBirthAcc::default();
                    let mut c_s2 = OneBirthAcc::default();
                    let plen = o.genome.loci.len();
                    let is_s2 = !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08;
                    let mut hit_1step_joint = false;
                    let mut hit_1step_cis = false;
                    for m in 0..100u64 {
                        let mut g = o.genome.clone();
                        let child_id = o
                            .id
                            .wrapping_mul(10_000)
                            .wrapping_add((idx as u64) * 100 + m);
                        let _ = sim_life::development::mutate(
                            &mut g,
                            *sd ^ 0x51A7_1B0B,
                            w.tick + 1 + m,
                            child_id,
                            1.0,
                        );
                        let ex = sim_life::development::express(&g);
                        let mus = ex.muscle >= 0.08;
                        let neu = ex.neural > 0.02;
                        let cis_open = has_nonzero_raw_cis(&g);
                        let (cmd, r_nnz, a_nnz) = if neu || g.loci.len() > 2 || cis_open {
                            eval_cmd(&g)
                        } else {
                            (false, 0, 0)
                        };
                        let stage1_birth =
                            mus && sim_life::development::develop(&g, 1.0, 0.0).nodes.len() >= 3;
                        let joint = mus && neu && cmd;
                        if joint {
                            hit_1step_joint = true;
                        }
                        if cis_open {
                            hit_1step_cis = true;
                        }
                        let rec = |b: &mut OneBirthAcc| {
                            b.draws += 1;
                            if mus {
                                b.mus_ge_008 += 1;
                            }
                            if neu {
                                b.neu_gt_002 += 1;
                            }
                            if stage1_birth {
                                b.stage1_birth_nodes3_mus008 += 1;
                            }
                            if cis_open {
                                b.raw_cis_opened += 1;
                            }
                            if r_nnz > 0 {
                                b.w_reflex_nnz_gt_0 += 1;
                            }
                            if a_nnz > 0 {
                                b.w_act_nnz_gt_0 += 1;
                            }
                            if cmd {
                                b.functional_cmd += 1;
                            }
                            if joint {
                                b.joint_mus_neu_cmd += 1;
                            }
                        };
                        rec(&mut c_all);
                        if plen <= 2 {
                            rec(&mut c_l2);
                        }
                        if is_s2 {
                            rec(&mut c_s2);
                        }
                    }

                    let mut t2 = TwoBirthAcc::default();
                    t2.parents_tested = 1;
                    let mut p_2step = false;
                    let mut p_mus_neu = false;
                    let mut p_neu_mus = false;
                    let mut p_cis_first = false;
                    for m in 0..50u64 {
                        t2.draws += 1;
                        let mut g1 = o.genome.clone();
                        let cid1 = o
                            .id
                            .wrapping_mul(100_000)
                            .wrapping_add((idx as u64) * 50 + m);
                        let _ = sim_life::development::mutate(
                            &mut g1,
                            *sd ^ 0x2B17_0001,
                            w.tick + 1 + m,
                            cid1,
                            1.0,
                        );
                        let ex1 = sim_life::development::express(&g1);
                        let cis1 = has_nonzero_raw_cis(&g1);
                        let neu1 = ex1.neural > 0.02;
                        let cmd1 = if neu1 || g1.loci.len() > 2 || cis1 {
                            eval_cmd(&g1).0
                        } else {
                            false
                        };
                        let mus1 = ex1.muscle >= 0.08;

                        let mut g2 = g1;
                        let cid2 = cid1.wrapping_add(5_000_000);
                        let _ = sim_life::development::mutate(
                            &mut g2,
                            *sd ^ 0x2B17_0002,
                            w.tick + 2 + m,
                            cid2,
                            1.0,
                        );
                        let ex2 = sim_life::development::express(&g2);
                        let cis2 = has_nonzero_raw_cis(&g2);
                        let neu2 = ex2.neural > 0.02;
                        let cmd2 = if neu2 || g2.loci.len() > 2 || cis2 {
                            eval_cmd(&g2).0
                        } else {
                            false
                        };
                        let mus2 = ex2.muscle >= 0.08;
                        if mus2 && neu2 && cmd2 {
                            t2.draws_2step_joint += 1;
                            p_2step = true;
                            if mus1 && !(neu1 && cmd1) {
                                t2.draws_mus_then_neu_cmd += 1;
                                p_mus_neu = true;
                            }
                            if (neu1 || cmd1) && !mus1 {
                                t2.draws_neu_cmd_then_mus += 1;
                                p_neu_mus = true;
                            }
                            if cis1 && !(mus1 && neu1 && cmd1) {
                                t2.draws_cis_first_then_joint += 1;
                                p_cis_first = true;
                            }
                        }
                    }
                    if p_2step {
                        t2.distinct_parents_2step_joint = 1;
                    }
                    if p_mus_neu {
                        t2.distinct_parents_mus_then_neu_cmd = 1;
                    }
                    if p_neu_mus {
                        t2.distinct_parents_neu_cmd_then_mus = 1;
                    }
                    if p_cis_first {
                        t2.distinct_parents_cis_first_then_joint = 1;
                    }
                    (
                        c_all,
                        c_l2,
                        c_s2,
                        1u64,
                        u64::from(hit_1step_joint),
                        u64::from(hit_1step_cis),
                        u64::from(is_s2),
                        u64::from(is_s2 && hit_1step_joint),
                        t2,
                        is_s2,
                    )
                })
                .collect();
            for (ca, cl2, cs2, pa, pj, pc, ps2, ps2j, t2, is_s2) in chunk_res {
                t_all.merge(ca);
                t_l2.merge(cl2);
                t_s2.merge(cs2);
                p_all_tot += pa;
                p_all_joint += pj;
                p_all_cis += pc;
                p_s2_tot += ps2;
                p_s2_joint += ps2j;
                if is_s2 {
                    w_s2.merge(TwoBirthAcc {
                        draws: t2.draws,
                        parents_tested: t2.parents_tested,
                        distinct_parents_2step_joint: t2.distinct_parents_2step_joint,
                        draws_2step_joint: t2.draws_2step_joint,
                        distinct_parents_mus_then_neu_cmd: t2.distinct_parents_mus_then_neu_cmd,
                        draws_mus_then_neu_cmd: t2.draws_mus_then_neu_cmd,
                        distinct_parents_neu_cmd_then_mus: t2.distinct_parents_neu_cmd_then_mus,
                        draws_neu_cmd_then_mus: t2.draws_neu_cmd_then_mus,
                        distinct_parents_cis_first_then_joint: t2.distinct_parents_cis_first_then_joint,
                        draws_cis_first_then_joint: t2.draws_cis_first_then_joint,
                    });
                }
                w_all.merge(t2);
            }
        }
        (
            t_all,
            t_l2,
            t_s2,
            p_all_tot,
            p_all_joint,
            p_all_cis,
            p_s2_tot,
            p_s2_joint,
            w_all,
            w_s2,
        )
    });
    eprintln!("[part-bc-probe] Part C1 1-birth & 2-birth accessibility census done");

    // Sub-probe 1B: Paired 8,000-tick continuations (40k -> 48k, NO injected genotypes) on 20261126 & 20261130.
    let cont_8k: Vec<Result<Value>> = std::thread::scope(|sc| {
        let handles: Vec<_> = [0usize, 4usize]
            .into_iter()
            .map(|w_idx| {
                let (sd, base_w, _) = &unpacked_worlds[w_idx];
                sc.spawn(move || -> Result<Value> {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(4)
                        .stack_size(8 * 1024 * 1024)
                        .build()?;
                    pool.install(|| -> Result<Value> {
                        let mut w = base_w.clone();
                        w.life.track_stroke_telemetry = true;
                        w.life.track_ecology_ledger = true;
                        w.patho_clade_log = Some(BTreeMap::new());
                        let init_ids: BTreeSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
                        let att0 = w.life.pred_attempts;
                        let con0 = w.life.pred_contacts;
                        let pen0 = w.life.pred_penetrations;
                        let bit0 = w.life.pred_bites;
                        let pdeath0 = w.life.predation_deaths;
                        let mut funnel = D5bFunnelTracker::new(&w);
                        let mut every_tick_bite_eligible = 0u64;
                        let mut every_tick_action2_gt_0 = 0u64;
                        let mut max_unanchored_modal_seen = 0usize;
                        let mut max_total_anchored_seen = 0usize;
                        let mut max_anchored_modal_seen = 0usize;
                        let mut anchored_ever_ids = BTreeSet::new();
                        let mut natural_anchored_new_ids = BTreeSet::new();
                        let mut first_bite_replay: Option<Value> = None;

                        for _step in 1..=8_000u64 {
                            let pre_snap = if first_bite_replay.is_none()
                                && w.life.organisms.iter().any(|o| {
                                    o.land.is_none()
                                        && o.biomass > 0
                                        && o.expr.gut >= 0.06
                                        && o.expr.muscle >= 0.04
                                        && o.expr.neural > 1e-4
                                        && o.atp_uj >= 8_000
                                })
                            {
                                Some((w.life.pred_bites, w.clone()))
                            } else {
                                None
                            };

                            sim(w.step())?;
                            funnel.observe_tick(&w, w.tick);

                            if let Some((prev_b, mut w_zero)) = pre_snap {
                                if w.life.pred_bites > prev_b && first_bite_replay.is_none() {
                                    for o in &mut w_zero.life.organisms {
                                        o.action_vec[2] = 0.0;
                                        o.brain.w_reflex[2] = [0.0; sim_life::brain::N_AFF];
                                        o.brain.w_act[2] = [0.0; sim_life::brain::N_LAT];
                                        o.brain.elig_reflex[2] = [0.0; sim_life::brain::N_AFF];
                                        o.brain.elig_act[2] = [0.0; sim_life::brain::N_LAT];
                                    }
                                    sim(w_zero.step())?;
                                    first_bite_replay = Some(json!({
                                        "tick": w.tick,
                                        "bites_before": prev_b,
                                        "bites_after_intact": w.life.pred_bites,
                                        "bites_after_zero_cmd": w_zero.life.pred_bites,
                                        "zero_cmd_bite_removed": w_zero.life.pred_bites == prev_b,
                                    }));
                                }
                            }

                            let mut unanch_mod = 0usize;
                            let mut anch_tot = 0usize;
                            let mut anch_mod = 0usize;
                            for o in &w.life.organisms {
                                if o.action_vec[2] > 0.0 {
                                    every_tick_action2_gt_0 += 1;
                                }
                                if o.is_live_bite_eligible() {
                                    every_tick_bite_eligible += 1;
                                }
                                if o.sessile_anchored {
                                    anch_tot += 1;
                                    anchored_ever_ids.insert(o.id);
                                    if !init_ids.contains(&o.id) {
                                        natural_anchored_new_ids.insert(o.id);
                                    }
                                    if o.modal_sway.is_some() {
                                        anch_mod += 1;
                                    }
                                } else if o.modal_sway.is_some() {
                                    unanch_mod += 1;
                                }
                            }
                            max_unanchored_modal_seen = max_unanchored_modal_seen.max(unanch_mod);
                            max_total_anchored_seen = max_total_anchored_seen.max(anch_tot);
                            max_anchored_modal_seen = max_anchored_modal_seen.max(anch_mod);
                        }
                        sim(w.audit())?;
                        let end_tick = w.tick;

                        // Terminal condition-by-condition wet holdfast & modal attrition funnel.
                        let sea = w.geo.sea_level_m(end_tick);
                        let mut m_wet_live = 0usize;
                        let mut m_root_adh_gt0 = 0usize;
                        let mut m_root_clr_le005 = 0usize;
                        let mut m_load_ok = 0usize;
                        let mut m_anchored = 0usize;
                        let mut m_anc_nodes3 = 0usize;
                        let mut m_anc_mus_lt025 = 0usize;
                        let mut m_anc_photo_ge35 = 0usize;
                        let mut m_anc_z_le015 = 0usize;
                        let mut m_anc_u2_ge4e4 = 0usize;
                        let mut m_anc_modal = 0usize;
                        for o in &w.life.organisms {
                            if o.land.is_none() && o.biomass > 0 {
                                let ci = o.cell % CELLS;
                                let elev = w.geo.elevation_m(ci, end_tick);
                                if elev.is_finite() && sea.is_finite() && elev < sea {
                                    m_wet_live += 1;
                                    let root_adh = o
                                        .graph
                                        .nodes
                                        .first()
                                        .map_or(0.0, |nd| nd.tissue[sim_life::development::tissue::ADH]);
                                    if root_adh > 0.0 && o.expr.adhesion > 0.0 {
                                        m_root_adh_gt0 += 1;
                                    }
                                    let (z_root, r_root) =
                                        if !o.mechanics.pos.is_empty() && !o.mechanics.radii.is_empty() {
                                            (o.mechanics.pos[0][2], o.mechanics.radii[0])
                                        } else {
                                            (o.position[2], o.root_r_p_fast())
                                        };
                                    let rclr = sim_life::exact_bed_clearance_m(z_root, r_root, elev);
                                    if rclr.is_finite() && rclr <= 0.005 {
                                        m_root_clr_le005 += 1;
                                    }
                                    let mut env_c = sim_life::EnvCell::default();
                                    env_c.elevation_m = elev;
                                    env_c.sea_level_m = sea;
                                    env_c.current_uv = w.geo.ocean_current_uv(ci);
                                    if sim_life::holdfast_wet_load_ratio(o, &env_c)
                                        .is_some_and(|(f_max, ratio)| f_max > 0.0 && ratio <= 1.0)
                                    {
                                        m_load_ok += 1;
                                    }
                                    if o.sessile_anchored {
                                        m_anchored += 1;
                                        if o.nodes >= 3 {
                                            m_anc_nodes3 += 1;
                                            if o.expr.muscle < 0.025 {
                                                m_anc_mus_lt025 += 1;
                                                if o.expr.photo >= 0.35 {
                                                    m_anc_photo_ge35 += 1;
                                                    if (o.position[2] - elev) <= 0.15 {
                                                        m_anc_z_le015 += 1;
                                                        let u2 = env_c.current_uv[0] * env_c.current_uv[0]
                                                            + env_c.current_uv[1] * env_c.current_uv[1];
                                                        if u2 >= 4.0e-4 {
                                                            m_anc_modal += if o.modal_sway.is_some() { 1 } else { 0 };
                                                            m_anc_u2_ge4e4 += 1;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let (_, packed_bytes) = pack(&w)?;
                        let reloaded = unpack_with_provenance(&packed_bytes)?;
                        let unanch_after_reload = reloaded
                            .world
                            .life
                            .organisms
                            .iter()
                            .filter(|o| !o.sessile_anchored && o.modal_sway.is_some())
                            .count();
                        let anch_after_reload = reloaded
                            .world
                            .life
                            .organisms
                            .iter()
                            .filter(|o| o.sessile_anchored)
                            .count();
                        let modal_after_reload = reloaded
                            .world
                            .life
                            .organisms
                            .iter()
                            .filter(|o| o.sessile_anchored && o.modal_sway.is_some())
                            .count();
                        let s4_orgs_cmd: usize = w
                            .life
                            .organisms
                            .iter()
                            .filter(|o| {
                                !o.sessile_anchored
                                    && o.nodes >= 3
                                    && o.expr.muscle >= 0.08
                                    && o.expr.neural > 0.02
                                    && (o.brain.w_reflex.iter().flatten().any(|&x| x != 0.0)
                                        || o.brain.w_act.iter().flatten().any(|&x| x != 0.0))
                            })
                            .count();
                        let s4_orgs_reflex: usize = w
                            .life
                            .organisms
                            .iter()
                            .filter(|o| {
                                !o.sessile_anchored
                                    && o.nodes >= 3
                                    && o.expr.muscle >= 0.08
                                    && o.expr.neural > 0.02
                                    && o.brain.w_reflex.iter().flatten().any(|&x| x != 0.0)
                            })
                            .count();
                        let aa_end = anchor_adhesion_census_json(&w.life.organisms, &w);
                        let funnel_json = funnel.finalize(&w, end_tick);
                        Ok(json!({
                            "seed": sd,
                            "end_tick": end_tick,
                            "population": w.life.organisms.len(),
                            "zero_drift": w.ledger.totals() == w.initial,
                            "stage3_4_live_terminal": {
                                "functional_cmd_stage3_4": s4_orgs_cmd,
                                "w_reflex_nnz_stage3_4": s4_orgs_reflex,
                            },
                            "predation_every_tick": {
                                "every_tick_action2_gt_0": every_tick_action2_gt_0,
                                "every_tick_bite_eligible_org_ticks": every_tick_bite_eligible,
                                "attempts_delta": w.life.pred_attempts.saturating_sub(att0),
                                "contacts_delta": w.life.pred_contacts.saturating_sub(con0),
                                "penetrations_delta": w.life.pred_penetrations.saturating_sub(pen0),
                                "bites_delta": w.life.pred_bites.saturating_sub(bit0),
                                "deaths_delta": w.life.predation_deaths.saturating_sub(pdeath0),
                                "first_bite_zero_cmd_replay": first_bite_replay,
                            },
                            "wet_holdfast_modal_ownership": {
                                "max_unanchored_modal_seen": max_unanchored_modal_seen,
                                "max_total_anchored_seen": max_total_anchored_seen,
                                "max_anchored_modal_seen": max_anchored_modal_seen,
                                "anchored_ever_count": anchored_ever_ids.len(),
                                "natural_anchored_new_births": natural_anchored_new_ids.len(),
                                "reload_roundtrip": {
                                    "unanchored_modal_after_reload": unanch_after_reload,
                                    "total_anchored_after_reload": anch_after_reload,
                                    "anchored_modal_after_reload": modal_after_reload,
                                    "zero_drift_after_reload": reloaded.world.ledger.totals() == reloaded.world.initial,
                                    "provenance_notes": reloaded.provenance_notes,
                                },
                                "terminal_attrition_funnel": {
                                    "wet_live": m_wet_live,
                                    "root_adh_gt_0": m_root_adh_gt0,
                                    "root_clr_le_005": m_root_clr_le005,
                                    "holdfast_load_ratio_ok": m_load_ok,
                                    "anchored": m_anchored,
                                    "anchored_nodes_ge_3": m_anc_nodes3,
                                    "anchored_muscle_lt_0025": m_anc_mus_lt025,
                                    "anchored_photo_ge_035": m_anc_photo_ge35,
                                    "anchored_z_le_015": m_anc_z_le015,
                                    "anchored_u2_ge_4e4": m_anc_u2_ge4e4,
                                    "modal_sway_some": m_anc_modal,
                                },
                            },
                            "anchor_adhesion_end": aa_end,
                            "funnel": funnel_json,
                        }))
                    })
                })
            })
            .collect();
        let mut v = Vec::new();
        for h in handles {
            v.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("part-c 8k thread panicked"))
                    .and_then(|r| r),
            );
        }
        v
    });
    let mut cont_8k_ok = Vec::new();
    for r in cont_8k {
        cont_8k_ok.push(r?);
    }
    let part_c_json = json!({
        "accessibility_1birth": {
            "all": one_all.to_json(),
            "parent_loci_2": one_l2.to_json(),
            "parent_stage2_nodes3_mus008": one_s2.to_json(),
            "distinct_parents_all_total": parents_all_total,
            "distinct_parents_all_1step_joint_mus_neu_cmd": parents_all_1step_joint,
            "distinct_parents_all_1step_raw_cis_opened": parents_all_1step_cis,
            "distinct_parents_stage2_total": parents_s2_total,
            "distinct_parents_stage2_1step_joint_mus_neu_cmd": parents_s2_1step_joint,
        },
        "accessibility_2birth": {
            "all_parents": two_all.to_json(),
            "stage2_parents": two_s2.to_json(),
        },
        "continuations_8k_natural": cont_8k_ok,
    });
    save(out, "part_c_accessibility_and_8k.json", &part_c_json)?;
    eprintln!("[part-bc-probe] Sub-probe 1 (part_c_accessibility_and_8k.json) done");

    // Sub-probe 2: Part B prod 1x regime -> spinup 16k + 2k eq + 7-arm exp4 + 60k viral-fork.
    let scales = [1_000u32];
    let mut decay_reports = Vec::new();
    let mut best_choice: Option<(bool, i64, u32, World)> = None;
    let summarize_arm_full = |exp: &Value, key: &str| -> Value {
        let a = &exp["exp4_within_body_crossover"][key];
        json!({
            "seeded": a["seeded"],
            "clade_alive": a["clade_alive"],
            "clade_living_founders": a["clade_living_founders"],
            "clade_living_descendants": a["clade_living_descendants"],
            "descendants_ever": a["descendants_ever"],
            "cross_clade_hybrid_births": a["cross_clade_hybrid_births"],
            "total_ingested_clade": a["total_ingested_clade"],
            "organic_budget_residual": a["organic_budget_residual"],
            "end_live_prevalence": a["end_live_prevalence"],
            "death_causes": a["death_causes"],
            "viral_lysis_deaths": a["viral_lysis_deaths"],
        })
    };

    for &scale_milli in &scales {
        eprintln!("[part-bc-probe] Part B starting scale_milli={scale_milli}");
        // Run (a) fresh 16k spin-up on 20261126 and (b) 2k eq on 20261126 & 20261130 in parallel (4 threads each).
        let (spin_res, eq26_res, eq30_res) = std::thread::scope(|sc| {
            let h_spin = sc.spawn(move || -> Result<Value> {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .stack_size(8 * 1024 * 1024)
                    .build()?;
                pool.install(|| -> Result<Value> {
                    let mut w = sim(World::new(20261126))?;
                    for _ in 1..=16_000u64 {
                        sim(w.step())?;
                    }
                    sim(w.audit())?;
                    let prev = w.live_viral_prevalence();
                    Ok(json!({
                        "seed": 20261126,
                        "tick": w.tick,
                        "population": w.life.organisms.len(),
                        "viral_prevalence": prev.live_prevalence,
                        "infected_hosts": prev.live_infected,
                        "active_strains": w.patho.arena.active_count(),
                        "particle_umol": w.patho.particle_total(),
                        "total_decayed_detritus": w.patho.field.total_decayed_detritus,
                        "zero_drift": w.ledger.totals() == w.initial,
                        "atomic_drift": drift(&w),
                    }))
                })
            });
            let eq_worker = |w_orig: &World, sd: u64| -> Result<(World, Value)> {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .stack_size(8 * 1024 * 1024)
                    .build()?;
                pool.install(|| -> Result<(World, Value)> {
                    let pre_prev = w_orig.live_viral_prevalence();
                    let pre_part = w_orig.patho.particle_total();
                    let mut w = w_orig.clone();
                    for _ in 1..=2_000u64 {
                        sim(w.step())?;
                    }
                    sim(w.audit())?;
                    let post_prev = w.live_viral_prevalence();
                    let eq_info = json!({
                        "seed": sd,
                        "pre_eq_tick": w_orig.tick,
                        "pre_eq_prevalence": pre_prev.live_prevalence,
                        "pre_eq_particle_umol": pre_part,
                        "post_eq_tick": w.tick,
                        "post_eq_population": w.life.organisms.len(),
                        "post_eq_prevalence": post_prev.live_prevalence,
                        "post_eq_infected": post_prev.live_infected,
                        "post_eq_particle_umol": w.patho.particle_total(),
                        "total_decayed_detritus": w.patho.field.total_decayed_detritus,
                        "zero_drift": w.ledger.totals() == w.initial,
                    });
                    Ok((w, eq_info))
                })
            };
            let w26 = &unpacked_worlds[0].1;
            let w30 = &unpacked_worlds[4].1;
            let h26 = sc.spawn(move || eq_worker(w26, 20261126));
            let h30 = sc.spawn(move || eq_worker(w30, 20261130));
            (h_spin.join().unwrap(), h26.join().unwrap(), h30.join().unwrap())
        });
        let spin_info = spin_res?;
        let (w26_eq, eq26_info) = eq26_res?;
        let (w30_eq, eq30_info) = eq30_res?;

        let exp4_26 = dissect_step1q_probe(
            &w26_eq,
            true,
            false,
            None,
            4_000,
            false,
        );
        let exp4_30 = dissect_step1q_probe(
            &w30_eq,
            true,
            false,
            None,
            4_000,
            false,
        );
        let check_seed = |exp: &Value, eq_info: &Value| -> (bool, i64, Value) {
            let intact = &exp["exp4_within_body_crossover"]["motor_on_intact_patchy"];
            let seeded = intact["seeded"].as_i64().unwrap_or(0);
            let alive = intact["clade_alive"].as_i64().unwrap_or(0);
            let living_desc = intact["clade_living_descendants"].as_i64().unwrap_or(0);
            let resid = intact["organic_budget_residual"].as_i64().unwrap_or(-1);
            let end_prev = intact["end_live_prevalence"].as_f64().unwrap_or(0.0);
            let blind_ing = exp["exp4_within_body_crossover"]["patchy_intact_minus_blind"]["ingested_delta"]
                .as_i64()
                .unwrap_or(0);
            let rev_ing = exp["exp4_within_body_crossover"]["patchy_intact_minus_reversed"]["ingested_delta"]
                .as_i64()
                .unwrap_or(0);
            let pm_u_alive = exp["exp4_within_body_crossover"]["patchy_minus_uniform_motor_effect"]["clade_alive"]
                .as_i64()
                .unwrap_or(0);
            let post_eq_prev = eq_info["post_eq_prevalence"].as_f64().unwrap_or(0.0);
            let pass = alive > seeded
                && living_desc > 0
                && resid == 0
                && blind_ing > 0
                && rev_ing > 0
                && pm_u_alive > 0
                && post_eq_prev > 0.0
                && end_prev > 0.0;
            let score = (alive - seeded) * 100
                + pm_u_alive * 50
                + i64::from(blind_ing > 0) * 20
                + i64::from(rev_ing > 0) * 20
                + i64::from(end_prev > 0.0) * 50;
            let val = json!({
                "expansion_and_viral_pass": pass,
                "seeded": seeded,
                "clade_alive": alive,
                "clade_living_founders": intact["clade_living_founders"],
                "clade_living_descendants": living_desc,
                "descendants_ever": intact["descendants_ever"],
                "cross_clade_hybrid_births": intact["cross_clade_hybrid_births"],
                "organic_budget_residual": resid,
                "end_live_prevalence": end_prev,
                "patchy_intact_minus_blind": exp["exp4_within_body_crossover"]["patchy_intact_minus_blind"],
                "patchy_intact_minus_reversed": exp["exp4_within_body_crossover"]["patchy_intact_minus_reversed"],
                "patchy_minus_uniform_motor_effect": exp["exp4_within_body_crossover"]["patchy_minus_uniform_motor_effect"],
                "death_causes": intact["death_causes"],
                "motor_off_patchy": summarize_arm_full(exp, "motor_off_patchy"),
                "motor_off_uniform": summarize_arm_full(exp, "motor_off_uniform"),
                "motor_on_uniform": summarize_arm_full(exp, "motor_on_uniform"),
                "motor_on_blind_patchy": summarize_arm_full(exp, "motor_on_blind_patchy"),
                "motor_on_reversed_patchy": summarize_arm_full(exp, "motor_on_reversed_patchy"),
            });
            (pass, score, val)
        };
        let (p26, s26, sum26) = check_seed(&exp4_26, &eq26_info);
        let (p30, s30, sum30) = check_seed(&exp4_30, &eq30_info);
        let both_pass = p26 && p30;
        let cand_score = s26 + s30;
        let rep = json!({
            "decay_scale_milli": scale_milli,
            "fresh_16k_spinup": spin_info,
            "equilibration_2k": {
                "seed_20261126": eq26_info,
                "seed_20261130": eq30_info,
            },
            "exp4_summary": {
                "both_pass": both_pass,
                "seed_20261126": sum26,
                "seed_20261130": sum30,
            },
            "exp4_raw_20261126": exp4_26,
            "exp4_raw_20261130": exp4_30,
        });
        save(out, &format!("part_b_decay_{scale_milli}.json"), &rep)?;
        eprintln!(
            "[part-bc-probe] scale_milli={scale_milli} both_pass={both_pass} score={cand_score}"
        );
        decay_reports.push(json!({
            "decay_scale_milli": scale_milli,
            "both_pass": both_pass,
            "score": cand_score,
            "fresh_16k_prevalence": rep["fresh_16k_spinup"]["viral_prevalence"],
            "eq26_post_prevalence": rep["equilibration_2k"]["seed_20261126"]["post_eq_prevalence"],
            "eq30_post_prevalence": rep["equilibration_2k"]["seed_20261130"]["post_eq_prevalence"],
            "s26_alive": rep["exp4_summary"]["seed_20261126"]["clade_alive"],
            "s26_seeded": rep["exp4_summary"]["seed_20261126"]["seeded"],
            "s26_pmu_alive": rep["exp4_summary"]["seed_20261126"]["patchy_minus_uniform_motor_effect"]["clade_alive"],
            "s30_alive": rep["exp4_summary"]["seed_20261130"]["clade_alive"],
            "s30_seeded": rep["exp4_summary"]["seed_20261130"]["seeded"],
            "s30_pmu_alive": rep["exp4_summary"]["seed_20261130"]["patchy_minus_uniform_motor_effect"]["clade_alive"],
        }));
        let take_best = match &best_choice {
            None => true,
            Some((cur_pass, cur_score, _, _)) => {
                if both_pass && !*cur_pass {
                    true
                } else if both_pass == *cur_pass && !both_pass && cand_score > *cur_score {
                    true
                } else {
                    false
                }
            }
        };
        if take_best {
            best_choice = Some((both_pass, cand_score, scale_milli, w26_eq));
        }
    }

    let (_, _, win_scale, w26_win) = best_choice.expect("at least one decay scale evaluated");
    eprintln!("[part-bc-probe] winning decay_scale_milli={win_scale}, running 60k viral-fork twins");
    let v_diag_name = format!("viral_2c_decay_{win_scale}.json");
    let (_, v_diag_report, v_diag_upd) =
        run_viral_2c_inner_ext(&w26_win, out, out, None, &v_diag_name, false)?;

    let canon_path = Path::new("artifacts/qa_checkpoints/canonical-200k.gnsz");
    let v_canon_summary = if canon_path.exists() {
        let c_bytes = fs::read(canon_path)?;
        let c_u = unpack_with_provenance(&c_bytes)?;
        ensure!(
            c_u.world.ledger.totals() == c_u.world.initial,
            "canonical-200k nonzero ledger drift on unpack"
        );
        let v_c_name = format!("viral_2c_canon200k_decay_{win_scale}.json");
        let (_, v_c_rep, v_c_upd) = run_viral_2c_inner_ext(
            &c_u.world,
            out,
            out,
            None,
            &v_c_name,
            false,
        )?;
        json!({
            "file": v_c_name,
            "origin_tick": c_u.world.tick,
            "natural_prevalence_at_200k": v_c_rep["natural_prevalence_at_200k"],
            "seeded_by_de_novo_excision": v_c_rep["seeded_by_de_novo_excision"],
            "immune_on": {
                "start_tick": v_c_rep["immune_on"]["start_tick"],
                "persistence_ticks": v_c_rep["immune_on"]["persistence_ticks"],
                "final_infected_hosts": v_c_rep["immune_on"]["final_infected_hosts"],
                "final_population": v_c_rep["immune_on"]["final_population"],
                "weighted_omega": v_c_rep["immune_on"]["omega_summary"]["weighted_omega"],
                "lineages": v_c_rep["immune_on"]["lineage_substitutions"].as_array().map(|a| a.len()).unwrap_or(0),
                "atomic_drift": v_c_rep["immune_on"]["atomic_drift"],
            },
            "immune_off": {
                "start_tick": v_c_rep["immune_off"]["start_tick"],
                "persistence_ticks": v_c_rep["immune_off"]["persistence_ticks"],
                "final_infected_hosts": v_c_rep["immune_off"]["final_infected_hosts"],
                "final_population": v_c_rep["immune_off"]["final_population"],
                "weighted_omega": v_c_rep["immune_off"]["omega_summary"]["weighted_omega"],
                "lineages": v_c_rep["immune_off"]["lineage_substitutions"].as_array().map(|a| a.len()).unwrap_or(0),
                "atomic_drift": v_c_rep["immune_off"]["atomic_drift"],
            },
            "update_counts": [v_c_upd.0, v_c_upd.1, v_c_upd.2, v_c_upd.3],
        })
    } else {
        Value::Null
    };

    let summary = json!({
        "ckpt_dir": ckpt_dir.display().to_string(),
        "winning_decay_scale_milli": win_scale,
        "part_c_summary": part_c_json,
        "part_b_decay_sweep": decay_reports,
        "viral_2c_diag_42k": {
            "file": v_diag_name,
            "natural_prevalence_at_42k": v_diag_report["natural_prevalence_at_200k"],
            "immune_on": {
                "start_tick": v_diag_report["immune_on"]["start_tick"],
                "persistence_ticks": v_diag_report["immune_on"]["persistence_ticks"],
                "final_infected_hosts": v_diag_report["immune_on"]["final_infected_hosts"],
                "final_population": v_diag_report["immune_on"]["final_population"],
                "weighted_omega": v_diag_report["immune_on"]["omega_summary"]["weighted_omega"],
                "lineages": v_diag_report["immune_on"]["lineage_substitutions"].as_array().map(|a| a.len()).unwrap_or(0),
                "atomic_drift": v_diag_report["immune_on"]["atomic_drift"],
            },
            "immune_off": {
                "start_tick": v_diag_report["immune_off"]["start_tick"],
                "persistence_ticks": v_diag_report["immune_off"]["persistence_ticks"],
                "final_infected_hosts": v_diag_report["immune_off"]["final_infected_hosts"],
                "final_population": v_diag_report["immune_off"]["final_population"],
                "weighted_omega": v_diag_report["immune_off"]["omega_summary"]["weighted_omega"],
                "lineages": v_diag_report["immune_off"]["lineage_substitutions"].as_array().map(|a| a.len()).unwrap_or(0),
                "atomic_drift": v_diag_report["immune_off"]["atomic_drift"],
            },
            "update_counts": [v_diag_upd.0, v_diag_upd.1, v_diag_upd.2, v_diag_upd.3],
        },
        "viral_2c_canon200k": v_canon_summary,
    });
    save(out, "part_bc_summary.json", &summary)?;
    println!("part-bc-probe saved to {}", out.join("part_bc_summary.json").display());
    Ok(())
}

fn run_step1_p3_probe(ckpt_dir: &Path, out: &Path) -> Result<()> {
    use rayon::prelude::*;
    use std::collections::BTreeSet;

    fs::create_dir_all(out)?;
    let seeds = [20261126u64, 20261127, 20261128, 20261129, 20261130];
    let mut unpacked_worlds: Vec<(u64, World, world_server::history::UnpackedWorld)> = Vec::new();
    for sd in seeds {
        let p = ckpt_dir.join(format!("pilot_{sd}_40000.gnsz"));
        let bytes = fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        let u = unpack_with_provenance(&bytes)?;
        let w = u.world.clone();
        let unanch_modal = w
            .life
            .organisms
            .iter()
            .filter(|o| !o.sessile_anchored && o.modal_sway.is_some())
            .count();
        ensure!(unanch_modal == 0, "seed {sd}: unanchored_modal_count={unanch_modal}");
        ensure!(w.ledger.totals() == w.initial, "seed {sd}: nonzero ledger drift on unpack");
        unpacked_worlds.push((sd, w, u));
    }
    eprintln!("[step1-p3-probe] loaded {} checkpoints cleanly", unpacked_worlds.len());

    // 1 & 2a: Run fresh 16k 1x spin-up (seed 20261126) and 2k equilibration (20261126 & 20261130) in 4t pools.
    let (fresh_16k_res, eq26_res, eq30_res) = std::thread::scope(|sc| {
        let h_fresh = sc.spawn(move || -> Result<Value> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .stack_size(8 * 1024 * 1024)
                .build()?;
            pool.install(|| -> Result<Value> {
                let mut w = sim(World::new(20261126))?;
                let mut first_infected_tick: Option<u64> = None;
                let mut peak_active_strains: usize = 0;
                for step_idx in 1..=16_000u64 {
                    sim(w.step())?;
                    if w.patho.has_live_virus() {
                        if first_infected_tick.is_none()
                            && w.live_viral_prevalence().live_infected > 0
                        {
                            first_infected_tick = Some(w.tick);
                        }
                        if step_idx % 16 == 0 || step_idx == 16_000 {
                            peak_active_strains =
                                peak_active_strains.max(w.patho.extant_viral_strain_count());
                        }
                    }
                }
                sim(w.audit())?;
                let prev = w.live_viral_prevalence();
                let final_strains = w.patho.extant_viral_strain_count();
                peak_active_strains = peak_active_strains.max(final_strains);
                Ok(json!({
                    "seed": 20261126,
                    "tick": w.tick,
                    "population": prev.live_population,
                    "total_excisions": w.patho.total_excisions,
                    "first_infected_tick": first_infected_tick,
                    "peak_active_strains": peak_active_strains,
                    "final_active_strains": final_strains,
                    "final_infected_hosts": prev.live_infected,
                    "final_prevalence": prev.live_prevalence,
                    "particle_umol": w.patho.particle_total(),
                    "zero_drift": w.ledger.totals() == w.initial,
                    "atomic_drift": drift(&w),
                }))
            })
        });
        let eq_worker = |w_orig: &World| -> Result<World> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .stack_size(8 * 1024 * 1024)
                .build()?;
            pool.install(|| -> Result<World> {
                let mut w = w_orig.clone();
                for _ in 1..=2_000u64 {
                    sim(w.step())?;
                }
                sim(w.audit())?;
                Ok(w)
            })
        };
        let w26 = &unpacked_worlds[0].1;
        let w30 = &unpacked_worlds[4].1;
        let h26 = sc.spawn(move || eq_worker(w26));
        let h30 = sc.spawn(move || eq_worker(w30));
        (h_fresh.join().unwrap(), h26.join().unwrap(), h30.join().unwrap())
    });
    let fresh_16k_json = fresh_16k_res?;
    save(out, "fresh_16k_1x.json", &fresh_16k_json)?;
    eprintln!("[step1-p3-probe] fresh_16k_1x.json saved");

    let w26_eq = eq26_res?;
    let w30_eq = eq30_res?;
    let eq_summary = |sd: u64, w_orig: &World, w_eq: &World| -> Value {
        let p0 = w_orig.live_viral_prevalence();
        let p1 = w_eq.live_viral_prevalence();
        json!({
            "seed": sd,
            "pre_eq_tick": w_orig.tick,
            "pre_eq_prevalence": p0.live_prevalence,
            "pre_eq_particle_umol": w_orig.patho.particle_total(),
            "post_eq_tick": w_eq.tick,
            "post_eq_population": p1.live_population,
            "post_eq_prevalence": p1.live_prevalence,
            "post_eq_infected": p1.live_infected,
            "post_eq_active_strains": w_eq.patho.extant_viral_strain_count(),
            "post_eq_particle_umol": w_eq.patho.particle_total(),
            "zero_drift": w_eq.ledger.totals() == w_eq.initial,
        })
    };

    // 2b: 7-arm exp4 + virus-free crossover on equilibrated 20261126 & 20261130 + 60k Gate 2C twins on 20261126.
    let exp4_26 = dissect_step1q_probe(&w26_eq, true, true, None, 4_000, false);
    eprintln!("[step1-p3-probe] exp4 on equilibrated 20261126 done");
    let exp4_30 = dissect_step1q_probe(&w30_eq, true, true, None, 4_000, false);
    eprintln!("[step1-p3-probe] exp4 on equilibrated 20261130 done; starting 60k Gate 2C twins");
    let (_, v_report, v_upd) =
        run_viral_2c_inner_ext(&w26_eq, out, out, None, "viral_2c_p3.json", false)?;
    eprintln!("[step1-p3-probe] viral_2c_p3.json done");

    let summarize_arm_ext = |suite: &Value, key: &str| -> Value {
        let a = &suite[key];
        json!({
            "seeded": a["seeded"],
            "clade_alive": a["clade_alive"],
            "clade_living_founders": a["clade_living_founders"],
            "clade_living_descendants": a["clade_living_descendants"],
            "descendants_ever": a["descendants_ever"],
            "cross_clade_hybrid_births": a["cross_clade_hybrid_births"],
            "total_ingested_clade": a["total_ingested_clade"],
            "organic_budget_residual": a["organic_budget_residual"],
            "end_live_prevalence": a["end_live_prevalence"],
            "death_causes": a["death_causes"],
            "viral_lysis_deaths": a["viral_lysis_deaths"],
        })
    };
    let summarize_exp4_suite = |suite: &Value| -> Value {
        json!({
            "motor_off_uniform": summarize_arm_ext(suite, "motor_off_uniform"),
            "motor_on_uniform": summarize_arm_ext(suite, "motor_on_uniform"),
            "motor_on_blind_uniform": summarize_arm_ext(suite, "motor_on_blind_uniform"),
            "motor_off_patchy": summarize_arm_ext(suite, "motor_off_patchy"),
            "motor_on_intact_patchy": summarize_arm_ext(suite, "motor_on_intact_patchy"),
            "motor_on_blind_patchy": summarize_arm_ext(suite, "motor_on_blind_patchy"),
            "motor_on_reversed_patchy": summarize_arm_ext(suite, "motor_on_reversed_patchy"),
            "uniform_motor_on_minus_off": suite["uniform_motor_on_minus_off"],
            "patchy_motor_on_minus_off": suite["patchy_motor_on_minus_off"],
            "patchy_minus_uniform_motor_effect": suite["patchy_minus_uniform_motor_effect"],
            "patchy_intact_minus_blind": suite["patchy_intact_minus_blind"],
            "uniform_intact_minus_blind": suite["uniform_intact_minus_blind"],
            "patch_specific_taxis_did": suite["patch_specific_taxis_did"],
            "patchy_intact_minus_reversed": suite["patchy_intact_minus_reversed"],
        })
    };
    let part_b_report = json!({
        "ckpt_dir": ckpt_dir.display().to_string(),
        "equilibration_2k": {
            "seed_20261126": eq_summary(20261126, &unpacked_worlds[0].1, &w26_eq),
            "seed_20261130": eq_summary(20261130, &unpacked_worlds[4].1, &w30_eq),
        },
        "exp4_summary": {
            "seed_20261126": {
                "endemic": summarize_exp4_suite(&exp4_26["exp4_within_body_crossover"]),
                "virus_free": summarize_exp4_suite(&exp4_26["exp4_virus_free_crossover"]),
            },
            "seed_20261130": {
                "endemic": summarize_exp4_suite(&exp4_30["exp4_within_body_crossover"]),
                "virus_free": summarize_exp4_suite(&exp4_30["exp4_virus_free_crossover"]),
            },
        },
        "viral_2c_p3_summary": {
            "file": "viral_2c_p3.json",
            "host_cadence_ticks": v_report["host_cadence_ticks"],
            "decay_rate_scale_milli": v_report["decay_rate_scale_milli"],
            "natural_prevalence_at_42k": v_report["natural_prevalence_at_200k"],
            "seeded_by_de_novo_excision": v_report["seeded_by_de_novo_excision"],
            "update_counts": [v_upd.0, v_upd.1, v_upd.2, v_upd.3],
            "immune_on": {
                "start_tick": v_report["immune_on"]["start_tick"],
                "persistence_ticks": v_report["immune_on"]["persistence_ticks"],
                "final_infected_hosts": v_report["immune_on"]["final_infected_hosts"],
                "final_population": v_report["immune_on"]["final_population"],
                "weighted_omega": v_report["immune_on"]["omega_summary"]["weighted_omega"],
                "lineages": v_report["immune_on"]["lineage_substitutions"].as_array().map(|a| a.len()).unwrap_or(0),
                "atomic_drift": v_report["immune_on"]["atomic_drift"],
            },
            "immune_off": {
                "start_tick": v_report["immune_off"]["start_tick"],
                "persistence_ticks": v_report["immune_off"]["persistence_ticks"],
                "final_infected_hosts": v_report["immune_off"]["final_infected_hosts"],
                "final_population": v_report["immune_off"]["final_population"],
                "weighted_omega": v_report["immune_off"]["omega_summary"]["weighted_omega"],
                "lineages": v_report["immune_off"]["lineage_substitutions"].as_array().map(|a| a.len()).unwrap_or(0),
                "atomic_drift": v_report["immune_off"]["atomic_drift"],
            },
        },
        "exp4_raw_20261126": exp4_26,
        "exp4_raw_20261130": exp4_30,
    });
    save(out, "exp4_and_2c_part_b.json", &part_b_report)?;
    eprintln!("[step1-p3-probe] exp4_and_2c_part_b.json saved");

    // 3a: Stage-2 parent 32-draw offspring truth table across all 5 unpacked 40k checkpoints at rate=0.05 & 1.0,
    // separating inherited drive/turn from bite/vocal and recording per-seed and per-parent attribution.
    let has_nonzero_raw_cis = |g: &protocol::Genome| -> bool {
        g.loci
            .iter()
            .any(|l| l.neural_cis.iter().flatten().any(|&v| v != 0))
    };
    let eval_inherited_rows = |g: &protocol::Genome| -> [bool; 4] {
        let b = sim_life::brain::PredictiveForebrain::from_genome(g);
        [
            sim_life::brain_row_nonzero_weights(&b.w_reflex, &b.w_act, 0),
            sim_life::brain_row_nonzero_weights(&b.w_reflex, &b.w_act, 1),
            sim_life::brain_row_nonzero_weights(&b.w_reflex, &b.w_act, 2),
            sim_life::brain_row_nonzero_weights(&b.w_reflex, &b.w_act, 3),
        ]
    };

    #[derive(Clone, Default)]
    struct TruthTable8 {
        parent_count: u64,
        draws: u64,
        raw_cis_nonzero: u64,
        stage1_birth_nodes3_mus008: u64,
        inherited_drive: u64,
        inherited_turn: u64,
        inherited_drive_or_turn: u64,
        inherited_drive_and_turn: u64,
        inherited_bite: u64,
        inherited_vocal: u64,
        inherited_any_4row: u64,
        joint_mus_neu_drive: u64,
        joint_mus_neu_turn: u64,
        joint_mus_neu_drive_or_turn: u64,
        buckets: [u64; 8],
    }
    impl TruthTable8 {
        fn merge(&mut self, o: Self) {
            self.parent_count += o.parent_count;
            self.draws += o.draws;
            self.raw_cis_nonzero += o.raw_cis_nonzero;
            self.stage1_birth_nodes3_mus008 += o.stage1_birth_nodes3_mus008;
            self.inherited_drive += o.inherited_drive;
            self.inherited_turn += o.inherited_turn;
            self.inherited_drive_or_turn += o.inherited_drive_or_turn;
            self.inherited_drive_and_turn += o.inherited_drive_and_turn;
            self.inherited_bite += o.inherited_bite;
            self.inherited_vocal += o.inherited_vocal;
            self.inherited_any_4row += o.inherited_any_4row;
            self.joint_mus_neu_drive += o.joint_mus_neu_drive;
            self.joint_mus_neu_turn += o.joint_mus_neu_turn;
            self.joint_mus_neu_drive_or_turn += o.joint_mus_neu_drive_or_turn;
            for k in 0..8 {
                self.buckets[k] += o.buckets[k];
            }
        }
        fn to_json(&self) -> Value {
            let d = self.draws.max(1) as f64;
            let mus = self.buckets[4] + self.buckets[5] + self.buckets[6] + self.buckets[7];
            let neu = self.buckets[2] + self.buckets[3] + self.buckets[6] + self.buckets[7];
            let cmd = self.buckets[1] + self.buckets[3] + self.buckets[5] + self.buckets[7];
            json!({
                "parent_count": self.parent_count,
                "draws": self.draws,
                "raw_cis_nonzero": self.raw_cis_nonzero,
                "stage1_birth_nodes3_mus008": self.stage1_birth_nodes3_mus008,
                "marginals": {
                    "mus_ge_008": mus,
                    "neu_gt_002": neu,
                    "functional_cmd_drive_or_turn": cmd,
                    "inherited_drive": self.inherited_drive,
                    "inherited_turn": self.inherited_turn,
                    "inherited_drive_or_turn": self.inherited_drive_or_turn,
                    "inherited_drive_and_turn": self.inherited_drive_and_turn,
                    "inherited_bite": self.inherited_bite,
                    "inherited_vocal": self.inherited_vocal,
                    "inherited_any_4row": self.inherited_any_4row,
                    "joint_mus_neu_drive": self.joint_mus_neu_drive,
                    "joint_mus_neu_turn": self.joint_mus_neu_turn,
                    "joint_mus_neu_drive_or_turn": self.joint_mus_neu_drive_or_turn,
                    "joint_mus_neu_cmd": self.buckets[7],
                    "rate_mus_ge_008": mus as f64 / d,
                    "rate_neu_gt_002": neu as f64 / d,
                    "rate_functional_cmd": cmd as f64 / d,
                    "rate_inherited_drive": self.inherited_drive as f64 / d,
                    "rate_inherited_turn": self.inherited_turn as f64 / d,
                    "rate_inherited_bite": self.inherited_bite as f64 / d,
                    "rate_inherited_vocal": self.inherited_vocal as f64 / d,
                    "rate_joint_mus_neu_drive": self.joint_mus_neu_drive as f64 / d,
                    "rate_joint_mus_neu_cmd": self.buckets[7] as f64 / d,
                    "rate_raw_cis_nonzero": self.raw_cis_nonzero as f64 / d,
                    "rate_stage1_birth": self.stage1_birth_nodes3_mus008 as f64 / d,
                },
                "buckets_mus_neu_drive_or_turn": {
                    "000_none": self.buckets[0],
                    "001_cmd_only": self.buckets[1],
                    "010_neu_only": self.buckets[2],
                    "011_neu_cmd": self.buckets[3],
                    "100_mus_only": self.buckets[4],
                    "101_mus_cmd": self.buckets[5],
                    "110_mus_neu": self.buckets[6],
                    "111_mus_neu_cmd": self.buckets[7],
                },
                "bucket_rates": std::array::from_fn::<f64, 8, _>(|k| self.buckets[k] as f64 / d),
            })
        }
    }

    let census_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(6)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let run_stage2_truth_table = |mut_rate: f64| -> Value {
        census_pool.install(|| {
            let mut acc_zero = TruthTable8::default();
            let mut acc_nz = TruthTable8::default();
            let mut acc_all = TruthTable8::default();
            let mut by_seed: BTreeMap<u64, Value> = BTreeMap::new();
            let mut parent_highlights: Vec<Value> = Vec::new();
            for (sd, w, _) in &unpacked_worlds {
                let rate_salt = mut_rate.to_bits();
                let res: Vec<_> = w
                    .life
                    .organisms
                    .par_iter()
                    .enumerate()
                    .filter(|(_, o)| !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08)
                    .map(|(idx, o)| {
                        let parent_cis_nz = has_nonzero_raw_cis(&o.genome);
                        let mut tb = TruthTable8 {
                            parent_count: 1,
                            ..Default::default()
                        };
                        for m in 0..32u64 {
                            let mut g = o.genome.clone();
                            let child_id = o
                                .id
                                .wrapping_mul(10_000)
                                .wrapping_add((idx as u64) * 32 + m);
                            let _ = sim_life::development::mutate(
                                &mut g,
                                *sd ^ 0xC132_D4A8 ^ rate_salt,
                                w.tick + 1 + m,
                                child_id,
                                mut_rate,
                            );
                            let ex = sim_life::development::express(&g);
                            let mus = ex.muscle >= 0.08;
                            let neu = ex.neural > 0.02;
                            let cis_nz = has_nonzero_raw_cis(&g);
                            let rows = if neu || g.loci.len() > 2 || cis_nz {
                                eval_inherited_rows(&g)
                            } else {
                                [false; 4]
                            };
                            let drv_or_trn = rows[0] || rows[1];
                            let any_4row = rows[0] || rows[1] || rows[2] || rows[3];
                            let stage1 =
                                mus && sim_life::development::develop(&g, 1.0, 0.0).nodes.len() >= 3;
                            tb.draws += 1;
                            if cis_nz {
                                tb.raw_cis_nonzero += 1;
                            }
                            if stage1 {
                                tb.stage1_birth_nodes3_mus008 += 1;
                            }
                            if rows[0] {
                                tb.inherited_drive += 1;
                            }
                            if rows[1] {
                                tb.inherited_turn += 1;
                            }
                            if drv_or_trn {
                                tb.inherited_drive_or_turn += 1;
                            }
                            if rows[0] && rows[1] {
                                tb.inherited_drive_and_turn += 1;
                            }
                            if rows[2] {
                                tb.inherited_bite += 1;
                            }
                            if rows[3] {
                                tb.inherited_vocal += 1;
                            }
                            if any_4row {
                                tb.inherited_any_4row += 1;
                            }
                            if mus && neu && rows[0] {
                                tb.joint_mus_neu_drive += 1;
                            }
                            if mus && neu && rows[1] {
                                tb.joint_mus_neu_turn += 1;
                            }
                            if mus && neu && drv_or_trn {
                                tb.joint_mus_neu_drive_or_turn += 1;
                            }
                            let bi = (usize::from(mus) << 2)
                                | (usize::from(neu) << 1)
                                | usize::from(drv_or_trn);
                            tb.buckets[bi] += 1;
                        }
                        (o.id, parent_cis_nz, tb)
                    })
                    .collect();
                let mut acc_seed = TruthTable8::default();
                for (pid, parent_cis_nz, tb) in res {
                    if (parent_cis_nz || tb.joint_mus_neu_drive_or_turn > 0)
                        && parent_highlights.len() < 64
                    {
                        parent_highlights.push(json!({
                            "seed": sd,
                            "parent_id": pid,
                            "parent_cis_nonzero": parent_cis_nz,
                            "draws": tb.draws,
                            "inherited_drive": tb.inherited_drive,
                            "inherited_turn": tb.inherited_turn,
                            "inherited_bite": tb.inherited_bite,
                            "inherited_vocal": tb.inherited_vocal,
                            "joint_mus_neu_drive_or_turn": tb.joint_mus_neu_drive_or_turn,
                        }));
                    }
                    acc_seed.merge(tb.clone());
                    if parent_cis_nz {
                        acc_nz.merge(tb.clone());
                    } else {
                        acc_zero.merge(tb.clone());
                    }
                    acc_all.merge(tb);
                }
                by_seed.insert(*sd, acc_seed.to_json());
            }
            json!({
                "mutation_rate": mut_rate,
                "draws_per_stage2_parent": 32,
                "parent_cis_zero": acc_zero.to_json(),
                "parent_cis_nonzero": acc_nz.to_json(),
                "by_seed": by_seed,
                "parent_highlights": parent_highlights,
                "all": acc_all.to_json(),
            })
        })
    };
    let tt_005 = run_stage2_truth_table(0.05);
    let tt_100 = run_stage2_truth_table(1.0);
    eprintln!("[step1-p3-probe] Stage-2 32-draw truth table done");

    // 3b: Two 12,000-tick natural continuations (42k -> 54k) on equilibrated 20261126 & 20261130.
    let cont_12k: Vec<Result<Value>> = std::thread::scope(|sc| {
        let handles: Vec<_> = [(20261126u64, &w26_eq), (20261130u64, &w30_eq)]
            .into_iter()
            .map(|(sd, base_eq)| {
                sc.spawn(move || -> Result<Value> {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(4)
                        .stack_size(8 * 1024 * 1024)
                        .build()?;
                    pool.install(|| -> Result<Value> {
                        let mut w = base_eq.clone();
                        w.life.track_stroke_telemetry = true;
                        w.life.track_ecology_ledger = true;
                        w.patho_clade_log = Some(BTreeMap::new());
                        let is_stage2_mus008 = |o: &sim_life::Organism| -> bool {
                            !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08
                        };
                        let stage2_start_ids: BTreeSet<u64> = w
                            .life
                            .organisms
                            .iter()
                            .filter(|o| is_stage2_mus008(o))
                            .map(|o| o.id)
                            .collect();
                        let mut stage2_ever_ids = stage2_start_ids.clone();
                        let mut stage2_repro_parent_ids = BTreeSet::new();
                        let mut births_from_stage2_parents = 0u64;
                        let mut births_from_stage2_start_cohort = 0u64;
                        let mut births_from_any_nodes3_unanchored = 0u64;
                        let stage2_parents_start = stage2_start_ids.len();
                        let anchor_adhesion_start = anchor_adhesion_census_json(&w.life.organisms, &w);

                        let pbites0 = w.life.pred_bites;
                        let pdeath0 = w.life.predation_deaths;
                        let mut funnel = D5bFunnelTracker::new(&w);
                        let mut max_unanchored_modal_seen = 0usize;
                        let mut max_anchored_modal_seen = 0usize;
                        let mut max_total_anchored_seen = 0usize;
                        let mut peak_abs_mode_q = 0.0f64;
                        let mut peak_tip_disp_m = 0.0f64;
                        let mut q_minmax: BTreeMap<u64, ([f64; 4], [f64; 4])> = BTreeMap::new();

                        for _step in 1..=12_000u64 {
                            sim(w.step())?;
                            funnel.observe_tick(&w, w.tick);
                            for ev in &w.life.last_step_births {
                                if ev.parent_a_multi_unanchored || ev.parent_b_multi_unanchored {
                                    births_from_any_nodes3_unanchored += 1;
                                }
                                let p_ever = stage2_ever_ids.contains(&ev.parent_a)
                                    || (ev.parent_b != 0 && stage2_ever_ids.contains(&ev.parent_b));
                                if p_ever {
                                    births_from_stage2_parents += 1;
                                    if stage2_ever_ids.contains(&ev.parent_a) {
                                        stage2_repro_parent_ids.insert(ev.parent_a);
                                    }
                                    if ev.parent_b != 0 && stage2_ever_ids.contains(&ev.parent_b) {
                                        stage2_repro_parent_ids.insert(ev.parent_b);
                                    }
                                }
                                if stage2_start_ids.contains(&ev.parent_a)
                                    || (ev.parent_b != 0 && stage2_start_ids.contains(&ev.parent_b))
                                {
                                    births_from_stage2_start_cohort += 1;
                                }
                            }
                            let mut unanch_mod = 0usize;
                            let mut anch_mod = 0usize;
                            let mut anch_tot = 0usize;
                            for o in &w.life.organisms {
                                if is_stage2_mus008(o) {
                                    stage2_ever_ids.insert(o.id);
                                }
                                if o.sessile_anchored {
                                    anch_tot += 1;
                                    if let Some(ref flora) = o.modal_sway {
                                        anch_mod += 1;
                                        let entry = q_minmax
                                            .entry(o.id)
                                            .or_insert(([f64::INFINITY; 4], [f64::NEG_INFINITY; 4]));
                                        for (k, &qm) in flora.q.iter().enumerate() {
                                            if qm.is_finite() {
                                                peak_abs_mode_q = peak_abs_mode_q.max(qm.abs());
                                                entry.0[k] = entry.0[k].min(qm);
                                                entry.1[k] = entry.1[k].max(qm);
                                            }
                                        }
                                        let td = flora.node_displacement(flora.tip_index());
                                        let tmag =
                                            libm::sqrt(td[0] * td[0] + td[1] * td[1] + td[2] * td[2]);
                                        if tmag.is_finite() {
                                            peak_tip_disp_m = peak_tip_disp_m.max(tmag);
                                        }
                                    }
                                } else if o.modal_sway.is_some() {
                                    unanch_mod += 1;
                                }
                            }
                            max_unanchored_modal_seen = max_unanchored_modal_seen.max(unanch_mod);
                            max_anchored_modal_seen = max_anchored_modal_seen.max(anch_mod);
                            max_total_anchored_seen = max_total_anchored_seen.max(anch_tot);
                        }
                        sim(w.audit())?;
                        let end_tick = w.tick;
                        let stage2_parents_end = w
                            .life
                            .organisms
                            .iter()
                            .filter(|o| is_stage2_mus008(o))
                            .count();
                        let mut peak_to_peak_mode_q = 0.0f64;
                        for (qmin, qmax) in q_minmax.values() {
                            for k in 0..4 {
                                if qmin[k].is_finite() && qmax[k].is_finite() && qmax[k] >= qmin[k] {
                                    peak_to_peak_mode_q = peak_to_peak_mode_q.max(qmax[k] - qmin[k]);
                                }
                            }
                        }
                        let anchor_adhesion_end = anchor_adhesion_census_json(&w.life.organisms, &w);
                        let funnel_json = funnel.finalize(&w, end_tick);
                        Ok(json!({
                            "seed": sd,
                            "start_tick": base_eq.tick,
                            "end_tick": end_tick,
                            "population": w.life.organisms.len(),
                            "stage2_parents_start": stage2_parents_start,
                            "stage2_parents_end": stage2_parents_end,
                            "stage2_parents_ever": stage2_ever_ids.len(),
                            "distinct_stage2_parents_reproduced": stage2_repro_parent_ids.len(),
                            "births_from_stage2_parents": births_from_stage2_parents,
                            "births_from_stage2_start_cohort": births_from_stage2_start_cohort,
                            "births_from_any_nodes3_unanchored": births_from_any_nodes3_unanchored,
                            "births_per_stage2_parent_start": births_from_stage2_start_cohort as f64 / stage2_parents_start.max(1) as f64,
                            "births_per_stage2_parent_ever": births_from_stage2_parents as f64 / stage2_ever_ids.len().max(1) as f64,
                            "max_unanchored_modal_seen": max_unanchored_modal_seen,
                            "max_anchored_modal_seen": max_anchored_modal_seen,
                            "max_total_anchored_seen": max_total_anchored_seen,
                            "peak_abs_mode_q": peak_abs_mode_q,
                            "peak_to_peak_mode_q": peak_to_peak_mode_q,
                            "peak_tip_disp_m": peak_tip_disp_m,
                            "modal_flora_tracked_ids": q_minmax.len(),
                            "pred_bites_delta": w.life.pred_bites.saturating_sub(pbites0),
                            "predation_deaths_delta": w.life.predation_deaths.saturating_sub(pdeath0),
                            "zero_drift": w.ledger.totals() == w.initial,
                            "atomic_drift": drift(&w),
                            "anchor_adhesion_start": anchor_adhesion_start,
                            "anchor_adhesion_end": anchor_adhesion_end,
                            "funnel": funnel_json,
                        }))
                    })
                })
            })
            .collect();
        let mut out_v = Vec::with_capacity(handles.len());
        for h in handles {
            out_v.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("12k continuation thread panicked"))
                    .and_then(|r| r),
            );
        }
        out_v
    });
    let mut cont_12k_vals = Vec::with_capacity(cont_12k.len());
    for r in cont_12k {
        cont_12k_vals.push(r?);
    }
    let part_c1_report = json!({
        "ckpt_dir": ckpt_dir.display().to_string(),
        "stage2_offspring_truth_table_32draws": {
            "rate_005": tt_005,
            "rate_100": tt_100,
        },
        "continuations_12k_from_42k": cont_12k_vals,
    });
    save(out, "part_c1_stage2_offspring_and_12k.json", &part_c1_report)?;
    println!("step1-p3-probe saved to {}", out.display());
    Ok(())
}

fn run_step1_prepilot(ckpt_dir: &Path, rehearsal_seed: u64, out: &Path) -> Result<()> {
    use std::collections::BTreeSet;

    fs::create_dir_all(out)?;
    eprintln!("[step1-prepilot] Starting Probe 1: one_founder_turnover (seed=20261198)");

    // =========================================================================
    // Probe 1: Single-founder clonal turnover under R2-fl050 (excision disabled)
    // =========================================================================
    let probe1_report = {
        let mut w = sim(World::new(20261198))?;
        w.patho.excision_enabled = false;
        for _ in 0..16_000u64 {
            sim(w.step())?;
        }
        ensure!(
            w.patho.field.total_mass() == 0,
            "Probe 1: expected 0 extracellular field mass after 16k with excision disabled"
        );
        ensure!(
            w.patho.viral_mass_total() == 0 && w.patho.arena.strains().is_empty(),
            "Probe 1: expected 0 viral strains/mass after 16k with excision disabled"
        );
        let mut cell_counts = BTreeMap::<usize, usize>::new();
        for o in &w.life.organisms {
            *cell_counts.entry(o.cell % CELLS).or_default() += 1;
        }
        let rank_key = |o: &sim_life::Organism| -> (usize, i64, std::cmp::Reverse<u64>) {
            (
                cell_counts.get(&(o.cell % CELLS)).copied().unwrap_or(0),
                o.biomass,
                std::cmp::Reverse(o.id),
            )
        };
        let founder_idx = w
            .life
            .organisms
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o.land.is_none()
                    && o.biomass >= 30
                    && o.biomass.saturating_sub(o.structural_biomass()) >= 20
            })
            .max_by_key(|(_, o)| rank_key(o))
            .or_else(|| {
                w.life
                    .organisms
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.biomass >= 30)
                    .max_by_key(|(_, o)| rank_key(o))
            })
            .or_else(|| {
                w.life
                    .organisms
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, o)| rank_key(o))
            })
            .map(|(i, _)| i)
            .ok_or_else(|| anyhow::anyhow!("Probe 1: no live organisms at tick 16000"))?;
        let (founder_host_id, founder_cell, founder_biomass, founder_struct, founder_avail, founder_tag) = {
            let o = &w.life.organisms[founder_idx];
            let sb = o.structural_biomass();
            (
                o.id,
                o.cell % CELLS,
                o.biomass,
                sb,
                o.biomass.saturating_sub(sb),
                o.genome.surface_tags[0],
            )
        };
        let founder_cell_pop = cell_counts.get(&founder_cell).copied().unwrap_or(0);
        let mut strain = sim_patho::strain::MobileStrain::new_excised(
            0,
            w.tick,
            !founder_tag,
            0x1234_5678_9ABC_DEF0,
            [None, None],
        );
        strain.hijack_rate = 0.11;
        strain.burst_threshold = 20;
        strain.latency_prob = 0.0;
        strain.mut_rate = 0.65;
        let founder_sid = w
            .patho
            .arena
            .insert_custom(strain)
            .map_err(anyhow::Error::msg)?;
        let fund_cell = if w.life.bed_detritus(founder_cell) >= 3 {
            founder_cell
        } else {
            (0..CELLS)
                .max_by_key(|&c| w.life.bed_detritus(c))
                .expect("at least one cell")
        };
        ensure!(
            w.life.bed_detritus(fund_cell) >= 3,
            "Probe 1: insufficient bed_detritus ({}) to inoculate 3 umol",
            w.life.bed_detritus(fund_cell)
        );
        w.life.debit_bed_detritus(fund_cell, 3);
        w.patho
            .inoculate_host(
                founder_host_id,
                founder_sid,
                3,
                false,
                Pool::Detritus,
                &mut w.ledger,
            )
            .map_err(anyhow::Error::msg)?;
        ensure!(
            w.patho.field.total_mass() == 0,
            "Probe 1: expected field_mass == 0 right after intracellular inoculation"
        );
        ensure!(
            w.patho.viral_mass_total() == 3,
            "Probe 1: expected viral_mass_total == 3 right after inoculation"
        );
        sim(w.audit())?;

        let mut first_field_mass_tick: Option<u64> = None;
        let mut first_burst_tick: Option<u64> = None;
        let mut first_secondary_host_tick: Option<u64> = None;
        let mut secondary_hosts_ever: BTreeSet<u64> = BTreeSet::new();
        let mut peak_infected_hosts = w.live_viral_prevalence().live_infected;
        let mut peak_field_mass_umol = w.patho.field.total_mass();
        let mut peak_viral_mass_umol = w.patho.viral_mass_total();
        let mut peak_active_strains = w.patho.extant_viral_strain_count();
        let mut series = Vec::new();

        for step_k in 1..=12_000u64 {
            sim(w.step())?;
            let f_mass = w.patho.field.total_mass();
            let v_mass = w.patho.viral_mass_total();
            if first_field_mass_tick.is_none() && f_mass > 0 {
                first_field_mass_tick = Some(w.tick);
            }
            if first_burst_tick.is_none() && w.patho.total_bursts > 0 {
                first_burst_tick = Some(w.tick);
            }
            for (&hid, h) in &w.patho.hosts {
                if hid != founder_host_id && h.infections.iter().any(|s| s.is_some()) {
                    secondary_hosts_ever.insert(hid);
                    if first_secondary_host_tick.is_none() {
                        first_secondary_host_tick = Some(w.tick);
                    }
                }
            }
            peak_field_mass_umol = peak_field_mass_umol.max(f_mass);
            peak_viral_mass_umol = peak_viral_mass_umol.max(v_mass);
            if step_k % 32 == 0 || step_k == 12_000 {
                let prev = w.live_viral_prevalence();
                peak_infected_hosts = peak_infected_hosts.max(prev.live_infected);
                peak_active_strains = peak_active_strains.max(w.patho.extant_viral_strain_count());
            }
            if step_k % 1_000 == 0 {
                let prev = w.live_viral_prevalence();
                series.push(json!({
                    "step": step_k,
                    "tick": w.tick,
                    "population": prev.live_population,
                    "infected_hosts": prev.live_infected,
                    "secondary_hosts_ever": secondary_hosts_ever.len(),
                    "field_mass_umol": f_mass,
                    "viral_mass_umol": v_mass,
                    "active_strains": w.patho.extant_viral_strain_count(),
                    "total_bursts": w.patho.total_bursts,
                    "total_clearances": w.patho.total_clearances,
                    "total_deaths_lysis": w.patho.total_deaths_lysis,
                }));
            }
        }
        sim(w.audit())?;
        let final_prev = w.live_viral_prevalence();
        let secondary_before_first_burst = first_secondary_host_tick
            .is_some_and(|st| first_burst_tick.is_none_or(|bt| st < bt));
        json!({
            "seed": 20261198,
            "warmup_ticks": 16000,
            "run_ticks": 12000,
            "founder_host_id": founder_host_id,
            "founder_cell": founder_cell,
            "funded_cell": fund_cell,
            "founder_cell_pop": founder_cell_pop,
            "founder_biomass_umol": founder_biomass,
            "founder_structural_biomass_umol": founder_struct,
            "founder_avail_biomass_umol": founder_avail,
            "founder_sid": founder_sid,
            "first_field_mass_tick": first_field_mass_tick,
            "first_burst_tick": first_burst_tick,
            "first_secondary_host_tick": first_secondary_host_tick,
            "secondary_before_first_burst": secondary_before_first_burst,
            "distinct_secondary_hosts_ever": secondary_hosts_ever.len(),
            "total_excisions": w.patho.total_excisions,
            "total_bursts": w.patho.total_bursts,
            "total_clearances": w.patho.total_clearances,
            "total_transductions": w.patho.total_transductions,
            "total_deaths_lysis": w.patho.total_deaths_lysis,
            "peak_infected_hosts": peak_infected_hosts,
            "peak_field_mass_umol": peak_field_mass_umol,
            "peak_viral_mass_umol": peak_viral_mass_umol,
            "peak_active_strains": peak_active_strains,
            "final_population": final_prev.live_population,
            "final_infected_hosts": final_prev.live_infected,
            "final_dormant_infected_spores": final_prev.dormant_infected,
            "final_field_mass_umol": w.patho.field.total_mass(),
            "final_viral_mass_umol": w.patho.viral_mass_total(),
            "final_active_strains": w.patho.extant_viral_strain_count(),
            "founder_host_alive_at_end": w.life.organisms.iter().any(|o| o.id == founder_host_id),
            "arena_capacity_audit": arena_capacity_audit(&w),
            "zero_drift": w.ledger.totals() == w.initial,
            "atomic_drift": drift(&w),
            "series": series,
        })
    };
    save(out, "one_founder_turnover.json", &probe1_report)?;
    eprintln!(
        "[step1-prepilot] Probe 1 saved: sec_hosts={} bursts={} first_burst={:?} final_inf={}",
        probe1_report["distinct_secondary_hosts_ever"],
        probe1_report["total_bursts"],
        probe1_report["first_burst_tick"],
        probe1_report["final_infected_hosts"]
    );

    // =========================================================================
    // Probe 2: Equilibrated 7-arm exp4 + virus-free crossover on 20261126 & 20261130
    // =========================================================================
    eprintln!("[step1-prepilot] Starting Probe 2: exp4_r2 on 20261126 & 20261130");
    let load_and_eq = |sd: u64| -> Result<(Value, Value, Value)> {
        let p = ckpt_dir.join(format!("pilot_{sd}_40000.gnsz"));
        let bytes = fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        let u = unpack_with_provenance(&bytes)?;
        let w_orig = u.world;
        ensure!(w_orig.ledger.totals() == w_orig.initial, "seed {sd}: nonzero ledger drift on unpack");
        let p0 = w_orig.live_viral_prevalence();
        let mut w_eq = w_orig.clone();
        for _ in 1..=2_000u64 {
            sim(w_eq.step())?;
        }
        sim(w_eq.audit())?;
        ensure!(w_eq.ledger.totals() == w_eq.initial, "seed {sd}: nonzero ledger drift after 2k eq");
        let p1 = w_eq.live_viral_prevalence();
        let eq_meta = json!({
            "seed": sd,
            "pre_eq_tick": w_orig.tick,
            "pre_eq_population": p0.live_population,
            "pre_eq_prevalence": p0.live_prevalence,
            "pre_eq_infected": p0.live_infected,
            "pre_eq_field_mass_umol": w_orig.patho.field.total_mass(),
            "pre_eq_viral_mass_umol": w_orig.patho.viral_mass_total(),
            "post_eq_tick": w_eq.tick,
            "post_eq_population": p1.live_population,
            "post_eq_prevalence": p1.live_prevalence,
            "post_eq_infected": p1.live_infected,
            "post_eq_active_strains": w_eq.patho.extant_viral_strain_count(),
            "post_eq_field_mass_umol": w_eq.patho.field.total_mass(),
            "post_eq_viral_mass_umol": w_eq.patho.viral_mass_total(),
            "zero_drift": w_eq.ledger.totals() == w_eq.initial,
            "atomic_drift": drift(&w_eq),
        });
        let raw = dissect_step1q_probe(&w_eq, true, true, None, 4_000, false);
        let arm_keys = [
            "motor_off_uniform",
            "motor_on_uniform",
            "motor_on_blind_uniform",
            "motor_off_patchy",
            "motor_on_intact_patchy",
            "motor_on_blind_patchy",
            "motor_on_reversed_patchy",
        ];
        let summarize_suite = |suite: &Value| -> Value {
            let mut m = serde_json::Map::new();
            let mut extinct_arms = Vec::<String>::new();
            for &k in &arm_keys {
                let a = &suite[k];
                let alive = a["clade_alive"].as_i64().unwrap_or(0);
                if alive == 0 {
                    extinct_arms.push(k.to_string());
                }
                let viral_lysis_deaths = a["death_causes"]
                    .get("ViralLysis")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                m.insert(
                    k.to_string(),
                    json!({
                        "seeded": a["seeded"],
                        "clade_alive": alive,
                        "clade_living_founders": a["clade_living_founders"],
                        "clade_living_descendants": a["clade_living_descendants"],
                        "descendants_ever": a["descendants_ever"],
                        "total_ingested_clade": a["total_ingested_clade"],
                        "organic_budget_residual": a["organic_budget_residual"],
                        "end_live_prevalence": a["end_live_prevalence"],
                        "death_causes": a["death_causes"],
                        "viral_lysis_deaths": viral_lysis_deaths,
                        "clade_viral_hijacked_umol": a["clade_viral_hijacked_umol"],
                        "clade_viral_replication_atp_uj": a["clade_viral_replication_atp_uj"],
                        "clade_viral_cleared_umol": a["clade_viral_cleared_umol"],
                        "clade_viral_salvaged_umol": a["clade_viral_salvaged_umol"],
                        "clade_immune_atp_uj": a["clade_immune_atp_uj"],
                        "clade_total_patho_atp_uj": a["clade_total_patho_atp_uj"],
                    }),
                );
            }
            m.insert("extinct_arms".to_string(), json!(extinct_arms));
            m.insert("uniform_motor_on_minus_off".to_string(), suite["uniform_motor_on_minus_off"].clone());
            m.insert("patchy_motor_on_minus_off".to_string(), suite["patchy_motor_on_minus_off"].clone());
            m.insert("patchy_minus_uniform_motor_effect".to_string(), suite["patchy_minus_uniform_motor_effect"].clone());
            m.insert("patchy_intact_minus_blind".to_string(), suite["patchy_intact_minus_blind"].clone());
            m.insert("uniform_intact_minus_blind".to_string(), suite["uniform_intact_minus_blind"].clone());
            m.insert("patch_specific_taxis_did".to_string(), suite["patch_specific_taxis_did"].clone());
            m.insert("patchy_intact_minus_reversed".to_string(), suite["patchy_intact_minus_reversed"].clone());
            Value::Object(m)
        };
        let summary = json!({
            "endemic": summarize_suite(&raw["exp4_within_body_crossover"]),
            "virus_free": summarize_suite(&raw["exp4_virus_free_crossover"]),
        });
        Ok((eq_meta, summary, raw))
    };
    let (eq26_meta, sum26, exp4_raw_26) = load_and_eq(20261126)?;
    eprintln!("[step1-prepilot] Probe 2 seed 20261126 done");
    let (eq30_meta, sum30, exp4_raw_30) = load_and_eq(20261130)?;
    eprintln!("[step1-prepilot] Probe 2 seed 20261130 done");
    let exp4_report = json!({
        "ckpt_dir": ckpt_dir.display().to_string(),
        "equilibration_2k": {
            "seed_20261126": eq26_meta,
            "seed_20261130": eq30_meta,
        },
        "exp4_summary": {
            "seed_20261126": sum26,
            "seed_20261130": sum30,
        },
        "exp4_raw_20261126": exp4_raw_26,
        "exp4_raw_20261130": exp4_raw_30,
    });
    save(out, "exp4_r2.json", &exp4_report)?;
    eprintln!("[step1-prepilot] exp4_r2.json saved");

    // =========================================================================
    // Probe 3: Fresh independent 0 -> 40k rehearsal on `rehearsal_seed`
    // =========================================================================
    eprintln!("[step1-prepilot] Starting Probe 3: fresh 0 -> 40k rehearsal (seed={rehearsal_seed})");
    #[derive(Clone, Default)]
    struct FounderTrack {
        excised_tick: u64,
        strains_created: u64,
        ever_had_field_mass: bool,
        first_host_entry_tick: Option<u64>,
        ever_hosts: BTreeSet<u64>,
        peak_live_hosts: usize,
    }
    let resolve_founder_iterative = |arena: &sim_patho::strain::StrainArena, sid: u32| -> u32 {
        let mut cur = sid;
        let mut visited = BTreeSet::new();
        while let Some(st) = arena.get(cur) {
            if st.parent_id == 0 || !visited.insert(cur) || arena.get(st.parent_id).is_none() {
                break;
            }
            cur = st.parent_id;
        }
        cur
    };

    let mut w_fresh = sim(World::new(rehearsal_seed))?;
    w_fresh.patho.excision_enabled = true;
    w_fresh.life.track_stroke_telemetry = true;
    w_fresh.life.track_ecology_ledger = true;
    w_fresh.patho_clade_log = Some(BTreeMap::new());

    let mut funnel = D5bFunnelTracker::new(&w_fresh);
    let mut strain_to_founder: BTreeMap<u32, u32> = BTreeMap::new();
    let mut founder_stats: BTreeMap<u32, FounderTrack> = BTreeMap::new();
    let mut eligible_newborns: u64 = 0;

    let mut max_unanchored_modal_seen = 0usize;
    let mut max_anchored_modal_seen = 0usize;
    let mut max_total_anchored_seen = 0usize;
    let mut peak_abs_mode_q = 0.0f64;
    let mut peak_tip_disp_m = 0.0f64;
    let mut q_minmax: BTreeMap<u64, ([f64; 4], [f64; 4])> = BTreeMap::new();

    for _step_k in 1..=40_000u64 {
        sim(w_fresh.step())?;
        let t_now = w_fresh.tick;
        eligible_newborns += w_fresh.life.last_step_births.len() as u64;
        funnel.observe_tick(&w_fresh, t_now);

        for (&sid, s) in w_fresh.patho.arena.strains() {
            let founder = if let Some(&f) = strain_to_founder.get(&sid) {
                f
            } else {
                let f = if s.parent_id == 0 {
                    sid
                } else {
                    strain_to_founder
                        .get(&s.parent_id)
                        .copied()
                        .unwrap_or_else(|| resolve_founder_iterative(&w_fresh.patho.arena, s.parent_id))
                };
                strain_to_founder.insert(sid, f);
                let ft = founder_stats.entry(f).or_insert_with(|| FounderTrack {
                    excised_tick: s.born_tick,
                    ..FounderTrack::default()
                });
                ft.strains_created += 1;
                if sid == f {
                    ft.excised_tick = s.born_tick;
                }
                f
            };
            if s.field_mass > 0 {
                if let Some(ft) = founder_stats.get_mut(&founder) {
                    ft.ever_had_field_mass = true;
                }
            }
        }
        let mut live_by_founder: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
        for (&hid, h) in &w_fresh.patho.hosts {
            for slot in h.infections.iter().flatten() {
                let founder = strain_to_founder
                    .get(&slot.strain_id)
                    .copied()
                    .unwrap_or_else(|| resolve_founder_iterative(&w_fresh.patho.arena, slot.strain_id));
                live_by_founder.entry(founder).or_default().insert(hid);
                let ft = founder_stats.entry(founder).or_default();
                if ft.first_host_entry_tick.is_none() {
                    ft.first_host_entry_tick = Some(t_now);
                }
                ft.ever_hosts.insert(hid);
            }
        }
        for (founder, hset) in &live_by_founder {
            if let Some(ft) = founder_stats.get_mut(founder) {
                ft.peak_live_hosts = ft.peak_live_hosts.max(hset.len());
            }
        }

        let mut unanch_mod = 0usize;
        let mut anch_mod = 0usize;
        let mut anch_tot = 0usize;
        for o in &w_fresh.life.organisms {
            if o.sessile_anchored {
                anch_tot += 1;
                if let Some(ref flora) = o.modal_sway {
                    anch_mod += 1;
                    let entry = q_minmax
                        .entry(o.id)
                        .or_insert(([f64::INFINITY; 4], [f64::NEG_INFINITY; 4]));
                    for (k, &qm) in flora.q.iter().enumerate() {
                        if qm.is_finite() {
                            peak_abs_mode_q = peak_abs_mode_q.max(qm.abs());
                            entry.0[k] = entry.0[k].min(qm);
                            entry.1[k] = entry.1[k].max(qm);
                        }
                    }
                    let td = flora.node_displacement(flora.tip_index());
                    let tmag = libm::sqrt(td[0] * td[0] + td[1] * td[1] + td[2] * td[2]);
                    if tmag.is_finite() {
                        peak_tip_disp_m = peak_tip_disp_m.max(tmag);
                    }
                }
            } else if o.modal_sway.is_some() {
                unanch_mod += 1;
            }
        }
        max_unanchored_modal_seen = max_unanchored_modal_seen.max(unanch_mod);
        max_anchored_modal_seen = max_anchored_modal_seen.max(anch_mod);
        max_total_anchored_seen = max_total_anchored_seen.max(anch_tot);
    }

    sim(w_fresh.audit())?;
    ensure!(
        max_unanchored_modal_seen == 0,
        "Probe 3: unanchored modal_sway detected ({max_unanchored_modal_seen})"
    );
    ensure!(
        w_fresh.ledger.totals() == w_fresh.initial,
        "Probe 3: non-zero atomic drift at tick 40000"
    );

    let funnel_json = funnel.finalize(&w_fresh, 40_000);
    w_fresh.patho_clade_log = None;
    w_fresh.life.track_stroke_telemetry = false;
    w_fresh.life.track_ecology_ledger = false;

    let mut extant_founders_at_40k = BTreeSet::new();
    for st in w_fresh.patho.arena.extant_strains() {
        let f = strain_to_founder
            .get(&st.id)
            .copied()
            .unwrap_or_else(|| resolve_founder_iterative(&w_fresh.patho.arena, st.id));
        extant_founders_at_40k.insert(f);
    }
    let founders_ever_field_mass = founder_stats.values().filter(|f| f.ever_had_field_mass).count();
    let founders_with_host_entry = founder_stats.values().filter(|f| f.first_host_entry_tick.is_some()).count();
    let founders_with_ge2_hosts = founder_stats.values().filter(|f| f.ever_hosts.len() >= 2).count();
    let mut top_founders_vec: Vec<(u32, &FounderTrack)> = founder_stats.iter().map(|(&id, f)| (id, f)).collect();
    top_founders_vec.sort_by(|a, b| b.1.ever_hosts.len().cmp(&a.1.ever_hosts.len()).then_with(|| a.0.cmp(&b.0)));
    let top_founders_json: Vec<Value> = top_founders_vec
        .into_iter()
        .take(10)
        .map(|(fid, ft)| {
            json!({
                "founder_sid": fid,
                "excised_tick": ft.excised_tick,
                "strains_created": ft.strains_created,
                "ever_had_field_mass": ft.ever_had_field_mass,
                "first_host_entry_tick": ft.first_host_entry_tick,
                "ever_hosts": ft.ever_hosts.len(),
                "peak_live_hosts": ft.peak_live_hosts,
                "extant_at_40k": extant_founders_at_40k.contains(&fid),
            })
        })
        .collect();

    let mut basal_all_zero = true;
    for vent in [false, true] {
        let b = sim_life::brain::PredictiveForebrain::from_genome(&sim_life::development::basal(vent));
        if b.w_act.iter().flatten().any(|&x| x != 0.0)
            || b.w_reflex.iter().flatten().any(|&x| x != 0.0)
            || b.w_val.iter().any(|&x| x != 0.0)
        {
            basal_all_zero = false;
        }
    }
    let mut mirror_bias_max = 0.0f64;
    for side in [-1.0f64, 1.0] {
        let mut b = sim_life::brain::PredictiveForebrain::from_genome(&sim_life::development::basal(false));
        let mut s = protocol::LocalSensoryInput::default();
        for h_i in 0..16 {
            s.eye_hexels[h_i] = if (h_i % 4 < 2) ^ (side > 0.0) { 0.9 } else { 0.1 };
        }
        s.reserves = 0.5;
        b.observe_full(&s, [0.0; 4], 0.04, 0.2, 0, sim_life::mechanics::DT);
        mirror_bias_max = mirror_bias_max.max(b.action_vec()[1].abs());
    }

    let (cohort_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(&w_fresh.life.organisms);
    let (diag_b1, _) = sim_life::taxis_assay_cohort_opts_r2(
        &w_fresh.life.organisms,
        cohort_tier,
        &cohort_idx,
        w_fresh.seed,
        1.0,
        0.05,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanTransfer,
        w_fresh.life.use_prepaid_stroke_escrow,
        w_fresh.life.disable_fixed_rollout_candidates,
        w_fresh.life.use_funded_target_slew,
        w_fresh.life.use_settled_interoception,
    );
    let (diag_raw, _) = sim_life::taxis_assay_cohort_opts_r2(
        &w_fresh.life.organisms,
        cohort_tier,
        &cohort_idx,
        w_fresh.seed,
        1.0,
        0.05,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::RawLive,
        w_fresh.life.use_prepaid_stroke_escrow,
        w_fresh.life.disable_fixed_rollout_candidates,
        w_fresh.life.use_funded_target_slew,
        w_fresh.life.use_settled_interoception,
    );
    let (diag_reset, _) = sim_life::taxis_assay_cohort_opts_r2(
        &w_fresh.life.organisms,
        cohort_tier,
        &cohort_idx,
        w_fresh.seed,
        1.0,
        0.0,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::GenomeReset,
        w_fresh.life.use_prepaid_stroke_escrow,
        w_fresh.life.disable_fixed_rollout_candidates,
        w_fresh.life.use_funded_target_slew,
        w_fresh.life.use_settled_interoception,
    );
    let ablation_audit = cohort_ablation_audit(
        &w_fresh.life.organisms,
        w_fresh.seed,
        w_fresh.life.use_prepaid_stroke_escrow,
        w_fresh.life.disable_fixed_rollout_candidates,
        w_fresh.life.use_funded_target_slew,
        w_fresh.life.use_settled_interoception,
    );
    let anchor_adhesion_end = anchor_adhesion_census_json(&w_fresh.life.organisms, &w_fresh);
    let prev_40k = w_fresh.live_viral_prevalence();
    let stage2_mus008_count = w_fresh
        .life
        .organisms
        .iter()
        .filter(|o| !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08)
        .count();
    let stage2_nodes3_unanchored = w_fresh
        .life
        .organisms
        .iter()
        .filter(|o| !o.sessile_anchored && o.nodes >= 3)
        .count();
    let stage3_count = w_fresh
        .life
        .organisms
        .iter()
        .filter(|o| is_stage3_state(o.nodes, o.sessile_anchored, o.expr.muscle, o.expr.neural))
        .count();
    let neural_gt002_count = w_fresh
        .life
        .organisms
        .iter()
        .filter(|o| o.expr.neural > 0.02)
        .count();
    let neural_gt005_count = w_fresh
        .life
        .organisms
        .iter()
        .filter(|o| o.expr.neural > 0.05)
        .count();
    let mut peak_to_peak_mode_q = 0.0f64;
    for (qmin, qmax) in q_minmax.values() {
        for k in 0..4 {
            if qmin[k].is_finite() && qmax[k].is_finite() && qmax[k] >= qmin[k] {
                peak_to_peak_mode_q = peak_to_peak_mode_q.max(qmax[k] - qmin[k]);
            }
        }
    }

    let ckpt_path = out.join(format!("rehearsal_{rehearsal_seed}_40k.gnsz"));
    let (ckpt_hash, ckpt_bytes) = pack(&w_fresh)?;
    fs::write(&ckpt_path, ckpt_bytes)?;

    let fresh_report = json!({
        "seed": rehearsal_seed,
        "tick": w_fresh.tick,
        "checkpoint": ckpt_path.display().to_string(),
        "checkpoint_hash": ckpt_hash,
        "population": prev_40k.live_population,
        "live_infected": prev_40k.live_infected,
        "dormant_infected": prev_40k.dormant_infected,
        "live_prevalence": prev_40k.live_prevalence,
        "extant_viral_strains": w_fresh.patho.extant_viral_strain_count(),
        "field_mass_umol": w_fresh.patho.field.total_mass(),
        "viral_mass_umol": w_fresh.patho.viral_mass_total(),
        "particle_umol": w_fresh.patho.particle_total(),
        "total_excisions": w_fresh.patho.total_excisions,
        "total_bursts": w_fresh.patho.total_bursts,
        "total_clearances": w_fresh.patho.total_clearances,
        "total_transductions": w_fresh.patho.total_transductions,
        "total_deaths_lysis": w_fresh.patho.total_deaths_lysis,
        "pred_bites": w_fresh.life.pred_bites,
        "predation_deaths": w_fresh.life.predation_deaths,
        "stage2_count": stage2_mus008_count,
        "stage2_nodes3_unanchored": stage2_nodes3_unanchored,
        "stage3_count": stage3_count,
        "neural_active_count": neural_gt002_count,
        "neural_gt005_count": neural_gt005_count,
        "basal_all_zero": basal_all_zero,
        "mirror_bias_max": mirror_bias_max,
        "top32": {
            "tier": cohort_tier,
            "cohort_len": cohort_idx.len(),
            "v_ratio": diag_b1.v_ratio,
            "taxis_gain": diag_b1.taxis_gain,
            "dx_real": diag_b1.dx_real,
            "dx_shuf": diag_b1.dx_shuf,
        },
        "raw_live_top32": {
            "v_ratio": diag_raw.v_ratio,
            "taxis_gain": diag_raw.taxis_gain,
            "dx_real": diag_raw.dx_real,
            "dx_shuf": diag_raw.dx_shuf,
        },
        "reset_heritable_top32": {
            "v_ratio": diag_reset.v_ratio,
            "taxis_gain": diag_reset.taxis_gain,
            "dx_real": diag_reset.dx_real,
            "dx_shuf": diag_reset.dx_shuf,
        },
        "ablation_audit": ablation_audit,
        "modal_sway": {
            "max_unanchored_modal_seen": max_unanchored_modal_seen,
            "max_anchored_modal_seen": max_anchored_modal_seen,
            "max_total_anchored_seen": max_total_anchored_seen,
            "peak_abs_mode_q": peak_abs_mode_q,
            "peak_to_peak_mode_q": peak_to_peak_mode_q,
            "peak_tip_disp_m": peak_tip_disp_m,
            "modal_flora_tracked_ids": q_minmax.len(),
        },
        "anchor_adhesion_end": anchor_adhesion_end,
        "founder_turnover": {
            "total_excisions": w_fresh.patho.total_excisions,
            "eligible_newborns": eligible_newborns,
            "founders_tracked": founder_stats.len(),
            "founders_ever_field_mass": founders_ever_field_mass,
            "founders_with_host_entry": founders_with_host_entry,
            "founders_with_ge2_hosts": founders_with_ge2_hosts,
            "founders_extant_at_40k": extant_founders_at_40k.len(),
            "top_founders": top_founders_json,
        },
        "funnel": funnel_json,
        "arena_capacity_audit": arena_capacity_audit(&w_fresh),
        "zero_drift": w_fresh.ledger.totals() == w_fresh.initial,
        "atomic_drift": drift(&w_fresh),
    });
    save(out, &format!("fresh_40k_{rehearsal_seed}.json"), &fresh_report)?;
    eprintln!(
        "[step1-prepilot] Probe 3 saved: pop={} inf={} s2={} s4_recs={} v_ratio={:.3} taxis_gain={:.4}",
        fresh_report["population"],
        fresh_report["live_infected"],
        fresh_report["stage2_count"],
        fresh_report["funnel"]["stage4_paid_records_count"],
        diag_b1.v_ratio,
        diag_b1.taxis_gain
    );

    // =========================================================================
    // Probe 4: 60k Gate 2C twins directly from fresh rehearsal checkpoint
    // =========================================================================
    eprintln!("[step1-prepilot] Starting Probe 4: 60k Gate 2C twins from rehearsal_{rehearsal_seed}_40k");
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let viral_ticks = contract.get_u64("gate2.c", "ticks").map_err(anyhow::Error::msg)?;
    let trigger_prev = contract
        .get_f64("gate2.c", "natural_prevalence_trigger")
        .map_err(anyhow::Error::msg)?;

    let init_prev = w_fresh.live_viral_prevalence();
    let nat_prev = init_prev.live_prevalence;
    let mut seed_template = w_fresh;
    let mut seeded_strains = Vec::new();
    let seeded_by_excision = nat_prev < trigger_prev;
    if seeded_by_excision {
        seeded_strains = sim(seed_template.seed_viral_strains(3))?;
        ensure!(
            !seeded_strains.is_empty(),
            "Probe 4: Gate 2C seeding triggered (live_prevalence={nat_prev}) but excised 0 strains"
        );
    }

    let mut base_s2f = strain_to_founder;
    for (&sid, s) in seed_template.patho.arena.strains() {
        if !base_s2f.contains_key(&sid) {
            let f = if s.parent_id == 0 {
                sid
            } else {
                base_s2f
                    .get(&s.parent_id)
                    .copied()
                    .unwrap_or_else(|| resolve_founder_iterative(&seed_template.patho.arena, s.parent_id))
            };
            base_s2f.insert(sid, f);
        }
    }

    let mut results = BTreeMap::new();
    let mut on_host_updates = 0u64;
    let mut on_field_updates = 0u64;
    let mut off_host_updates = 0u64;
    let mut off_field_updates = 0u64;

    let fork_runs: Result<Vec<(&'static str, Value, u64, u64)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = [("immune_on", true), ("immune_off", false)]
            .into_iter()
            .map(|(label, immune_on)| {
                let mut fork = seed_template.clone();
                let mut local_s2f = base_s2f.clone();
                let base_host_updates = fork.patho_host_updates_run;
                let base_field_updates = fork.patho_field_updates_run;
                sc.spawn(move || -> Result<(&'static str, Value, u64, u64)> {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(6)
                        .stack_size(8 * 1024 * 1024)
                        .build()?;
                    pool.install(|| -> Result<(&'static str, Value, u64, u64)> {
                        fork.patho.set_immune_enabled(immune_on);
                        let start = fork.tick;
                        let start_excisions = fork.patho.total_excisions;
                        let mut tracker = ViralPersistenceTracker::new(
                            start_excisions,
                            fork.patho.has_live_virus(),
                        );
                        let mut series = Vec::new();
                        for step in 1..=viral_ticks {
                            sim(fork.step())?;
                            for (&sid, s) in fork.patho.arena.strains() {
                                if !local_s2f.contains_key(&sid) {
                                    let f = if s.parent_id == 0 {
                                        sid
                                    } else {
                                        local_s2f.get(&s.parent_id).copied().unwrap_or_else(|| {
                                            resolve_founder_iterative(&fork.patho.arena, s.parent_id)
                                        })
                                    };
                                    local_s2f.insert(sid, f);
                                }
                            }
                            tracker.observe_tick(
                                step,
                                fork.patho.has_live_virus(),
                                fork.patho.total_excisions,
                            );
                            if step % 500 == 0 || step == viral_ticks {
                                let prev_snap = fork.live_viral_prevalence();
                                let v_mass = fork.patho.viral_mass_total();
                                let extant_s = fork.patho.extant_viral_strain_count();
                                tracker.sample_peaks(prev_snap.live_infected, extant_s, v_mass);
                                if step % 2_000 == 0 || step == viral_ticks {
                                    series.push(json!({
                                        "step": step,
                                        "tick": fork.tick,
                                        "population": prev_snap.live_population,
                                        "infected_hosts": prev_snap.live_infected,
                                        "dormant_infected_spores": prev_snap.dormant_infected,
                                        "prevalence": prev_snap.live_prevalence,
                                        "active_strains": extant_s,
                                        "extant_viral_strains": extant_s,
                                        "viral_mass_umol": v_mass,
                                        "particle_umol": fork.patho.particle_total(),
                                        "total_transductions": fork.patho.total_transductions,
                                        "total_clearances": fork.patho.total_clearances,
                                        "total_bursts": fork.patho.total_bursts,
                                    }));
                                }
                            }
                        }
                        sim(fork.audit())?;
                        let summary = tracker.finalize();
                        let persistence_ticks = summary.max_continuous_ticks;
                        let final_prev = fork.live_viral_prevalence();
                        let omega = fork.patho.arena.omega_summary();
                        let lineage_subs = collect_lineage_subs(&fork.patho.arena);
                        let zero_denom_tip_count = lineage_subs.iter().filter(|r| r[1] == 0).count();
                        let unweighted_mean_omega_smoothed = if lineage_subs.is_empty() {
                            0.0
                        } else {
                            lineage_subs
                                .iter()
                                .map(|r| (f64::from(r[0]) + 0.5) / (f64::from(r[1]) + 0.5))
                                .sum::<f64>()
                                / lineage_subs.len() as f64
                        };
                        let mut post_fork_only_strains_count = 0usize;
                        let mut by_founder: BTreeMap<u32, (usize, usize, u64, u64)> = BTreeMap::new();
                        for st in fork.patho.arena.extant_strains() {
                            if st.born_tick > start {
                                post_fork_only_strains_count += 1;
                            }
                            let f = local_s2f
                                .get(&st.id)
                                .copied()
                                .unwrap_or_else(|| resolve_founder_iterative(&fork.patho.arena, st.id));
                            let entry = by_founder.entry(f).or_insert((0, 0, 0, 0));
                            entry.0 += 1;
                            if st.born_tick > start {
                                entry.1 += 1;
                            }
                            entry.2 += u64::from(st.key_substitutions);
                            entry.3 += u64::from(st.neutral_substitutions);
                        }
                        let mut founder_rows: Vec<(u32, usize, usize, u64, u64)> = by_founder
                            .iter()
                            .map(|(&f, &(tips, pf_tips, k_s, n_s))| (f, tips, pf_tips, k_s, n_s))
                            .collect();
                        founder_rows.sort_by(|a, b| (b.3 + b.4).cmp(&(a.3 + a.4)).then_with(|| a.0.cmp(&b.0)));
                        let founder_rows_json: Vec<Value> = founder_rows
                            .into_iter()
                            .take(16)
                            .map(|(f, tips, pf_tips, k_s, n_s)| {
                                json!({
                                    "founder_sid": f,
                                    "tips": tips,
                                    "post_fork_tips": pf_tips,
                                    "sum_key_subs": k_s,
                                    "sum_neutral_subs": n_s,
                                })
                            })
                            .collect();
                        let post_fork_founder_summary = json!({
                            "extant_founder_count": by_founder.len(),
                            "post_fork_only_strains_count": post_fork_only_strains_count,
                            "top_founders_by_subs": founder_rows_json,
                        });
                        let ep_json: Vec<[u64; 3]> = summary
                            .episodes
                            .iter()
                            .map(|&(a, b, len)| [a, b, len])
                            .collect();
                        let val = json!({
                            "immune_enabled": immune_on,
                            "start_tick": start,
                            "end_tick": fork.tick,
                            "persistence_ticks": persistence_ticks,
                            "peak_infected_hosts": summary.peak_infected_hosts,
                            "peak_active_strains": summary.peak_extant_viral_strains,
                            "peak_extant_viral_strains": summary.peak_extant_viral_strains,
                            "peak_viral_mass_umol": summary.peak_viral_mass_umol,
                            "extinction_transitions": summary.extinction_transitions,
                            "reappearances": summary.reappearances,
                            "viral_persistence_gap_count": summary.reappearances,
                            "viral_persistence_episodes": ep_json,
                            "new_excisions_during_run": fork.patho.total_excisions.saturating_sub(start_excisions),
                            "re_excisions_after_gap": summary.re_excisions_after_gap,
                            "final_population": final_prev.live_population,
                            "final_infected_hosts": final_prev.live_infected,
                            "final_live_infected_hosts": final_prev.live_infected,
                            "final_dormant_infected_spores": final_prev.dormant_infected,
                            "final_viral_mass_umol": fork.patho.viral_mass_total(),
                            "final_extant_viral_strains": fork.patho.extant_viral_strain_count(),
                            "final_microbiome_umol": fork.patho.microbiome_total(),
                            "final_particle_umol": fork.patho.particle_total(),
                            "total_excisions": fork.patho.total_excisions,
                            "total_transductions": fork.patho.total_transductions,
                            "total_clearances": fork.patho.total_clearances,
                            "total_bursts": fork.patho.total_bursts,
                            "total_deaths_lysis": fork.patho.total_deaths_lysis,
                            "total_deaths_autoimmune": fork.patho.total_deaths_autoimmune,
                            "omega_summary": omega,
                            "lineage_substitutions": lineage_subs,
                            "zero_denom_tip_count": zero_denom_tip_count,
                            "unweighted_mean_omega_smoothed": unweighted_mean_omega_smoothed,
                            "post_fork_founder_summary": post_fork_founder_summary,
                            "arena_capacity_audit": arena_capacity_audit(&fork),
                            "atomic_drift": drift(&fork),
                            "hash": sim(fork.hash())?,
                            "series": series,
                        });
                        Ok((
                            label,
                            val,
                            fork.patho_host_updates_run.saturating_sub(base_host_updates),
                            fork.patho_field_updates_run.saturating_sub(base_field_updates),
                        ))
                    })
                })
            })
            .collect();
        let mut out_v = Vec::with_capacity(handles.len());
        for h in handles {
            out_v.push(h.join().map_err(|_| anyhow::anyhow!("viral fork thread panicked"))??);
        }
        Ok(out_v)
    });
    for (label, val, h_upd, f_upd) in fork_runs? {
        if label == "immune_on" {
            on_host_updates = h_upd;
            on_field_updates = f_upd;
        } else {
            off_host_updates = h_upd;
            off_field_updates = f_upd;
        }
        results.insert(label, val);
    }

    let viral_report = json!({
        "seed": rehearsal_seed,
        "ticks": viral_ticks,
        "host_cadence_ticks": sim_world::PATHO_HOST_CADENCE_TICKS,
        "hijack_floor_mode": sim_world::PATHO_HIJACK_FLOOR_MODE,
        "decay_rate_scale_milli": 1000u32,
        "natural_prevalence_at_200k": nat_prev,
        "natural_prevalence_at_40k": nat_prev,
        "initial_live_population": init_prev.live_population,
        "initial_live_infected_hosts": init_prev.live_infected,
        "initial_dormant_infected_spores": init_prev.dormant_infected,
        "seeded_by_de_novo_excision": seeded_by_excision,
        "seeded_strain_ids": seeded_strains,
        "on_host_updates": on_host_updates,
        "on_field_updates": on_field_updates,
        "off_host_updates": off_host_updates,
        "off_field_updates": off_field_updates,
        "base_arena_capacity_audit": arena_capacity_audit(&seed_template),
        "immune_on": results["immune_on"],
        "immune_off": results["immune_off"],
    });
    save(out, &format!("viral_2c_fresh_{rehearsal_seed}.json"), &viral_report)?;
    println!("step1-prepilot saved to {}", out.display());
    Ok(())
}

fn run_step0_check(ckpt: &Path, out: &Path) -> Result<()> {
    use std::collections::BTreeSet;

    let mut w_sat = sim(World::new_saturated_benchmark_legacy(CANONICAL_SEED, 4096, 16384))?;
    let _ = sim(w_sat.seed_viral_strains(2))?;
    sim(w_sat.advance(8))?;
    let mut w_sat1 = w_sat.clone();
    let mut w_sat8 = w_sat;
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let sat_1t_ms = pool1.install(|| -> Result<f64> {
        let t0 = Instant::now();
        sim(w_sat1.advance(8 + 64))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    })?;
    let pool8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let sat_8t_ms = pool8.install(|| -> Result<f64> {
        let t0 = Instant::now();
        sim(w_sat8.advance(8 + 64))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    })?;
    sim(w_sat1.audit())?;
    let h_sat1 = sim(w_sat1.hash())?;
    let h_sat8 = sim(w_sat8.hash())?;
    ensure!(h_sat1 == h_sat8, "sat 1t vs 8t hash mismatch: {h_sat1} != {h_sat8}");
    let v9_sat_bytes = bincode::serialize(&sim_world::legacy_v9::WorldV9::from_world(&w_sat1))
        .map_err(anyhow::Error::msg)?;
    let h_sat_v9 = blake3::hash(&v9_sat_bytes).to_hex().to_string();
    ensure!(
        h_sat_v9 == "1e055b69f909daaa1cbd6afcf8f32ef9c1e233eb79ba30dc110e1c9b0c71275b",
        "sat 64t legacy v9 hash mismatch: {h_sat_v9}"
    );

    let raw = fs::read(ckpt).with_context(|| format!("read {}", ckpt.display()))?;
    let u = unpack_with_provenance(&raw)?;
    let mut w_ck = u.world;
    let resolve_founder = |arena: &sim_patho::strain::StrainArena, sid: u32| -> u32 {
        let mut cur = sid;
        let mut vis = BTreeSet::new();
        while let Some(st) = arena.get(cur) {
            if st.parent_id == 0 || !vis.insert(cur) || arena.get(st.parent_id).is_none() {
                break;
            }
            cur = st.parent_id;
        }
        cur
    };
    let mut s2f = BTreeMap::<u32, u32>::new();
    for (&sid, _) in w_ck.patho.arena.strains() {
        s2f.insert(sid, resolve_founder(&w_ck.patho.arena, sid));
    }
    let mut ever_sexual_spores = BTreeMap::<u64, u64>::new();
    for sp in &w_ck.life.spores {
        if sp.second_parent != 0 {
            ever_sexual_spores.insert(sp.id, sp.second_parent);
        }
    }
    let mut step_ns = 0u128;
    let mut founder_ns = 0u128;
    pool8.install(|| -> Result<()> {
        for _ in 0..512u64 {
            let t0 = Instant::now();
            sim(w_ck.step())?;
            step_ns += t0.elapsed().as_nanos();
            let t1 = Instant::now();
            for (&sid, s) in w_ck.patho.arena.strains() {
                if !s2f.contains_key(&sid) {
                    let f = if s.parent_id == 0 {
                        sid
                    } else {
                        s2f.get(&s.parent_id)
                            .copied()
                            .unwrap_or_else(|| resolve_founder(&w_ck.patho.arena, s.parent_id))
                    };
                    s2f.insert(sid, f);
                }
            }
            founder_ns += t1.elapsed().as_nanos();
            for sp in &w_ck.life.spores {
                if sp.second_parent != 0 {
                    ever_sexual_spores.insert(sp.id, sp.second_parent);
                }
            }
        }
        Ok(())
    })?;
    sim(w_ck.audit())?;
    let h_ck = sim(w_ck.hash())?;
    let v9_ck_bytes = bincode::serialize(&sim_world::legacy_v9::WorldV9::from_world(&w_ck))
        .map_err(anyhow::Error::msg)?;
    let h_ck_v9 = blake3::hash(&v9_ck_bytes).to_hex().to_string();
    ensure!(
        h_ck_v9 == "26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4",
        "ckpt 512t legacy v9 hash mismatch: {h_ck_v9}"
    );
    let mut w_ck_pre_p0_4 = w_ck.clone();
    let mut woken_sexual_spores_preserved = 0usize;
    for o in &mut w_ck_pre_p0_4.life.organisms {
        if o.second_parent != 0 {
            if let Some(&exp_second_parent) = ever_sexual_spores.get(&o.id) {
                ensure!(
                    o.second_parent == exp_second_parent,
                    "woken sexual spore {} second_parent mismatch: {} != {}",
                    o.id,
                    o.second_parent,
                    exp_second_parent
                );
                o.second_parent = 0;
                woken_sexual_spores_preserved += 1;
            }
        }
    }
    ensure!(
        woken_sexual_spores_preserved > 0,
        "expected >= 1 woken sexual spore preserving second_parent in 512t step0-check"
    );
    let v9_ck_pre_p0_4_bytes =
        bincode::serialize(&sim_world::legacy_v9::WorldV9::from_world(&w_ck_pre_p0_4))
            .map_err(anyhow::Error::msg)?;
    let h_ck_pre_p0_4 = blake3::hash(&v9_ck_pre_p0_4_bytes).to_hex().to_string();
    ensure!(
        h_ck_pre_p0_4 == "97ee83f405c1e192917fd4d35f17f6139c215027199a5c0f06d5e2376005c272",
        "ckpt 512t pre-P0-4 equivalence hash mismatch: {h_ck_pre_p0_4}"
    );
    let mut w_cand = sim(World::new_saturated_benchmark(CANONICAL_SEED, 4096, 16384))?;
    let _ = sim(w_cand.seed_viral_strains(2))?;
    sim(w_cand.advance(8))?;
    let mut w_cand1 = w_cand.clone();
    let mut w_cand8 = w_cand;
    let sat_cand_1t_ms = pool1.install(|| -> Result<f64> {
        let t0 = Instant::now();
        sim(w_cand1.advance(8 + 64))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    })?;
    let sat_cand_8t_ms = pool8.install(|| -> Result<f64> {
        let t0 = Instant::now();
        sim(w_cand8.advance(8 + 64))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    })?;
    sim(w_cand1.audit())?;
    let h_cand1 = sim(w_cand1.hash())?;
    let h_cand8 = sim(w_cand8.hash())?;
    ensure!(h_cand1 == h_cand8, "candidate sat 1t vs 8t hash mismatch: {h_cand1} != {h_cand8}");

    let doc = json!({
        "sat_64t_hash_1t": h_sat1,
        "sat_64t_hash_8t": h_sat8,
        "sat_64t_legacy_v9_hash": h_sat_v9,
        "sat_64t_1t_ms": sat_1t_ms,
        "sat_64t_8t_ms": sat_8t_ms,
        "sat_zero_drift": w_sat1.ledger.totals() == w_sat1.initial,
        "sat_cand_64t_hash_1t": h_cand1,
        "sat_cand_64t_hash_8t": h_cand8,
        "sat_cand_64t_1t_ms": sat_cand_1t_ms,
        "sat_cand_64t_8t_ms": sat_cand_8t_ms,
        "sat_cand_zero_drift": w_cand1.ledger.totals() == w_cand1.initial,
        "ckpt_end_tick": w_ck.tick,
        "ckpt_512t_hash": h_ck,
        "ckpt_512t_legacy_v9_hash": h_ck_v9,
        "ckpt_512t_pre_p0_4_v9_hash": h_ck_pre_p0_4,
        "ckpt_woken_sexual_spores_preserved": woken_sexual_spores_preserved,
        "ckpt_512t_step_ms": step_ns as f64 / 1.0e6,
        "ckpt_512t_founder_loop_ms": founder_ns as f64 / 1.0e6,
        "ckpt_zero_drift": w_ck.ledger.totals() == w_ck.initial,
        "ckpt_active_strains_end": w_ck.patho.arena.active_count(),
        "ckpt_extant_strains_end": w_ck.patho.extant_viral_strain_count(),
    });
    save(out, "step0_check.json", &doc)?;
    println!("{}", serde_json::to_string_pretty(&doc)?);
    Ok(())
}

#[inline]
fn hazard_node_bucket_idx(nodes: usize) -> usize {
    match nodes {
        0 | 1 => 0,
        2 => 1,
        3..=5 => 2,
        _ => 3,
    }
}

/// Read-only four-bin (`1`, `2`, `3..5`, `6+`) active-organism vs dormant-spore exposure & death observer.
const NODE_HAZARD_DENSE_LIMIT: u64 = 4_000_000;

struct NodeBucketHazardObserver {
    org_ticks: [u64; 4],
    total_deaths: [u64; 4],
    senescence_deaths: [u64; 4],
    senescence_age_sum: [u64; 4],
    post_t0_active_sum: [u64; 4],
    post_t0_dormant_sum: [u64; 4],
    post_t0_born_senescence_count: [u64; 4],
    post_t0_born_active_sum: [u64; 4],
    post_t0_born_dormant_sum: [u64; 4],
    deaths_by_cause: [BTreeMap<String, u64>; 4],
    dormant_spore_ticks: u64,
    dormant_deaths_total: u64,
    dormant_senescence_deaths: u64,
    dormant_deaths_by_cause: BTreeMap<String, u64>,
    unattributed_deaths: u64,
    unattributed_deaths_by_cause: BTreeMap<String, u64>,
    pre_org_meta: Vec<(u64, u8, u64)>,
    pre_spore_ids: Vec<u64>,
    born_this_step: Vec<u64>,
    exp_inited: bool,
    exp_base_id: u64,
    dense_exp: Vec<(u32, u32, u8)>,
    fallback_exp: BTreeMap<u64, (u32, u32, u8)>,
}

impl Default for NodeBucketHazardObserver {
    fn default() -> Self {
        Self {
            org_ticks: [0; 4],
            total_deaths: [0; 4],
            senescence_deaths: [0; 4],
            senescence_age_sum: [0; 4],
            post_t0_active_sum: [0; 4],
            post_t0_dormant_sum: [0; 4],
            post_t0_born_senescence_count: [0; 4],
            post_t0_born_active_sum: [0; 4],
            post_t0_born_dormant_sum: [0; 4],
            deaths_by_cause: Default::default(),
            dormant_spore_ticks: 0,
            dormant_deaths_total: 0,
            dormant_senescence_deaths: 0,
            dormant_deaths_by_cause: BTreeMap::new(),
            unattributed_deaths: 0,
            unattributed_deaths_by_cause: BTreeMap::new(),
            pre_org_meta: Vec::new(),
            pre_spore_ids: Vec::new(),
            born_this_step: Vec::new(),
            exp_inited: false,
            exp_base_id: 0,
            dense_exp: Vec::new(),
            fallback_exp: BTreeMap::new(),
        }
    }
}

impl NodeBucketHazardObserver {
    #[inline]
    fn ensure_exp_slot(&mut self, id: u64, init_flags: u8) -> &mut (u32, u32, u8) {
        if id >= self.exp_base_id && (id - self.exp_base_id) < NODE_HAZARD_DENSE_LIMIT {
            let idx = (id - self.exp_base_id) as usize;
            if idx >= self.dense_exp.len() {
                let target = ((idx + 8192) as u64).min(NODE_HAZARD_DENSE_LIMIT) as usize;
                self.dense_exp.resize(target, (0, 0, 0));
            }
            let slot = &mut self.dense_exp[idx];
            if (slot.2 & 2) == 0 {
                slot.2 = init_flags | 2;
            }
            slot
        } else {
            self.fallback_exp.entry(id).or_insert((0, 0, init_flags | 2))
        }
    }

    #[inline]
    fn get_exp(&self, id: u64) -> Option<(u32, u32, u8)> {
        if id >= self.exp_base_id && (id - self.exp_base_id) < NODE_HAZARD_DENSE_LIMIT {
            let idx = (id - self.exp_base_id) as usize;
            self.dense_exp.get(idx).copied().filter(|e| (e.2 & 2) != 0)
        } else {
            self.fallback_exp.get(&id).copied()
        }
    }

    fn observe_pre_step(&mut self, w: &World) {
        if !self.exp_inited {
            let mut min_id = u64::MAX;
            for o in &w.life.organisms {
                if o.biomass > 0 && o.id < min_id {
                    min_id = o.id;
                }
            }
            for sp in &w.life.spores {
                if sp.id < min_id {
                    min_id = sp.id;
                }
            }
            self.exp_base_id = if min_id == u64::MAX { 0 } else { min_id };
            self.exp_inited = true;
        }
        self.pre_org_meta.clear();
        for o in &w.life.organisms {
            if o.biomass > 0 {
                let b = hazard_node_bucket_idx(o.nodes);
                self.org_ticks[b] += 1;
                self.pre_org_meta.push((o.id, b as u8, o.birth_tick));
                let slot = self.ensure_exp_slot(o.id, 0);
                slot.0 = slot.0.saturating_add(1);
            }
        }
        self.pre_spore_ids.clear();
        for sp in &w.life.spores {
            self.dormant_spore_ticks += 1;
            self.pre_spore_ids.push(sp.id);
            let slot = self.ensure_exp_slot(sp.id, 0);
            slot.1 = slot.1.saturating_add(1);
        }
    }

    fn observe_post_step(&mut self, w: &World) {
        for ev in &w.life.last_step_births {
            let slot = self.ensure_exp_slot(ev.child_id, 1);
            slot.2 |= 1;
        }
        if w.last_step_deaths.is_empty() {
            return;
        }
        self.pre_org_meta.sort_unstable_by_key(|x| x.0);
        self.pre_spore_ids.sort_unstable();
        self.born_this_step.clear();
        for ev in &w.life.last_step_births {
            self.born_this_step.push(ev.child_id);
        }
        self.born_this_step.sort_unstable();
        for d in &w.last_step_deaths {
            let cause_s = format!("{:?}", d.cause);
            if let Ok(pos) = self.pre_org_meta.binary_search_by_key(&d.id, |x| x.0) {
                let (_id, b_u8, bt) = self.pre_org_meta[pos];
                let b = usize::from(b_u8);
                self.total_deaths[b] += 1;
                *self.deaths_by_cause[b].entry(cause_s).or_insert(0) += 1;
                if matches!(d.cause, protocol::DeathCause::Senescence) {
                    self.senescence_deaths[b] += 1;
                    self.senescence_age_sum[b] += d.tick.saturating_sub(bt);
                    let (act_t, dorm_t, flags) = self.get_exp(d.id).unwrap_or((1, 0, 2));
                    self.post_t0_active_sum[b] += u64::from(act_t);
                    self.post_t0_dormant_sum[b] += u64::from(dorm_t);
                    if (flags & 1) != 0 {
                        self.post_t0_born_senescence_count[b] += 1;
                        self.post_t0_born_active_sum[b] += u64::from(act_t);
                        self.post_t0_born_dormant_sum[b] += u64::from(dorm_t);
                    }
                }
            } else if self.born_this_step.binary_search(&d.id).is_ok() {
                self.total_deaths[0] += 1;
                *self.deaths_by_cause[0].entry(cause_s).or_insert(0) += 1;
                if matches!(d.cause, protocol::DeathCause::Senescence) {
                    self.senescence_deaths[0] += 1;
                    self.post_t0_born_senescence_count[0] += 1;
                }
            } else if self.pre_spore_ids.binary_search(&d.id).is_ok() {
                self.dormant_deaths_total += 1;
                *self.dormant_deaths_by_cause.entry(cause_s).or_insert(0) += 1;
                if matches!(d.cause, protocol::DeathCause::Senescence) {
                    self.dormant_senescence_deaths += 1;
                }
            } else {
                self.unattributed_deaths += 1;
                *self.unattributed_deaths_by_cause.entry(cause_s).or_insert(0) += 1;
            }
        }
    }

    fn to_json(&self) -> Value {
        const BUCKET_NAMES: [&str; 4] = ["1", "2", "3..5", "6+"];
        let mut buckets = serde_json::Map::new();
        for b in 0..4 {
            let ot = self.org_ticks[b];
            let td = self.total_deaths[b];
            let sc = self.senescence_deaths[b];
            let p0_sc = self.post_t0_born_senescence_count[b];
            let haz_all = if ot > 0 {
                json!(td as f64 * 10_000.0 / ot as f64)
            } else {
                Value::Null
            };
            let haz_sen = if ot > 0 {
                json!(sc as f64 * 10_000.0 / ot as f64)
            } else {
                Value::Null
            };
            let mean_age = if sc > 0 {
                json!(self.senescence_age_sum[b] as f64 / sc as f64)
            } else {
                Value::Null
            };
            let mean_p0_act = if sc > 0 {
                json!(self.post_t0_active_sum[b] as f64 / sc as f64)
            } else {
                Value::Null
            };
            let mean_p0_dorm = if sc > 0 {
                json!(self.post_t0_dormant_sum[b] as f64 / sc as f64)
            } else {
                Value::Null
            };
            let mean_life_act = if p0_sc > 0 {
                json!(self.post_t0_born_active_sum[b] as f64 / p0_sc as f64)
            } else {
                Value::Null
            };
            let mean_life_dorm = if p0_sc > 0 {
                json!(self.post_t0_born_dormant_sum[b] as f64 / p0_sc as f64)
            } else {
                Value::Null
            };
            buckets.insert(
                BUCKET_NAMES[b].to_string(),
                json!({
                    "org_ticks": ot,
                    "total_deaths": td,
                    "hazard_per_10k_org_ticks": haz_all,
                    "senescence_deaths": sc,
                    "senescence_hazard_per_10k_org_ticks": haz_sen,
                    "mean_age_at_senescence_ticks": mean_age,
                    "mean_post_t0_active_ticks_at_senescence": mean_p0_act,
                    "mean_post_t0_dormant_ticks_at_senescence": mean_p0_dorm,
                    "post_t0_born_senescence_count": p0_sc,
                    "mean_lifetime_active_ticks_post_t0_born": mean_life_act,
                    "mean_lifetime_dormant_ticks_post_t0_born": mean_life_dorm,
                    "deaths_by_cause": self.deaths_by_cause[b],
                }),
            );
        }
        let spore_haz = if self.dormant_spore_ticks > 0 {
            json!(self.dormant_deaths_total as f64 * 10_000.0 / self.dormant_spore_ticks as f64)
        } else {
            Value::Null
        };
        json!({
            "buckets": Value::Object(buckets),
            "dormant_spores": {
                "spore_ticks": self.dormant_spore_ticks,
                "total_deaths": self.dormant_deaths_total,
                "hazard_per_10k_spore_ticks": spore_haz,
                "senescence_deaths": self.dormant_senescence_deaths,
                "deaths_by_cause": self.dormant_deaths_by_cause,
            },
            "unattributed_deaths": self.unattributed_deaths,
            "unattributed_deaths_by_cause": self.unattributed_deaths_by_cause,
        })
    }
}

#[inline]
fn signed_unit_grad_dot(dx: f64, dy: f64, grads: &[[f64; 2]], cell: usize) -> f64 {
    if let Some(&[gx, gy]) = grads.get(cell) {
        let norm = (gx * gx + gy * gy).sqrt();
        if norm > 1.0e-12 && norm.is_finite() {
            return (dx * gx + dy * gy) / norm;
        }
    }
    0.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FocalActuatorMode {
    AllOn,
    AllOff,
    FocalOff,
    BackgroundOff,
}

impl FocalActuatorMode {
    fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all-on" => Ok(Self::AllOn),
            "all-off" => Ok(Self::AllOff),
            "focal-off" => Ok(Self::FocalOff),
            "background-off" => Ok(Self::BackgroundOff),
            other => anyhow::bail!(
                "invalid --actuator-mode `{other}` (expected all-on|all-off|focal-off|background-off)"
            ),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::AllOn => "all-on",
            Self::AllOff => "all-off",
            Self::FocalOff => "focal-off",
            Self::BackgroundOff => "background-off",
        }
    }
}

struct WorldDiagObserver {
    pre_anchored: Vec<(u64, bool)>,
    pre_spore_ids: Vec<u64>,
    anchors_formed: u64,
    anchors_released: u64,
    unique_reproductive_parents: BTreeSet<u64>,
    unique_cap_denied_candidates: BTreeSet<u64>,
    total_cap_denied_events: u64,
    successful_wakes: u64,
    woken_ids: BTreeSet<u64>,
    woken_subsequent_parents: BTreeSet<u64>,
    woken_subsequent_births: u64,
    suppressed_id_paid_strokes: u64,
    focal_paid_strokes_total: u64,
    background_paid_strokes_total: u64,
}

impl Default for WorldDiagObserver {
    fn default() -> Self {
        Self {
            pre_anchored: Vec::new(),
            pre_spore_ids: Vec::new(),
            anchors_formed: 0,
            anchors_released: 0,
            unique_reproductive_parents: BTreeSet::new(),
            unique_cap_denied_candidates: BTreeSet::new(),
            total_cap_denied_events: 0,
            successful_wakes: 0,
            woken_ids: BTreeSet::new(),
            woken_subsequent_parents: BTreeSet::new(),
            woken_subsequent_births: 0,
            suppressed_id_paid_strokes: 0,
            focal_paid_strokes_total: 0,
            background_paid_strokes_total: 0,
        }
    }
}

impl WorldDiagObserver {
    fn observe_pre_step(&mut self, w: &World) {
        self.pre_anchored.clear();
        for o in &w.life.organisms {
            if o.biomass > 0 {
                self.pre_anchored.push((o.id, o.sessile_anchored));
            }
        }
        self.pre_anchored.sort_unstable_by_key(|x| x.0);
        self.pre_spore_ids.clear();
        for sp in &w.life.spores {
            self.pre_spore_ids.push(sp.id);
        }
        self.pre_spore_ids.sort_unstable();
    }

    fn observe_post_step(&mut self, w: &World, active_focal: Option<&CausalCohortAccum>) {
        let woke_any_tracked = !self.pre_spore_ids.is_empty();
        for o in &w.life.organisms {
            if o.biomass <= 0 {
                continue;
            }
            if let Ok(pos) = self.pre_anchored.binary_search_by_key(&o.id, |x| x.0) {
                let was_anchored = self.pre_anchored[pos].1;
                if !was_anchored && o.sessile_anchored {
                    self.anchors_formed += 1;
                } else if was_anchored && !o.sessile_anchored {
                    self.anchors_released += 1;
                }
            } else if o.sessile_anchored {
                self.anchors_formed += 1;
            }
            if woke_any_tracked && self.pre_spore_ids.binary_search(&o.id).is_ok() {
                self.successful_wakes += 1;
                self.woken_ids.insert(o.id);
            }
        }
        for ev in &w.life.last_step_births {
            let mut has_woken_parent = false;
            for p in [ev.parent_a, ev.parent_b] {
                if p != 0 {
                    self.unique_reproductive_parents.insert(p);
                    if self.woken_ids.contains(&p) {
                        self.woken_subsequent_parents.insert(p);
                        has_woken_parent = true;
                    }
                }
            }
            if has_woken_parent {
                self.woken_subsequent_births += 1;
            }
        }
        for &cid in &w.life.last_step_cap_denied {
            self.unique_cap_denied_candidates.insert(cid);
            self.total_cap_denied_events += 1;
        }
        for ev in &w.life.last_step_paid_strokes {
            if ev.paid_uj <= 0 {
                continue;
            }
            if w.life.disable_actuator_strokes_diag
                || w.life.actuator_mask_diag.is_suppressed(ev.org_id)
            {
                self.suppressed_id_paid_strokes += 1;
            }
            if let Some(fc) = active_focal {
                if fc.lineage_ids.contains(&ev.org_id) {
                    self.focal_paid_strokes_total += 1;
                } else {
                    self.background_paid_strokes_total += 1;
                }
            }
        }
    }

    fn to_json(&self, w: &World) -> Value {
        json!({
            "death_overlap_diag": w.life.death_overlap_diag,
            "modal_conv_diag": w.life.modal_conv_diag,
            "pred_sweep_diag": w.life.pred_sweep_diag,
            "holdfast_diag": w.life.holdfast_diag,
            "anchors_formed": self.anchors_formed,
            "anchors_released": self.anchors_released,
            "world_unique_reproductive_parents": self.unique_reproductive_parents.len(),
            "world_unique_cap_denied_candidates": self.unique_cap_denied_candidates.len(),
            "world_total_cap_denied_events": self.total_cap_denied_events,
            "world_successful_wakes": self.successful_wakes,
            "world_unique_woken_ids": self.woken_ids.len(),
            "world_woken_subsequent_parents": self.woken_subsequent_parents.len(),
            "world_woken_subsequent_births": self.woken_subsequent_births,
            "suppressed_id_paid_strokes": self.suppressed_id_paid_strokes,
            "focal_paid_strokes_total": self.focal_paid_strokes_total,
            "background_paid_strokes_total": self.background_paid_strokes_total,
        })
    }
}

fn run_1step_matched_probe(w_cur: &World, offset: u64, active_focal: &CausalCohortAccum) -> Result<Value> {
    let focal_ids = &active_focal.lineage_ids;
    let mut pre_focal: Vec<(u64, usize, [f64; 3])> = Vec::new();
    let mut sorted_focal = Vec::with_capacity(focal_ids.len());
    for o in &w_cur.life.organisms {
        if o.biomass > 0 && focal_ids.contains(&o.id) {
            pre_focal.push((o.id, o.cell % CELLS, o.position));
            sorted_focal.push(o.id);
        }
    }
    pre_focal.sort_unstable_by_key(|x| x.0);
    sorted_focal.sort_unstable();
    sorted_focal.dedup();

    let mut w_on = w_cur.clone();
    let mut w_off = w_cur.clone();
    w_on.life.disable_actuator_strokes_diag = false;
    w_on.life.actuator_mask_diag = sim_life::ActuatorMaskDiag::AllOn;
    w_on.life.track_stroke_telemetry = true;
    w_off.life.disable_actuator_strokes_diag = false;
    w_off.life.actuator_mask_diag = sim_life::ActuatorMaskDiag::new_suppress_listed(sorted_focal);
    w_off.life.track_stroke_telemetry = true;

    sim(w_on.step())?;
    sim(w_off.step())?;

    let mut stroke_ids: Vec<u64> = w_on
        .life
        .last_step_paid_strokes
        .iter()
        .filter(|e| e.paid_uj > 0 && focal_ids.contains(&e.org_id))
        .map(|e| e.org_id)
        .collect();
    stroke_ids.sort_unstable();
    stroke_ids.dedup();

    let mut off_pos: Vec<(u64, usize, [f64; 3])> = Vec::new();
    for o in &w_off.life.organisms {
        if o.biomass > 0 && focal_ids.contains(&o.id) {
            off_pos.push((o.id, o.cell % CELLS, o.position));
        }
    }
    off_pos.sort_unstable_by_key(|x| x.0);

    let par_grad = w_on.life.last_par_grad();
    let det_grad = w_on.life.last_det_grad();

    let mut focal_n_same_cell = 0u64;
    let mut focal_stroking_n = 0u64;
    let mut sum_horiz = 0.0f64;
    let mut sum_horiz_stroking = 0.0f64;
    let mut max_horiz = 0.0f64;
    let mut sum_3d = 0.0f64;
    let mut sum_signed_par = 0.0f64;
    let mut sum_signed_det = 0.0f64;
    let mut sum_dz = 0.0f64;

    for o in &w_on.life.organisms {
        if o.biomass <= 0 || !focal_ids.contains(&o.id) {
            continue;
        }
        let Ok(p_idx) = pre_focal.binary_search_by_key(&o.id, |x| x.0) else {
            continue;
        };
        let Ok(o_idx) = off_pos.binary_search_by_key(&o.id, |x| x.0) else {
            continue;
        };
        let (_id, c0, _p0) = pre_focal[p_idx];
        let c_on = o.cell % CELLS;
        let (_oid, c_off, p_off) = off_pos[o_idx];
        if c_on != c0 || c_off != c0 {
            continue;
        }
        let ddx = o.position[0] - p_off[0];
        let ddy = o.position[1] - p_off[1];
        let ddz = o.position[2] - p_off[2];
        let horiz = (ddx * ddx + ddy * ddy).sqrt();
        let d3 = (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
        focal_n_same_cell += 1;
        sum_horiz += horiz;
        if horiz > max_horiz {
            max_horiz = horiz;
        }
        sum_3d += d3;
        sum_signed_par += signed_unit_grad_dot(ddx, ddy, par_grad, c0);
        sum_signed_det += signed_unit_grad_dot(ddx, ddy, det_grad, c0);
        sum_dz += ddz;
        if stroke_ids.binary_search(&o.id).is_ok() {
            focal_stroking_n += 1;
            sum_horiz_stroking += horiz;
        }
    }

    let nf = focal_n_same_cell as f64;
    Ok(json!({
        "offset": offset,
        "tick": w_cur.tick,
        "focal_n_same_cell": focal_n_same_cell,
        "focal_stroking_n": focal_stroking_n,
        "mean_horiz_mech_disp_m": if focal_n_same_cell > 0 { json!(sum_horiz / nf) } else { Value::Null },
        "mean_horiz_mech_disp_stroking_m": if focal_stroking_n > 0 { json!(sum_horiz_stroking / focal_stroking_n as f64) } else { Value::Null },
        "max_horiz_mech_disp_m": if focal_n_same_cell > 0 { json!(max_horiz) } else { Value::Null },
        "sum_horiz_mech_disp_m": sum_horiz,
        "mean_3d_mech_disp_m": if focal_n_same_cell > 0 { json!(sum_3d / nf) } else { Value::Null },
        "mean_signed_par_grad_mech_disp_m": if focal_n_same_cell > 0 { json!(sum_signed_par / nf) } else { Value::Null },
        "mean_signed_det_grad_mech_disp_m": if focal_n_same_cell > 0 { json!(sum_signed_det / nf) } else { Value::Null },
        "mean_dz_mech_m": if focal_n_same_cell > 0 { json!(sum_dz / nf) } else { Value::Null },
        "zero_drift_on": w_on.ledger.totals() == w_on.initial,
        "zero_drift_off": w_off.ledger.totals() == w_off.initial,
    }))
}

const REPRO_BASE_MASS: i64 = 48;

#[inline]
fn repro_mass_req(nodes: usize) -> i64 {
    REPRO_BASE_MASS + sim_life::NODE_MASS * (nodes as i64 - 1).max(0)
}

#[inline]
fn is_tier1_eligible(o: &sim_life::Organism) -> bool {
    o.biomass > 0
        && o.land.is_none()
        && !o.sessile_anchored
        && o.nodes >= 3
        && o.expr.muscle >= 0.08
        && o.expr.neural > 0.02
        && (o.action_vec[0].abs() > 1e-4
            || o.brain.w_reflex[0].iter().any(|w| w.abs() > 1e-4)
            || o.brain.w_act[0].iter().any(|w| w.abs() > 1e-4))
}

#[inline]
fn org_pending_c(o: &sim_life::Organism, unified: bool) -> f64 {
    o.pending_c_total(unified)
}

#[derive(Clone, Debug, Serialize)]
struct WakeEpisode {
    org_id: u64,
    is_founder: bool,
    episode_index: u32,
    wake_tick: u64,
    encyst_tick_before_wake: u64,
    cell_at_wake: usize,
    biomass_at_wake: i64,
    max_biomass_after_wake: i64,
    nodes_at_wake: usize,
    max_nodes_after_wake: usize,
    min_repro_mass_at_wake: i64,
    reached_repro_mass: bool,
    atp_at_wake: i64,
    oxidized_at_wake: u64,
    fermented_at_wake: u64,
    first_settle_tick: Option<u64>,
    first_settle_atp_before: Option<i64>,
    first_settle_biomass_before: Option<i64>,
    first_settle_maint_est_uj: Option<i64>,
    last_atp_before_end: i64,
    last_biomass_before_end: i64,
    last_pending_c_before_end: f64,
    last_nodes_before_end: usize,
    temp_k: f64,
    wake_par_3d: f64,
    cell_surface_par: f64,
    local_h2s_norm: f64,
    labile_c: i64,
    pom_c: i64,
    trigger_par_ready: bool,
    trigger_h2s_ready: bool,
    trigger_labile_ready: bool,
    trigger_pom_ready: bool,
    trophic_matched_at_wake: bool,
    expr_photo: f64,
    expr_chemo: f64,
    expr_gut: f64,
    expr_muscle: f64,
    expr_neural: f64,
    active_ticks: u64,
    fixed_at_wake: u64,
    ingested_at_wake: u64,
    post_wake_fixed_delta: u64,
    post_wake_ingested_delta: u64,
    post_wake_oxidized_delta: u64,
    post_wake_fermented_delta: u64,
    post_wake_paid_strokes: u64,
    post_wake_paid_uj: i64,
    post_wake_cap_denials: u64,
    post_wake_births: u64,
    end_tick: u64,
    end_fate: String,
}

#[derive(Default)]
struct WakeLedger {
    episodes: Vec<WakeEpisode>,
    open_episodes: BTreeMap<u64, usize>,
    episode_counts: BTreeMap<u64, u32>,
}

impl WakeLedger {
    fn to_json(&self) -> Value {
        let mut unique_ids = BTreeSet::new();
        let mut par_ready = 0u64;
        let mut h2s_ready = 0u64;
        let mut labile_ready = 0u64;
        let mut pom_ready = 0u64;
        let mut par_only = 0u64;
        let mut h2s_only = 0u64;
        let mut det_only = 0u64;
        let mut multi = 0u64;
        let mut none_matched_post_step = 0u64;
        let mut trophic_matched_n = 0u64;
        let mut trophic_mismatched_n = 0u64;
        let mut reached_repro_n = 0u64;
        let mut fixed_gain_n = 0u64;
        let mut ingested_gain_n = 0u64;
        let mut paid_strokes_ep_n = 0u64;
        let mut total_active_ticks = 0u64;
        let mut total_paid_strokes = 0u64;
        let mut total_paid_uj = 0i64;
        let mut total_cap_denials = 0u64;
        let mut total_births = 0u64;
        let mut wake_biomasses: Vec<i64> = Vec::with_capacity(self.episodes.len());
        let mut max_biomass_at_wake = 0i64;
        let mut max_biomass_after_wake = 0i64;
        let mut fate_counts: BTreeMap<String, u64> = BTreeMap::new();

        for ep in &self.episodes {
            unique_ids.insert(ep.org_id);
            if ep.trigger_par_ready {
                par_ready += 1;
            }
            if ep.trigger_h2s_ready {
                h2s_ready += 1;
            }
            if ep.trigger_labile_ready {
                labile_ready += 1;
            }
            if ep.trigger_pom_ready {
                pom_ready += 1;
            }
            let det_ready = ep.trigger_labile_ready || ep.trigger_pom_ready;
            let k_ready = usize::from(ep.trigger_par_ready)
                + usize::from(ep.trigger_h2s_ready)
                + usize::from(det_ready);
            match k_ready {
                0 => none_matched_post_step += 1,
                1 => {
                    if ep.trigger_par_ready {
                        par_only += 1;
                    } else if ep.trigger_h2s_ready {
                        h2s_only += 1;
                    } else {
                        det_only += 1;
                    }
                }
                _ => multi += 1,
            }
            if ep.trophic_matched_at_wake {
                trophic_matched_n += 1;
            } else {
                trophic_mismatched_n += 1;
            }
            if ep.reached_repro_mass {
                reached_repro_n += 1;
            }
            if ep.post_wake_fixed_delta > 0 {
                fixed_gain_n += 1;
            }
            if ep.post_wake_ingested_delta > 0 {
                ingested_gain_n += 1;
            }
            if ep.post_wake_paid_strokes > 0 {
                paid_strokes_ep_n += 1;
            }
            total_active_ticks += ep.active_ticks;
            total_paid_strokes += ep.post_wake_paid_strokes;
            total_paid_uj += ep.post_wake_paid_uj;
            total_cap_denials += ep.post_wake_cap_denials;
            total_births += ep.post_wake_births;
            wake_biomasses.push(ep.biomass_at_wake);
            max_biomass_at_wake = max_biomass_at_wake.max(ep.biomass_at_wake);
            max_biomass_after_wake = max_biomass_after_wake.max(ep.max_biomass_after_wake);
            *fate_counts.entry(ep.end_fate.clone()).or_insert(0) += 1;
        }
        wake_biomasses.sort_unstable();
        let median_biomass_at_wake = if wake_biomasses.is_empty() {
            None
        } else {
            let n = wake_biomasses.len();
            if n % 2 == 1 {
                Some(wake_biomasses[n / 2] as f64)
            } else {
                Some(0.5 * (wake_biomasses[n / 2 - 1] + wake_biomasses[n / 2]) as f64)
            }
        };
        const MAX_EP_OUT: usize = 2048;
        let truncated = self.episodes.len() > MAX_EP_OUT;
        let ep_slice = if truncated {
            &self.episodes[..MAX_EP_OUT]
        } else {
            &self.episodes[..]
        };
        json!({
            "summary": {
                "total_episodes": self.episodes.len(),
                "unique_woken_ids": unique_ids.len(),
                "trigger_counts": {
                    "par_ready": par_ready,
                    "h2s_ready": h2s_ready,
                    "labile_ready": labile_ready,
                    "pom_ready": pom_ready,
                    "par_only": par_only,
                    "h2s_only": h2s_only,
                    "det_only": det_only,
                    "multi": multi,
                    "none_matched_post_step": none_matched_post_step,
                    "trophic_matched_at_wake": trophic_matched_n,
                    "trophic_mismatched_at_wake": trophic_mismatched_n,
                },
                "median_biomass_at_wake": median_biomass_at_wake,
                "max_biomass_at_wake": if self.episodes.is_empty() { Value::Null } else { json!(max_biomass_at_wake) },
                "max_biomass_after_wake": if self.episodes.is_empty() { Value::Null } else { json!(max_biomass_after_wake) },
                "episodes_reaching_repro_mass": reached_repro_n,
                "episodes_with_fixed_gain": fixed_gain_n,
                "episodes_with_ingested_gain": ingested_gain_n,
                "episodes_with_paid_strokes": paid_strokes_ep_n,
                "total_post_wake_active_ticks": total_active_ticks,
                "total_post_wake_paid_strokes": total_paid_strokes,
                "total_post_wake_paid_uj": total_paid_uj,
                "total_post_wake_cap_denials": total_cap_denials,
                "total_post_wake_births": total_births,
                "fate_counts": fate_counts,
            },
            "episodes_truncated": truncated,
            "episodes": ep_slice,
        })
    }
}

struct CausalCohortAccum {
    founders: BTreeSet<u64>,
    lineage: LineageTracker,
    descendant_ids: BTreeSet<u64>,
    lineage_ids: BTreeSet<u64>,
    ancestry_frac: BTreeMap<u64, f64>,
    founder_contrib: BTreeMap<u64, BTreeMap<u64, f64>>,
    mixed_parent_descendants: BTreeSet<u64>,
    mixed_parent_descendants_born: u64,
    sorted_lineage_ids: Vec<u64>,
    lineage_dirty: bool,
    descendant_births: u64,
    founder_active_org_ticks: u64,
    desc_active_org_ticks: u64,
    founder_paid_strokes: u64,
    founder_paid_uj: i64,
    desc_paid_strokes: u64,
    desc_paid_uj: i64,
    ever_paid_stroke_ids: BTreeSet<u64>,
    post_wake_paid_stroke_ids: BTreeSet<u64>,
    founder_deaths_by_cause: BTreeMap<String, u64>,
    desc_deaths_by_cause: BTreeMap<String, u64>,
    founder_assim_delta: i64,
    desc_assim_delta: i64,
    last_assim: BTreeMap<u64, i64>,
    founder_horiz_flow_rel_disp_m: f64,
    founder_total_flow_rel_disp_m: f64,
    founder_signed_par_grad_disp_m: f64,
    founder_signed_det_grad_disp_m: f64,
    founder_signed_dz_m: f64,
    founder_same_cell_steps: u64,
    founder_cell_crossings: u64,
    desc_horiz_flow_rel_disp_m: f64,
    desc_total_flow_rel_disp_m: f64,
    desc_signed_par_grad_disp_m: f64,
    desc_signed_det_grad_disp_m: f64,
    desc_signed_dz_m: f64,
    desc_same_cell_steps: u64,
    desc_cell_crossings: u64,
    unique_reproductive_parents: BTreeSet<u64>,
    unique_founder_parents: BTreeSet<u64>,
    unique_desc_parents: BTreeSet<u64>,
    unique_cap_denied_candidates: BTreeSet<u64>,
    total_cap_denied_events: u64,
    successful_wakes: u64,
    woken_ids: BTreeSet<u64>,
    woken_subsequent_parents: BTreeSet<u64>,
    woken_subsequent_births: u64,
    wake_ledger: WakeLedger,
    pre_pos: Vec<(u64, usize, [f64; 3])>,
    pre_spore_focal: Vec<(u64, u64)>,
    pre_active_focal: BTreeSet<u64>,
    all_pre_atp: BTreeMap<u64, i64>,
    init_live_atp_uj: i64,
    init_live_biomass: i64,
    init_dormant_biomass: i64,
    init_pending_c: f64,
    init_res_ops: BTreeMap<u64, (u64, u64)>,
    dead_final_res_ops: BTreeMap<u64, (u64, u64)>,
    death_atp_forfeited_uj: i64,
    encyst_atp_forfeited_uj: i64,
    mixed_parent_atp_in_uj: i64,
    mixed_parent_child_total_atp_uj: i64,
    mixed_parent_biomass_in: i64,
    lineage_birth_synthesis_atp_uj: i64,
}

impl CausalCohortAccum {
    fn new(w0: &World, founders: BTreeSet<u64>) -> Self {
        let lineage = LineageTracker::new(w0, &founders);
        let mut last_assim = BTreeMap::new();
        let mut ancestry_frac = BTreeMap::new();
        let mut founder_contrib = BTreeMap::new();
        for &fid in &founders {
            ancestry_frac.insert(fid, 1.0);
            let mut m = BTreeMap::new();
            m.insert(fid, 1.0);
            founder_contrib.insert(fid, m);
        }
        let sorted_lineage_ids: Vec<u64> = founders.iter().copied().collect();
        let unified = w0.life.use_unified_feeding_kernel;
        let mut init_live_atp_uj = 0i64;
        let mut init_live_biomass = 0i64;
        let mut init_dormant_biomass = 0i64;
        let mut init_pending_c = 0.0f64;
        let mut init_res_ops: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut all_pre_atp: BTreeMap<u64, i64> = BTreeMap::new();
        for o in &w0.life.organisms {
            all_pre_atp.insert(o.id, o.atp_uj);
            if founders.contains(&o.id) {
                last_assim.insert(o.id, (o.fixed + o.ingested) as i64);
                init_live_atp_uj += o.atp_uj;
                init_live_biomass += o.biomass;
                init_pending_c += org_pending_c(o, unified);
                init_res_ops.insert(o.id, (o.oxidized, o.fermented));
            }
        }
        for sp in &w0.life.spores {
            if founders.contains(&sp.id) {
                last_assim
                    .entry(sp.id)
                    .or_insert((sp.fixed + sp.ingested) as i64);
                init_dormant_biomass += sp.biomass;
                init_res_ops.entry(sp.id).or_insert((sp.oxidized, sp.fermented));
            }
        }
        Self {
            lineage_ids: founders.clone(),
            founders,
            lineage,
            descendant_ids: BTreeSet::new(),
            ancestry_frac,
            founder_contrib,
            mixed_parent_descendants: BTreeSet::new(),
            mixed_parent_descendants_born: 0,
            sorted_lineage_ids,
            lineage_dirty: true,
            descendant_births: 0,
            founder_active_org_ticks: 0,
            desc_active_org_ticks: 0,
            founder_paid_strokes: 0,
            founder_paid_uj: 0,
            desc_paid_strokes: 0,
            desc_paid_uj: 0,
            ever_paid_stroke_ids: BTreeSet::new(),
            post_wake_paid_stroke_ids: BTreeSet::new(),
            founder_deaths_by_cause: BTreeMap::new(),
            desc_deaths_by_cause: BTreeMap::new(),
            founder_assim_delta: 0,
            desc_assim_delta: 0,
            last_assim,
            founder_horiz_flow_rel_disp_m: 0.0,
            founder_total_flow_rel_disp_m: 0.0,
            founder_signed_par_grad_disp_m: 0.0,
            founder_signed_det_grad_disp_m: 0.0,
            founder_signed_dz_m: 0.0,
            founder_same_cell_steps: 0,
            founder_cell_crossings: 0,
            desc_horiz_flow_rel_disp_m: 0.0,
            desc_total_flow_rel_disp_m: 0.0,
            desc_signed_par_grad_disp_m: 0.0,
            desc_signed_det_grad_disp_m: 0.0,
            desc_signed_dz_m: 0.0,
            desc_same_cell_steps: 0,
            desc_cell_crossings: 0,
            unique_reproductive_parents: BTreeSet::new(),
            unique_founder_parents: BTreeSet::new(),
            unique_desc_parents: BTreeSet::new(),
            unique_cap_denied_candidates: BTreeSet::new(),
            total_cap_denied_events: 0,
            successful_wakes: 0,
            woken_ids: BTreeSet::new(),
            woken_subsequent_parents: BTreeSet::new(),
            woken_subsequent_births: 0,
            wake_ledger: WakeLedger::default(),
            pre_pos: Vec::new(),
            pre_spore_focal: Vec::new(),
            pre_active_focal: BTreeSet::new(),
            all_pre_atp,
            init_live_atp_uj,
            init_live_biomass,
            init_dormant_biomass,
            init_pending_c,
            init_res_ops,
            dead_final_res_ops: BTreeMap::new(),
            death_atp_forfeited_uj: 0,
            encyst_atp_forfeited_uj: 0,
            mixed_parent_atp_in_uj: 0,
            mixed_parent_child_total_atp_uj: 0,
            mixed_parent_biomass_in: 0,
            lineage_birth_synthesis_atp_uj: 0,
        }
    }

    fn take_clean_sorted_ids_if_dirty(&mut self) -> Option<Vec<u64>> {
        if !self.lineage_dirty {
            return None;
        }
        self.sorted_lineage_ids.clear();
        self.sorted_lineage_ids.extend(self.lineage_ids.iter().copied());
        self.lineage_dirty = false;
        Some(self.sorted_lineage_ids.clone())
    }

    fn observe_pre_step(&mut self, w: &World) {
        self.pre_pos.clear();
        self.pre_active_focal.clear();
        self.all_pre_atp.clear();
        let unified = w.life.use_unified_feeding_kernel;
        let is_settle_tick = (w.tick + 1) % 8 == 0;
        let env_buf = w.env_buf();
        for (org_idx, o) in w.life.organisms.iter().enumerate() {
            self.all_pre_atp.insert(o.id, o.atp_uj);
            if o.biomass <= 0 {
                continue;
            }
            if self.founders.contains(&o.id) {
                self.founder_active_org_ticks += 1;
                self.pre_pos.push((o.id, o.cell % CELLS, o.position));
                self.pre_active_focal.insert(o.id);
            } else if self.descendant_ids.contains(&o.id) {
                self.desc_active_org_ticks += 1;
                self.pre_pos.push((o.id, o.cell % CELLS, o.position));
                self.pre_active_focal.insert(o.id);
            }
            if let Some(&ep_idx) = self.wake_ledger.open_episodes.get(&o.id) {
                let maint_est = if is_settle_tick
                    && self.wake_ledger.episodes[ep_idx].first_settle_tick.is_none()
                    && env_buf.len() == CELLS
                {
                    Some(w.life.estimate_org_non_quiescent_maint(org_idx, env_buf))
                } else {
                    None
                };
                let ep = &mut self.wake_ledger.episodes[ep_idx];
                ep.last_atp_before_end = o.atp_uj;
                ep.last_biomass_before_end = o.biomass;
                ep.last_pending_c_before_end = org_pending_c(o, unified);
                ep.last_nodes_before_end = o.nodes;
                if is_settle_tick && ep.first_settle_tick.is_none() {
                    ep.first_settle_tick = Some(w.tick + 1);
                    ep.first_settle_atp_before = Some(o.atp_uj);
                    ep.first_settle_biomass_before = Some(o.biomass);
                    ep.first_settle_maint_est_uj = maint_est;
                }
            }
        }
        self.pre_pos.sort_unstable_by_key(|x| x.0);
        self.pre_spore_focal.clear();
        for sp in &w.life.spores {
            if self.lineage_ids.contains(&sp.id) {
                self.pre_spore_focal.push((sp.id, sp.encyst_tick));
            }
        }
        self.pre_spore_focal.sort_unstable_by_key(|x| x.0);
    }

    fn observe_post_step(&mut self, w: &World) {
        let env_buf = w.env_buf();
        let mut newly_woken_this_tick: BTreeSet<u64> = BTreeSet::new();
        if !self.pre_spore_focal.is_empty() {
            for (org_idx, o) in w.life.organisms.iter().enumerate() {
                if o.biomass <= 0 {
                    continue;
                }
                if let Ok(sp_idx) = self.pre_spore_focal.binary_search_by_key(&o.id, |x| x.0) {
                    let encyst_tick_before_wake = self.pre_spore_focal[sp_idx].1;
                    self.successful_wakes += 1;
                    self.woken_ids.insert(o.id);
                    newly_woken_this_tick.insert(o.id);
                    let ep_num = {
                        let c = self.wake_ledger.episode_counts.entry(o.id).or_insert(0);
                        *c += 1;
                        *c
                    };
                    let c = o.cell % CELLS;
                    let env = env_buf.get(c).copied().unwrap_or_default();
                    let temp_k = if env.is_vent {
                        env.vent_temp_k
                    } else {
                        env.temperature_k
                    };
                    let wake_par_3d = if env_buf.len() == CELLS {
                        w.life.organism_local_par_3d(org_idx, env_buf)
                    } else {
                        0.0
                    };
                    let labile_c = w.life.labile_detritus(c);
                    let pom_c = w.life.cell_pom().get(c).copied().unwrap_or(0);
                    let trigger_par_ready = wake_par_3d >= 0.30;
                    let trigger_h2s_ready = env.local_h2s_norm >= 0.15;
                    let trigger_labile_ready = labile_c >= 20;
                    let trigger_pom_ready = pom_c >= 20;
                    let trophic_matched_at_wake = (trigger_par_ready && o.expr.photo > 0.05)
                        || (trigger_h2s_ready && o.expr.chemo > 0.05)
                        || ((trigger_labile_ready || trigger_pom_ready) && o.expr.gut > 0.05);
                    let min_req = repro_mass_req(o.nodes);
                    let ep = WakeEpisode {
                        org_id: o.id,
                        is_founder: self.founders.contains(&o.id),
                        episode_index: ep_num,
                        wake_tick: w.tick,
                        encyst_tick_before_wake,
                        cell_at_wake: c,
                        biomass_at_wake: o.biomass,
                        max_biomass_after_wake: o.biomass,
                        nodes_at_wake: o.nodes,
                        max_nodes_after_wake: o.nodes,
                        min_repro_mass_at_wake: min_req,
                        reached_repro_mass: o.biomass >= min_req,
                        atp_at_wake: o.atp_uj,
                        oxidized_at_wake: o.oxidized,
                        fermented_at_wake: o.fermented,
                        first_settle_tick: None,
                        first_settle_atp_before: None,
                        first_settle_biomass_before: None,
                        first_settle_maint_est_uj: None,
                        last_atp_before_end: o.atp_uj,
                        last_biomass_before_end: o.biomass,
                        last_pending_c_before_end: org_pending_c(o, w.life.use_unified_feeding_kernel),
                        last_nodes_before_end: o.nodes,
                        temp_k,
                        wake_par_3d,
                        cell_surface_par: env.par,
                        local_h2s_norm: env.local_h2s_norm,
                        labile_c,
                        pom_c,
                        trigger_par_ready,
                        trigger_h2s_ready,
                        trigger_labile_ready,
                        trigger_pom_ready,
                        trophic_matched_at_wake,
                        expr_photo: o.expr.photo,
                        expr_chemo: o.expr.chemo,
                        expr_gut: o.expr.gut,
                        expr_muscle: o.expr.muscle,
                        expr_neural: o.expr.neural,
                        active_ticks: 0,
                        fixed_at_wake: o.fixed,
                        ingested_at_wake: o.ingested,
                        post_wake_fixed_delta: 0,
                        post_wake_ingested_delta: 0,
                        post_wake_oxidized_delta: 0,
                        post_wake_fermented_delta: 0,
                        post_wake_paid_strokes: 0,
                        post_wake_paid_uj: 0,
                        post_wake_cap_denials: 0,
                        post_wake_births: 0,
                        end_tick: w.tick,
                        end_fate: "Active".to_string(),
                    };
                    let idx_ep = self.wake_ledger.episodes.len();
                    self.wake_ledger.episodes.push(ep);
                    self.wake_ledger.open_episodes.insert(o.id, idx_ep);
                }
            }
        }
        let child_atp_lookup: BTreeMap<u64, i64> = if w.life.last_step_births.is_empty() {
            BTreeMap::new()
        } else {
            w.life
                .organisms
                .iter()
                .filter(|o| o.birth_tick == w.tick)
                .map(|o| (o.id, o.atp_uj))
                .collect()
        };
        for ev in &w.life.last_step_births {
            const LINEAGE_SYNTHESIS_COST_UJ: i64 = 20_000;
            let a_in_before = self.lineage_ids.contains(&ev.parent_a);
            let b_in_before = ev.parent_b != 0 && self.lineage_ids.contains(&ev.parent_b);
            if a_in_before || b_in_before {
                if ev.parent_b == 0 || (a_in_before && b_in_before) {
                    self.lineage_birth_synthesis_atp_uj += LINEAGE_SYNTHESIS_COST_UJ;
                } else {
                    self.lineage_birth_synthesis_atp_uj += LINEAGE_SYNTHESIS_COST_UJ / 2;
                    let (in_p, ext_p, ext_mass) = if a_in_before {
                        (ev.parent_a, ev.parent_b, ev.mass_b)
                    } else {
                        (ev.parent_b, ev.parent_a, ev.mass_a)
                    };
                    self.mixed_parent_biomass_in += ext_mass;
                    if let Some(&child_atp) = child_atp_lookup.get(&ev.child_id) {
                        self.mixed_parent_child_total_atp_uj += child_atp;
                        let pre_in = self.all_pre_atp.get(&in_p).copied().unwrap_or(0).max(0);
                        let pre_ext = self.all_pre_atp.get(&ext_p).copied().unwrap_or(0).max(0);
                        let ext_atp_est = if pre_in + pre_ext > 0 {
                            ((i128::from(child_atp) * i128::from(pre_ext))
                                / i128::from(pre_in + pre_ext)) as i64
                        } else {
                            child_atp / 2
                        };
                        self.mixed_parent_atp_in_uj += ext_atp_est;
                    }
                }
            }
            let fa = self.ancestry_frac.get(&ev.parent_a).copied().unwrap_or(0.0);
            let fb = if ev.parent_b != 0 {
                self.ancestry_frac.get(&ev.parent_b).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let child_frac = if ev.parent_b != 0 { 0.5 * (fa + fb) } else { fa };
            let mut has_woken_parent = false;
            let mut seen_p = [0u64; 2];
            for (slot, &p) in [ev.parent_a, ev.parent_b].iter().enumerate() {
                if p != 0 && self.lineage_ids.contains(&p) {
                    self.unique_reproductive_parents.insert(p);
                    if self.founders.contains(&p) {
                        self.unique_founder_parents.insert(p);
                    } else {
                        self.unique_desc_parents.insert(p);
                    }
                    if self.woken_ids.contains(&p) {
                        self.woken_subsequent_parents.insert(p);
                        has_woken_parent = true;
                    }
                    if !newly_woken_this_tick.contains(&p)
                        && (slot == 0 || p != seen_p[0])
                    {
                        if let Some(&ep_idx) = self.wake_ledger.open_episodes.get(&p) {
                            self.wake_ledger.episodes[ep_idx].post_wake_births += 1;
                        }
                    }
                    seen_p[slot] = p;
                }
            }
            if has_woken_parent {
                self.woken_subsequent_births += 1;
            }
            let born_in = self.lineage.on_birth(ev.child_id, ev.parent_a, ev.parent_b);
            if born_in || child_frac > 0.0 {
                let stored_frac = if child_frac > 0.0 { child_frac } else { 1.0 };
                self.ancestry_frac.insert(ev.child_id, stored_frac);
                let mut child_map: BTreeMap<u64, f64> = BTreeMap::new();
                let w_parent = if ev.parent_b != 0 { 0.5 } else { 1.0 };
                for p in [ev.parent_a, ev.parent_b] {
                    if p != 0 {
                        if let Some(pm) = self.founder_contrib.get(&p) {
                            for (&fid, &fval) in pm {
                                *child_map.entry(fid).or_insert(0.0) += w_parent * fval;
                            }
                        }
                    }
                }
                child_map.retain(|_, v| *v > 1.0e-15);
                if !child_map.is_empty() {
                    self.founder_contrib.insert(ev.child_id, child_map);
                }
                let is_mixed = ev.parent_b != 0
                    && ((fa > 0.0) != (fb > 0.0) || (stored_frac > 0.0 && stored_frac < 1.0 - 1.0e-12));
                if self.descendant_ids.insert(ev.child_id) {
                    self.lineage_ids.insert(ev.child_id);
                    self.lineage_dirty = true;
                    self.last_assim.insert(ev.child_id, 0);
                    if is_mixed {
                        self.mixed_parent_descendants.insert(ev.child_id);
                        self.mixed_parent_descendants_born += 1;
                    }
                }
                self.descendant_births += 1;
            }
        }
        self.lineage.observe_post_step_abiogenesis(w);
        for &cid in &w.life.last_step_cap_denied {
            if self.lineage_ids.contains(&cid) {
                self.unique_cap_denied_candidates.insert(cid);
                self.total_cap_denied_events += 1;
                if !newly_woken_this_tick.contains(&cid) {
                    if let Some(&ep_idx) = self.wake_ledger.open_episodes.get(&cid) {
                        self.wake_ledger.episodes[ep_idx].post_wake_cap_denials += 1;
                    }
                }
            }
        }
        for ev in &w.life.last_step_paid_strokes {
            if ev.paid_uj <= 0 {
                continue;
            }
            let in_f = self.founders.contains(&ev.org_id);
            let in_d = !in_f && self.descendant_ids.contains(&ev.org_id);
            if in_f {
                self.founder_paid_strokes += 1;
                self.founder_paid_uj += ev.paid_uj;
            } else if in_d {
                self.desc_paid_strokes += 1;
                self.desc_paid_uj += ev.paid_uj;
            }
            if in_f || in_d {
                self.ever_paid_stroke_ids.insert(ev.org_id);
                if self.woken_ids.contains(&ev.org_id) && !newly_woken_this_tick.contains(&ev.org_id)
                {
                    self.post_wake_paid_stroke_ids.insert(ev.org_id);
                }
                if !newly_woken_this_tick.contains(&ev.org_id) {
                    if let Some(&ep_idx) = self.wake_ledger.open_episodes.get(&ev.org_id) {
                        let ep = &mut self.wake_ledger.episodes[ep_idx];
                        ep.post_wake_paid_strokes += 1;
                        ep.post_wake_paid_uj += ev.paid_uj;
                    }
                }
            }
        }
        for d in &w.last_step_deaths {
            let cause_s = format!("{:?}", d.cause);
            let mut in_lineage = false;
            if self.founders.contains(&d.id) {
                *self.founder_deaths_by_cause.entry(cause_s.clone()).or_insert(0) += 1;
                in_lineage = true;
            } else if self.descendant_ids.contains(&d.id) {
                *self.desc_deaths_by_cause.entry(cause_s.clone()).or_insert(0) += 1;
                in_lineage = true;
            }
            if in_lineage {
                self.dead_final_res_ops.insert(d.id, (d.oxidized, d.fermented));
                self.death_atp_forfeited_uj += self.all_pre_atp.get(&d.id).copied().unwrap_or(0);
            }
            if !newly_woken_this_tick.contains(&d.id) {
                if let Some(ep_idx) = self.wake_ledger.open_episodes.remove(&d.id) {
                    let ep = &mut self.wake_ledger.episodes[ep_idx];
                    ep.post_wake_oxidized_delta = d.oxidized.saturating_sub(ep.oxidized_at_wake);
                    ep.post_wake_fermented_delta = d.fermented.saturating_sub(ep.fermented_at_wake);
                    ep.end_tick = w.tick;
                    ep.end_fate = format!("Dead({cause_s})");
                }
            }
        }
        let par_grad = w.life.last_par_grad();
        let det_grad = w.life.last_det_grad();
        let dt = sim_life::mechanics::DT;
        for o in &w.life.organisms {
            if o.biomass <= 0 {
                continue;
            }
            let is_f = self.founders.contains(&o.id);
            let is_d = !is_f && self.descendant_ids.contains(&o.id);
            if !is_f && !is_d {
                continue;
            }
            if !newly_woken_this_tick.contains(&o.id) {
                if let Some(&ep_idx) = self.wake_ledger.open_episodes.get(&o.id) {
                    let ep = &mut self.wake_ledger.episodes[ep_idx];
                    if w.tick > ep.wake_tick {
                        ep.active_ticks += 1;
                    }
                    ep.max_biomass_after_wake = ep.max_biomass_after_wake.max(o.biomass);
                    ep.max_nodes_after_wake = ep.max_nodes_after_wake.max(o.nodes);
                    if o.biomass >= repro_mass_req(o.nodes) {
                        ep.reached_repro_mass = true;
                    }
                    ep.post_wake_fixed_delta = o.fixed.saturating_sub(ep.fixed_at_wake);
                    ep.post_wake_ingested_delta = o.ingested.saturating_sub(ep.ingested_at_wake);
                    ep.post_wake_oxidized_delta = o.oxidized.saturating_sub(ep.oxidized_at_wake);
                    ep.post_wake_fermented_delta = o.fermented.saturating_sub(ep.fermented_at_wake);
                    ep.end_tick = w.tick;
                }
            }
            let assim_now = (o.fixed + o.ingested) as i64;
            let da = match self.last_assim.insert(o.id, assim_now) {
                Some(prev) => assim_now - prev,
                None => {
                    if is_f {
                        0
                    } else {
                        assim_now
                    }
                }
            };
            if is_f {
                self.founder_assim_delta += da;
            } else {
                self.desc_assim_delta += da;
            }
            if let Ok(pos) = self.pre_pos.binary_search_by_key(&o.id, |x| x.0) {
                let (_id, c0, p0) = self.pre_pos[pos];
                let c1 = o.cell % CELLS;
                if c1 == c0 {
                    let flow = if let Some(ec) = env_buf.get(c0) {
                        sim_life::local_water_current_3d(ec, p0[2])
                    } else {
                        [0.0; 3]
                    };
                    let dx = (o.position[0] - p0[0]) - flow[0] * dt;
                    let dy = (o.position[1] - p0[1]) - flow[1] * dt;
                    let dz = o.position[2] - p0[2];
                    let h_disp = (dx * dx + dy * dy).sqrt();
                    let t_disp = (dx * dx + dy * dy + dz * dz).sqrt();
                    let s_par = signed_unit_grad_dot(dx, dy, par_grad, c0);
                    let s_det = signed_unit_grad_dot(dx, dy, det_grad, c0);
                    if is_f {
                        self.founder_horiz_flow_rel_disp_m += h_disp;
                        self.founder_total_flow_rel_disp_m += t_disp;
                        self.founder_signed_par_grad_disp_m += s_par;
                        self.founder_signed_det_grad_disp_m += s_det;
                        self.founder_signed_dz_m += dz;
                        self.founder_same_cell_steps += 1;
                    } else {
                        self.desc_horiz_flow_rel_disp_m += h_disp;
                        self.desc_total_flow_rel_disp_m += t_disp;
                        self.desc_signed_par_grad_disp_m += s_par;
                        self.desc_signed_det_grad_disp_m += s_det;
                        self.desc_signed_dz_m += dz;
                        self.desc_same_cell_steps += 1;
                    }
                } else if is_f {
                    self.founder_cell_crossings += 1;
                } else {
                    self.desc_cell_crossings += 1;
                }
            }
        }
        for sp in &w.life.spores {
            if self.pre_active_focal.contains(&sp.id) {
                self.encyst_atp_forfeited_uj += self.all_pre_atp.get(&sp.id).copied().unwrap_or(0);
            }
            if !newly_woken_this_tick.contains(&sp.id) {
                if let Some(ep_idx) = self.wake_ledger.open_episodes.remove(&sp.id) {
                    let ep = &mut self.wake_ledger.episodes[ep_idx];
                    ep.post_wake_fixed_delta = sp.fixed.saturating_sub(ep.fixed_at_wake);
                    ep.post_wake_ingested_delta = sp.ingested.saturating_sub(ep.ingested_at_wake);
                    ep.post_wake_oxidized_delta = sp.oxidized.saturating_sub(ep.oxidized_at_wake);
                    ep.post_wake_fermented_delta = sp.fermented.saturating_sub(ep.fermented_at_wake);
                    ep.end_tick = w.tick;
                    ep.end_fate = "ReEncysted".to_string();
                }
            }
        }
    }

    fn snapshot_json(&self, w: &World, initial_cohort_tier: Option<usize>) -> Value {
        let mut living_founders = 0usize;
        let mut living_descendants = 0usize;
        let mut living_desc_ancestry_sum = 0.0f64;
        let mut living_mixed_parent_descendants = 0usize;
        let mut living_founders_tier1_eligible = 0usize;
        let mut living_descendants_tier1_eligible = 0usize;
        let mut living_descendants_ever_paid_stroke = 0usize;
        let mut living_descendants_paid_stroke_post_wake = 0usize;
        let mut living_descendants_active_paying_reproductive = 0usize;
        let mut living_desc_founder_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut living_desc_founder_ancestry: BTreeMap<String, f64> = BTreeMap::new();
        let mut living_desc_refs: Vec<&sim_life::Organism> = Vec::new();
        let mut living_founder_refs: Vec<&sim_life::Organism> = Vec::new();

        for o in &w.life.organisms {
            if o.biomass <= 0 {
                continue;
            }
            if self.founders.contains(&o.id) {
                living_founders += 1;
                if is_tier1_eligible(o) {
                    living_founders_tier1_eligible += 1;
                }
                living_founder_refs.push(o);
            } else if self.descendant_ids.contains(&o.id) {
                living_descendants += 1;
                living_desc_ancestry_sum += self.ancestry_frac.get(&o.id).copied().unwrap_or(1.0);
                if self.mixed_parent_descendants.contains(&o.id) {
                    living_mixed_parent_descendants += 1;
                }
                if is_tier1_eligible(o) {
                    living_descendants_tier1_eligible += 1;
                }
                let paid_ever = self.ever_paid_stroke_ids.contains(&o.id);
                if paid_ever {
                    living_descendants_ever_paid_stroke += 1;
                    if self.unique_desc_parents.contains(&o.id) {
                        living_descendants_active_paying_reproductive += 1;
                    }
                }
                if self.post_wake_paid_stroke_ids.contains(&o.id) {
                    living_descendants_paid_stroke_post_wake += 1;
                }
                if let Some(fmap) = self.founder_contrib.get(&o.id) {
                    for (&fid, &fv) in fmap {
                        if fv > 0.0 {
                            let fk = fid.to_string();
                            *living_desc_founder_counts.entry(fk.clone()).or_insert(0) += 1;
                            *living_desc_founder_ancestry.entry(fk).or_insert(0.0) += fv;
                        }
                    }
                }
                living_desc_refs.push(o);
            }
        }
        living_desc_refs.sort_unstable_by_key(|o| o.id);
        let living_descendants_detail: Vec<Value> = living_desc_refs
            .iter()
            .take(64)
            .map(|o| {
                let fcontrib: BTreeMap<String, f64> = self
                    .founder_contrib
                    .get(&o.id)
                    .map(|m| m.iter().map(|(&k, &v)| (k.to_string(), v)).collect())
                    .unwrap_or_default();
                json!({
                    "id": o.id,
                    "is_founder": false,
                    "cell": o.cell % CELLS,
                    "birth_tick": o.birth_tick,
                    "nodes": o.nodes,
                    "biomass": o.biomass,
                    "muscle": o.expr.muscle,
                    "neural": o.expr.neural,
                    "photo": o.expr.photo,
                    "chemo": o.expr.chemo,
                    "gut": o.expr.gut,
                    "active_speed_ms": o.active_speed_ms,
                    "ancestry_frac": self.ancestry_frac.get(&o.id).copied().unwrap_or(1.0),
                    "tier1_eligible": is_tier1_eligible(o),
                    "ever_paid_stroke": self.ever_paid_stroke_ids.contains(&o.id),
                    "woken": self.woken_ids.contains(&o.id),
                    "post_wake_paid_stroke": self.post_wake_paid_stroke_ids.contains(&o.id),
                    "is_reproductive_parent": self.unique_desc_parents.contains(&o.id),
                    "founder_contrib": fcontrib,
                })
            })
            .collect();

        let mut dormant_founders = 0usize;
        let mut dormant_descendants = 0usize;
        let mut dormant_desc_ancestry_sum = 0.0f64;
        let mut dormant_desc_founder_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut dormant_desc_founder_ancestry: BTreeMap<String, f64> = BTreeMap::new();
        let mut dormant_refs: Vec<(bool, &sim_life::DormantSpore)> = Vec::new();
        for sp in &w.life.spores {
            if self.founders.contains(&sp.id) {
                dormant_founders += 1;
                dormant_refs.push((true, sp));
            } else if self.descendant_ids.contains(&sp.id) {
                dormant_descendants += 1;
                dormant_desc_ancestry_sum += self.ancestry_frac.get(&sp.id).copied().unwrap_or(1.0);
                if let Some(fmap) = self.founder_contrib.get(&sp.id) {
                    for (&fid, &fv) in fmap {
                        if fv > 0.0 {
                            let fk = fid.to_string();
                            *dormant_desc_founder_counts.entry(fk.clone()).or_insert(0) += 1;
                            *dormant_desc_founder_ancestry.entry(fk).or_insert(0.0) += fv;
                        }
                    }
                }
                dormant_refs.push((false, sp));
            }
        }
        let dormant_members_detail: Vec<Value> = if self.founders.len() <= 8 || dormant_refs.len() <= 32 {
            dormant_refs.sort_unstable_by_key(|(_, sp)| sp.id);
            let env_buf = w.env_buf();
            dormant_refs
                .iter()
                .take(32)
                .map(|(is_f, sp)| {
                    let c = sp.cell % CELLS;
                    let env_opt = env_buf.get(c).copied();
                    let temp_k = env_opt.map(|env| {
                        if env.is_vent {
                            env.vent_temp_k
                        } else {
                            env.temperature_k
                        }
                    });
                    json!({
                        "id": sp.id,
                        "is_founder": is_f,
                        "cell": c,
                        "biomass": sp.biomass,
                        "encyst_tick": sp.encyst_tick,
                        "senescence_load_ppm": sp.senescence_load_ppm,
                        "ancestry_frac": self.ancestry_frac.get(&sp.id).copied().unwrap_or(1.0),
                        "cell_labile": w.life.labile_detritus(c),
                        "cell_pom": w.life.cell_pom().get(c).copied().unwrap_or(0),
                        "cell_surface_par": env_opt.map(|e| e.par),
                        "local_h2s_norm": env_opt.map(|e| e.local_h2s_norm),
                        "temp_k": temp_k,
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let fc = self.founders.len();
        let fc_f = fc as f64;
        let founder_ids: Vec<u64> = self.founders.iter().copied().collect();
        let dt = sim_life::mechanics::DT;
        let f_speed = if self.founder_same_cell_steps > 0 {
            self.founder_horiz_flow_rel_disp_m / (self.founder_same_cell_steps as f64 * dt)
        } else {
            0.0
        };
        let d_speed = if self.desc_same_cell_steps > 0 {
            self.desc_horiz_flow_rel_disp_m / (self.desc_same_cell_steps as f64 * dt)
        } else {
            0.0
        };
        let total_ticks = self.founder_active_org_ticks + self.desc_active_org_ticks;
        let mut m = serde_json::Map::new();
        if let Some(tier) = initial_cohort_tier {
            m.insert("initial_cohort_tier".to_string(), json!(tier));
        }
        m.insert("founder_ids".to_string(), json!(founder_ids));
        m.insert("founder_count".to_string(), json!(fc));
        m.insert("living_founders".to_string(), json!(living_founders));
        m.insert("living_founders_tier1_eligible".to_string(), json!(living_founders_tier1_eligible));
        m.insert("dormant_founders".to_string(), json!(dormant_founders));
        m.insert("unique_descendants_born".to_string(), json!(self.descendant_ids.len()));
        m.insert("descendant_births".to_string(), json!(self.descendant_births));
        m.insert("living_descendants".to_string(), json!(living_descendants));
        m.insert("living_descendants_tier1_eligible".to_string(), json!(living_descendants_tier1_eligible));
        m.insert("living_descendants_ever_paid_stroke".to_string(), json!(living_descendants_ever_paid_stroke));
        m.insert("living_descendants_paid_stroke_post_wake".to_string(), json!(living_descendants_paid_stroke_post_wake));
        m.insert("living_descendants_active_paying_reproductive".to_string(), json!(living_descendants_active_paying_reproductive));
        m.insert("dormant_descendants".to_string(), json!(dormant_descendants));
        m.insert("living_desc_founder_counts".to_string(), json!(living_desc_founder_counts));
        m.insert("living_desc_founder_ancestry".to_string(), json!(living_desc_founder_ancestry));
        m.insert("dormant_desc_founder_counts".to_string(), json!(dormant_desc_founder_counts));
        m.insert("dormant_desc_founder_ancestry".to_string(), json!(dormant_desc_founder_ancestry));
        m.insert("living_descendants_detail".to_string(), json!(living_descendants_detail));
        if self.founders.len() <= 8 {
            living_founder_refs.sort_unstable_by_key(|o| o.id);
            let fdetail: Vec<Value> = living_founder_refs
                .iter()
                .map(|o| {
                    json!({
                        "id": o.id,
                        "cell": o.cell % CELLS,
                        "nodes": o.nodes,
                        "biomass": o.biomass,
                        "muscle": o.expr.muscle,
                        "neural": o.expr.neural,
                        "photo": o.expr.photo,
                        "chemo": o.expr.chemo,
                        "gut": o.expr.gut,
                        "active_speed_ms": o.active_speed_ms,
                        "tier1_eligible": is_tier1_eligible(o),
                        "ever_paid_stroke": self.ever_paid_stroke_ids.contains(&o.id),
                        "woken": self.woken_ids.contains(&o.id),
                        "post_wake_paid_stroke": self.post_wake_paid_stroke_ids.contains(&o.id),
                        "is_reproductive_parent": self.unique_founder_parents.contains(&o.id),
                    })
                })
                .collect();
            m.insert("living_founders_detail".to_string(), json!(fdetail));
        }
        if !dormant_members_detail.is_empty() {
            m.insert("dormant_members_detail".to_string(), json!(dormant_members_detail));
        }
        m.insert(
            "living_descendants_per_founder".to_string(),
            if fc > 0 { json!(living_descendants as f64 / fc_f) } else { Value::Null },
        );
        m.insert(
            "living_desc_ancestry_sum".to_string(),
            json!(living_desc_ancestry_sum),
        );
        m.insert(
            "living_desc_ancestry_per_founder".to_string(),
            if fc > 0 { json!(living_desc_ancestry_sum / fc_f) } else { Value::Null },
        );
        m.insert(
            "living_total_per_founder".to_string(),
            if fc > 0 {
                json!((living_founders + living_descendants) as f64 / fc_f)
            } else {
                Value::Null
            },
        );
        m.insert(
            "dormant_descendants_per_founder".to_string(),
            if fc > 0 { json!(dormant_descendants as f64 / fc_f) } else { Value::Null },
        );
        m.insert(
            "dormant_desc_ancestry_sum".to_string(),
            json!(dormant_desc_ancestry_sum),
        );
        m.insert(
            "dormant_desc_ancestry_per_founder".to_string(),
            if fc > 0 { json!(dormant_desc_ancestry_sum / fc_f) } else { Value::Null },
        );
        m.insert(
            "mixed_parent_descendants_born".to_string(),
            json!(self.mixed_parent_descendants_born),
        );
        m.insert(
            "living_mixed_parent_descendants".to_string(),
            json!(living_mixed_parent_descendants),
        );
        m.insert("founder_active_org_ticks".to_string(), json!(self.founder_active_org_ticks));
        m.insert("desc_active_org_ticks".to_string(), json!(self.desc_active_org_ticks));
        m.insert(
            "total_active_org_ticks_per_founder".to_string(),
            if fc > 0 { json!(total_ticks as f64 / fc_f) } else { Value::Null },
        );
        m.insert(
            "desc_active_org_ticks_per_founder".to_string(),
            if fc > 0 { json!(self.desc_active_org_ticks as f64 / fc_f) } else { Value::Null },
        );
        m.insert("founder_paid_strokes".to_string(), json!(self.founder_paid_strokes));
        m.insert("founder_paid_uj".to_string(), json!(self.founder_paid_uj));
        m.insert("desc_paid_strokes".to_string(), json!(self.desc_paid_strokes));
        m.insert("desc_paid_uj".to_string(), json!(self.desc_paid_uj));
        m.insert("founder_assim_delta".to_string(), json!(self.founder_assim_delta));
        m.insert("desc_assim_delta".to_string(), json!(self.desc_assim_delta));
        m.insert(
            "founder_assim_per_active_org_tick".to_string(),
            if self.founder_active_org_ticks > 0 {
                json!(self.founder_assim_delta as f64 / self.founder_active_org_ticks as f64)
            } else {
                Value::Null
            },
        );
        m.insert(
            "desc_assim_per_active_org_tick".to_string(),
            if self.desc_active_org_ticks > 0 {
                json!(self.desc_assim_delta as f64 / self.desc_active_org_ticks as f64)
            } else {
                Value::Null
            },
        );
        m.insert(
            "combined_assim_per_active_org_tick".to_string(),
            if total_ticks > 0 {
                json!((self.founder_assim_delta + self.desc_assim_delta) as f64 / total_ticks as f64)
            } else {
                Value::Null
            },
        );
        m.insert("founder_horiz_flow_rel_disp_m".to_string(), json!(self.founder_horiz_flow_rel_disp_m));
        m.insert("founder_mean_horiz_flow_rel_speed_ms".to_string(), json!(f_speed));
        m.insert("founder_total_flow_rel_disp_m".to_string(), json!(self.founder_total_flow_rel_disp_m));
        m.insert("founder_signed_par_grad_disp_m".to_string(), json!(self.founder_signed_par_grad_disp_m));
        m.insert("founder_signed_det_grad_disp_m".to_string(), json!(self.founder_signed_det_grad_disp_m));
        m.insert("founder_signed_dz_m".to_string(), json!(self.founder_signed_dz_m));
        m.insert("founder_cell_crossings".to_string(), json!(self.founder_cell_crossings));
        m.insert("desc_horiz_flow_rel_disp_m".to_string(), json!(self.desc_horiz_flow_rel_disp_m));
        m.insert("desc_mean_horiz_flow_rel_speed_ms".to_string(), json!(d_speed));
        m.insert("desc_total_flow_rel_disp_m".to_string(), json!(self.desc_total_flow_rel_disp_m));
        m.insert("desc_signed_par_grad_disp_m".to_string(), json!(self.desc_signed_par_grad_disp_m));
        m.insert("desc_signed_det_grad_disp_m".to_string(), json!(self.desc_signed_det_grad_disp_m));
        m.insert("desc_signed_dz_m".to_string(), json!(self.desc_signed_dz_m));
        m.insert("desc_cell_crossings".to_string(), json!(self.desc_cell_crossings));
        m.insert(
            "unique_reproductive_parents".to_string(),
            json!(self.unique_reproductive_parents.len()),
        );
        m.insert(
            "unique_founder_parents".to_string(),
            json!(self.unique_founder_parents.len()),
        );
        m.insert(
            "unique_desc_parents".to_string(),
            json!(self.unique_desc_parents.len()),
        );
        m.insert(
            "unique_cap_denied_candidates".to_string(),
            json!(self.unique_cap_denied_candidates.len()),
        );
        m.insert(
            "total_cap_denied_events".to_string(),
            json!(self.total_cap_denied_events),
        );
        m.insert("successful_wakes".to_string(), json!(self.successful_wakes));
        m.insert("unique_woken_ids".to_string(), json!(self.woken_ids.len()));
        m.insert(
            "woken_subsequent_parents".to_string(),
            json!(self.woken_subsequent_parents.len()),
        );
        m.insert(
            "woken_subsequent_births".to_string(),
            json!(self.woken_subsequent_births),
        );
        m.insert("founder_deaths_by_cause".to_string(), json!(self.founder_deaths_by_cause));
        m.insert("desc_deaths_by_cause".to_string(), json!(self.desc_deaths_by_cause));
        let unified = w.life.use_unified_feeding_kernel;
        let mut terminal_live_atp_uj = 0i64;
        let mut terminal_live_biomass = 0i64;
        let mut terminal_pending_c = 0.0f64;
        let mut terminal_oxidized = 0u64;
        let mut terminal_fermented = 0u64;
        for o in &w.life.organisms {
            if self.lineage_ids.contains(&o.id) {
                terminal_live_atp_uj += o.atp_uj;
                terminal_live_biomass += o.biomass;
                terminal_pending_c += org_pending_c(o, unified);
                terminal_oxidized += o.oxidized;
                terminal_fermented += o.fermented;
            }
        }
        let mut terminal_dormant_biomass = 0i64;
        for sp in &w.life.spores {
            if self.lineage_ids.contains(&sp.id) {
                terminal_dormant_biomass += sp.biomass;
                terminal_oxidized += sp.oxidized;
                terminal_fermented += sp.fermented;
            }
        }
        for &(ox, ferm) in self.dead_final_res_ops.values() {
            terminal_oxidized += ox;
            terminal_fermented += ferm;
        }
        let init_ox_sum: u64 = self.init_res_ops.values().map(|x| x.0).sum();
        let init_ferm_sum: u64 = self.init_res_ops.values().map(|x| x.1).sum();
        let d_oxidized = terminal_oxidized.saturating_sub(init_ox_sum);
        let d_fermented = terminal_fermented.saturating_sub(init_ferm_sum);
        let resp_atp_uj = i128::from(d_oxidized) * i128::from(sim_life::RESPIRATORY_YIELD_UJ);
        let ferm_atp_uj = i128::from(d_fermented) * i128::from(sim_life::FERMENTATION_YIELD_UJ);
        let stroke_uj = i128::from(self.founder_paid_uj + self.desc_paid_uj);
        let implied_non_stroke_sink_uj = i128::from(self.init_live_atp_uj)
            + resp_atp_uj
            + ferm_atp_uj
            + i128::from(self.mixed_parent_atp_in_uj)
            - stroke_uj
            - i128::from(self.lineage_birth_synthesis_atp_uj)
            - i128::from(self.encyst_atp_forfeited_uj)
            - i128::from(self.death_atp_forfeited_uj)
            - i128::from(terminal_live_atp_uj);
        m.insert(
            "exact_lineage_atp_balance".to_string(),
            json!({
                "init_live_atp_uj": self.init_live_atp_uj,
                "init_live_biomass": self.init_live_biomass,
                "init_dormant_biomass": self.init_dormant_biomass,
                "init_pending_c": self.init_pending_c,
                "terminal_live_atp_uj": terminal_live_atp_uj,
                "terminal_live_biomass": terminal_live_biomass,
                "terminal_dormant_biomass": terminal_dormant_biomass,
                "terminal_pending_c": terminal_pending_c,
                "d_oxidized": d_oxidized,
                "d_fermented": d_fermented,
                "respiratory_atp_in_uj": resp_atp_uj.to_string(),
                "fermentative_atp_in_uj": ferm_atp_uj.to_string(),
                "mixed_parent_atp_in_uj": self.mixed_parent_atp_in_uj,
                "mixed_parent_child_total_atp_uj": self.mixed_parent_child_total_atp_uj,
                "mixed_parent_biomass_in": self.mixed_parent_biomass_in,
                "stroke_uj": (self.founder_paid_uj + self.desc_paid_uj),
                "lineage_birth_synthesis_atp_uj": self.lineage_birth_synthesis_atp_uj,
                "encyst_atp_forfeited_uj": self.encyst_atp_forfeited_uj,
                "death_atp_forfeited_uj": self.death_atp_forfeited_uj,
                "implied_non_stroke_sink_uj": implied_non_stroke_sink_uj.to_string(),
            }),
        );
        Value::Object(m)
    }
}

fn parse_save_ckpt_at(specs: &[String], extra_ticks: u64) -> Result<BTreeMap<u64, PathBuf>> {
    let mut map = BTreeMap::new();
    for raw in specs {
        let Some((off_s, path_s)) = raw.split_once('=') else {
            anyhow::bail!("invalid --save-ckpt-at `{raw}` (expected OFFSET=PATH)");
        };
        let off: u64 = off_s
            .trim()
            .parse()
            .with_context(|| format!("invalid offset in --save-ckpt-at `{raw}`"))?;
        ensure!(
            off > 0 && off <= extra_ticks,
            "--save-ckpt-at offset {off} out of range 1..={extra_ticks}"
        );
        let p = PathBuf::from(path_s.trim());
        ensure!(
            !p.as_os_str().is_empty(),
            "empty path in --save-ckpt-at `{raw}`"
        );
        ensure!(
            !map.contains_key(&off),
            "duplicate --save-ckpt-at offset {off}"
        );
        map.insert(off, p);
    }
    Ok(map)
}

fn parse_observe_ids(spec: Option<&str>) -> Result<BTreeSet<u64>> {
    let Some(s) = spec else {
        return Ok(BTreeSet::new());
    };
    let trimmed = s.trim();
    ensure!(!trimmed.is_empty(), "--observe-ids must not be empty");
    let mut set = BTreeSet::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        ensure!(!t.is_empty(), "empty token in --observe-ids `{s}`");
        let id: u64 = t
            .parse()
            .with_context(|| format!("invalid organism id `{t}` in --observe-ids `{s}`"))?;
        ensure!(id > 0, "--observe-ids contains invalid id 0");
        set.insert(id);
    }
    Ok(set)
}

fn clean_world_hash(
    w: &mut World,
    prev_stroke_tel: bool,
    prev_eco_ledger: bool,
) -> Result<String> {
    let cur_da = w.life.disable_actuator_strokes_diag;
    let cur_mask = std::mem::replace(
        &mut w.life.actuator_mask_diag,
        sim_life::ActuatorMaskDiag::AllOn,
    );
    w.life.track_stroke_telemetry = prev_stroke_tel;
    w.life.track_ecology_ledger = prev_eco_ledger;
    w.life.disable_actuator_strokes_diag = false;
    let h = sim(w.hash());
    w.life.track_stroke_telemetry = true;
    w.life.track_ecology_ledger = true;
    w.life.disable_actuator_strokes_diag = cur_da;
    w.life.actuator_mask_diag = cur_mask;
    h
}

fn save_clean_ckpt(
    w: &mut World,
    path: &Path,
    prev_stroke_tel: bool,
    prev_eco_ledger: bool,
) -> Result<String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let cur_da = w.life.disable_actuator_strokes_diag;
    let cur_mask = std::mem::replace(
        &mut w.life.actuator_mask_diag,
        sim_life::ActuatorMaskDiag::AllOn,
    );
    w.life.track_stroke_telemetry = prev_stroke_tel;
    w.life.track_ecology_ledger = prev_eco_ledger;
    w.life.disable_actuator_strokes_diag = false;
    let packed = pack(w);
    w.life.track_stroke_telemetry = true;
    w.life.track_ecology_ledger = true;
    w.life.disable_actuator_strokes_diag = cur_da;
    w.life.actuator_mask_diag = cur_mask;
    let (hash, bytes) = packed?;
    fs::write(path, bytes)?;
    Ok(hash)
}

fn assay_fixed_family(w: &World, obs_acc: &CausalCohortAccum) -> Value {
    let orgs = &w.life.organisms;
    let mut obs_idx: Vec<usize> = orgs
        .iter()
        .enumerate()
        .filter(|(_, o)| o.biomass > 0 && obs_acc.lineage_ids.contains(&o.id))
        .map(|(i, _)| i)
        .collect();
    obs_idx.sort_unstable_by_key(|&i| (std::cmp::Reverse(orgs[i].nodes), orgs[i].id));
    let active_count = obs_idx.len();
    let tier1_eligible_count = obs_idx
        .iter()
        .filter(|&&i| is_tier1_eligible(&orgs[i]))
        .count();
    if active_count == 0 {
        return json!({
            "tick": w.tick,
            "active_count": 0,
            "tier1_eligible_count": 0,
            "assayed": false,
        });
    }
    obs_idx.truncate(32);
    let (cc4_d, _) = sim_life::taxis_assay_cohort_opts(
        orgs,
        1,
        &obs_idx,
        w.seed,
        1.0,
        0.04,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanCadence4,
    );
    let (rc4_d, _) = sim_life::taxis_assay_cohort_opts(
        orgs,
        1,
        &obs_idx,
        w.seed,
        1.0,
        0.0,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::GenomeResetCadence4,
    );
    let (flat_d, _) = sim_life::taxis_assay_cohort_opts(
        orgs,
        1,
        &obs_idx,
        w.seed,
        0.0,
        0.04,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanCadence4,
    );
    let run_rot8 = |eta: f64, mode: sim_life::TaxisTransferMode| -> Value {
        let mut vr_sum = 0.0f64;
        let mut g_sum = 0.0f64;
        let mut min_g = f64::INFINITY;
        let mut max_g = f64::NEG_INFINITY;
        let mut pos_n = 0usize;
        for k in 0..8usize {
            let s_k = w
                .seed
                .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let h_off = (k as f64) * std::f64::consts::TAU / 8.0;
            let (dk, _) = sim_life::taxis_assay_cohort_opts_with_heading_offset(
                orgs, 1, &obs_idx, s_k, 1.0, eta, 1.0, 1.0, mode, h_off,
            );
            vr_sum += dk.v_ratio;
            g_sum += dk.taxis_gain;
            if dk.taxis_gain < min_g {
                min_g = dk.taxis_gain;
            }
            if dk.taxis_gain > max_g {
                max_g = dk.taxis_gain;
            }
            if dk.taxis_gain > 0.0 {
                pos_n += 1;
            }
        }
        json!({
            "mean_v_ratio": vr_sum / 8.0,
            "mean_gain": g_sum / 8.0,
            "min_gain": if min_g.is_finite() { min_g } else { 0.0 },
            "max_gain": if max_g.is_finite() { max_g } else { 0.0 },
            "pos_count": pos_n,
        })
    };
    let mut per_organism: Vec<Value> = Vec::with_capacity(obs_idx.len());
    for &idx in &obs_idx {
        let o = &orgs[idx];
        let single = [idx];
        let (occ4, _) = sim_life::taxis_assay_cohort_opts(
            orgs,
            1,
            &single,
            w.seed,
            1.0,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
        );
        let (orc4, _) = sim_life::taxis_assay_cohort_opts(
            orgs,
            1,
            &single,
            w.seed,
            1.0,
            0.0,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::GenomeResetCadence4,
        );
        per_organism.push(json!({
            "id": o.id,
            "is_founder": obs_acc.founders.contains(&o.id),
            "cell": o.cell % CELLS,
            "nodes": o.nodes,
            "biomass": o.biomass,
            "muscle": o.expr.muscle,
            "neural": o.expr.neural,
            "tier1_eligible": is_tier1_eligible(o),
            "cc4_v_ratio": occ4.v_ratio,
            "cc4_gain": occ4.taxis_gain,
            "rc4_v_ratio": orc4.v_ratio,
            "rc4_gain": orc4.taxis_gain,
        }));
    }
    json!({
        "tick": w.tick,
        "active_count": active_count,
        "assayed": true,
        "assayed_count": obs_idx.len(),
        "tier1_eligible_count": tier1_eligible_count,
        "clean_cadence4": {
            "v_ratio": cc4_d.v_ratio,
            "max_single_v_ratio": cc4_d.max_single_v_ratio,
            "taxis_gain": cc4_d.taxis_gain,
            "dx_real": cc4_d.dx_real,
            "dx_shuf": cc4_d.dx_shuf,
            "n_tested": cc4_d.n_tested,
        },
        "reset_cadence4": {
            "v_ratio": rc4_d.v_ratio,
            "max_single_v_ratio": rc4_d.max_single_v_ratio,
            "taxis_gain": rc4_d.taxis_gain,
            "dx_real": rc4_d.dx_real,
            "dx_shuf": rc4_d.dx_shuf,
            "n_tested": rc4_d.n_tested,
        },
        "rotations_8_cc4": run_rot8(0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "rotations_8_rc4": run_rot8(0.0, sim_life::TaxisTransferMode::GenomeResetCadence4),
        "flat_field_gain": flat_d.taxis_gain,
        "per_organism": per_organism,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_continue_pilot(
    ckpt: &Path,
    extra_ticks: u64,
    sample_every: u64,
    mutation_rate: Option<f64>,
    enable_intralocus_recomb: Option<bool>,
    disable_p1: Option<bool>,
    p2_eps: Option<f64>,
    disable_p3: Option<bool>,
    disable_optical_relief: Option<bool>,
    use_projected_area_optical: Option<bool>,
    enable_f2_same_layer_par: Option<bool>,
    use_swept_contact_predation: Option<bool>,
    use_non_interpenetrating_birth: Option<bool>,
    use_age_expenditure_senescence: Option<bool>,
    use_stock_dependent_sediment: Option<bool>,
    use_unified_feeding_kernel: Option<bool>,
    use_energetic_germination: Option<bool>,
    use_prepaid_stroke_escrow: Option<bool>,
    use_settled_interoception: Option<bool>,
    disable_sh_linear_slip: Option<bool>,
    use_physical_modal_admission: Option<bool>,
    disable_fixed_rollout_candidates: Option<bool>,
    use_funded_target_slew: Option<bool>,
    disable_actuators: Option<bool>,
    actuator_mode: Option<&str>,
    focal_cohort: Option<&str>,
    causal_fork: bool,
    save_mid_ckpt: Option<&Path>,
    save_ckpt_at: &[String],
    observe_ids: Option<&str>,
    save_ckpt: Option<&Path>,
) -> Result<()> {
    ensure!(sample_every > 0, "sample_every must be > 0");
    let save_ckpt_map = parse_save_ckpt_at(save_ckpt_at, extra_ticks)?;
    let obs_id_set = parse_observe_ids(observe_ids)?;
    let eff_actuator_mode = if let Some(am) = actuator_mode {
        let parsed = FocalActuatorMode::parse(am)?;
        if disable_actuators == Some(true) && parsed != FocalActuatorMode::AllOff {
            anyhow::bail!(
                "conflicting flags: --disable-actuators=true with --actuator-mode {}",
                parsed.as_str()
            );
        }
        if disable_actuators == Some(false) && parsed == FocalActuatorMode::AllOff {
            anyhow::bail!("conflicting flags: --disable-actuators=false with --actuator-mode all-off");
        }
        parsed
    } else if disable_actuators == Some(true) {
        FocalActuatorMode::AllOff
    } else {
        FocalActuatorMode::AllOn
    };
    let eff_focal_cohort = match focal_cohort {
        None | Some("swimmer") => "swimmer",
        Some("assay") => "assay",
        Some(other) => anyhow::bail!("invalid --focal-cohort `{other}` (expected swimmer|assay)"),
    };
    ensure!(
        causal_fork || matches!(eff_actuator_mode, FocalActuatorMode::AllOn | FocalActuatorMode::AllOff),
        "--actuator-mode {} requires --causal-fork",
        eff_actuator_mode.as_str()
    );

    let raw_bytes = fs::read(ckpt).with_context(|| format!("read {}", ckpt.display()))?;
    let unpacked = unpack_with_provenance(&raw_bytes)?;
    let mut w = unpacked.world;
    if let Some(recomb) = enable_intralocus_recomb {
        w.life.enable_intralocus_recomb = recomb;
    }
    if let Some(dp1) = disable_p1 {
        w.life.disable_p1_interface_mix = dp1;
    }
    if let Some(eps) = p2_eps {
        w.life.set_p2_spatial_eps(eps);
    }
    if let Some(dp3) = disable_p3 {
        w.life.disable_p3_mass_action_bed = dp3;
    }
    let eff_d_rel = disable_optical_relief.unwrap_or(w.life.disable_optical_relief);
    let eff_proj_a = use_projected_area_optical.unwrap_or(w.life.use_projected_area_optical);
    let eff_f2_par = enable_f2_same_layer_par.unwrap_or(w.life.enable_f2_same_layer_par);
    w.life.set_optical_modes(eff_d_rel, eff_proj_a, eff_f2_par);
    let eff_swept = use_swept_contact_predation.unwrap_or(w.life.use_swept_contact_predation);
    let eff_non_interp =
        use_non_interpenetrating_birth.unwrap_or(w.life.use_non_interpenetrating_birth);
    w.life.set_predation_birth_modes(eff_swept, eff_non_interp);
    let eff_senescence =
        use_age_expenditure_senescence.unwrap_or(w.life.use_age_expenditure_senescence);
    let eff_stock_sed =
        use_stock_dependent_sediment.unwrap_or(w.life.use_stock_dependent_sediment);
    w.life.set_stage_c_modes(eff_senescence, eff_stock_sed);
    let eff_unified_feed =
        use_unified_feeding_kernel.unwrap_or(w.life.use_unified_feeding_kernel);
    let eff_energetic_germ =
        use_energetic_germination.unwrap_or(w.life.use_energetic_germination);
    w.life
        .set_v21_biophysical_modes(eff_unified_feed, eff_energetic_germ);
    let eff_prepaid_escrow =
        use_prepaid_stroke_escrow.unwrap_or(w.life.use_prepaid_stroke_escrow);
    w.life.set_prepaid_stroke_escrow(eff_prepaid_escrow);
    let eff_settled_intero =
        use_settled_interoception.unwrap_or(w.life.use_settled_interoception);
    let eff_disable_sh_slip =
        disable_sh_linear_slip.unwrap_or(w.life.disable_sh_linear_slip());
    let eff_phys_modal =
        use_physical_modal_admission.unwrap_or(w.life.use_physical_modal_admission);
    let eff_disable_rollout =
        disable_fixed_rollout_candidates.unwrap_or(w.life.disable_fixed_rollout_candidates);
    let eff_funded_slew = use_funded_target_slew.unwrap_or(w.life.use_funded_target_slew);
    // Only an explicit slip switch ends the water renewal the file was saved with.
    let renewal = (disable_sh_linear_slip.is_none() && w.life.water_renewal_on())
        .then(|| w.life.sh_transport.clone());
    w.life.set_r2_modes(
        eff_settled_intero,
        eff_disable_sh_slip,
        eff_phys_modal,
        eff_disable_rollout,
        eff_funded_slew,
    );
    if let Some(renewal) = renewal {
        w.life.sh_transport = renewal;
    }
    let eff_disable_actuators = matches!(eff_actuator_mode, FocalActuatorMode::AllOff);
    w.life.disable_actuator_strokes_diag = eff_disable_actuators;
    w.life.actuator_mask_diag = match eff_actuator_mode {
        FocalActuatorMode::AllOff => sim_life::ActuatorMaskDiag::AllOff,
        _ => sim_life::ActuatorMaskDiag::AllOn,
    };
    w.life.track_mutation_stats = true;
    if let Some(mr) = mutation_rate {
        w.life.mutation_rate = mr;
    }
    sim(w.audit())?;
    let init_drift = drift(&w);
    ensure!(
        init_drift.iter().all(|x| x == "0"),
        "initial checkpoint has non-zero drift: {:?}",
        init_drift
    );
    let start_blake3_hash = sim(w.hash())?;
    let start_substep_clamp_count = w.life.total_substep_clamp_count;
    let start_substep_nonfinite_recoveries = w.life.total_substep_nonfinite_recoveries;
    let prev_stroke_tel = w.life.track_stroke_telemetry;
    let prev_eco_ledger = w.life.track_ecology_ledger;
    w.life.track_stroke_telemetry = true;
    w.life.track_ecology_ledger = true;
    w.life.death_overlap_diag = Default::default();
    w.life.modal_conv_diag = Default::default();
    w.life.pred_sweep_diag = Default::default();
    w.life.holdfast_diag = Default::default();
    w.life.stroke_cmd_ticks = 0;
    w.life.stroke_funded_ticks = 0;
    w.life.stroke_fresh_paid_ticks = 0;
    w.life.stroke_fresh_paid_uj = 0;
    w.life.stroke_escrow_only_ticks = 0;
    w.life.stroke_work_pos_j_sum = 0.0;
    w.life.stroke_work_closure_violations = 0;

    let start_tick = w.tick;
    let end_tick = start_tick + extra_ticks;

    let sample_state = |w: &World,
                        window_deaths: &BTreeMap<String, u64>,
                        cum_senescence_deaths: u64|
     -> Result<Value> {
        let zero_drift = w.ledger.totals() == w.initial;
        ensure!(zero_drift, "conservation drift detected at tick {}: {:?}", w.tick, drift(w));
        let orgs = &w.life.organisms;
        let metrics = w.life.metrics();
        let modal_sway = orgs.iter().filter(|o| o.modal_sway.is_some()).count();
        let live_land = orgs.iter().filter(|o| o.body_water_umol > 0).count();
        let motile_ge08 = orgs
            .iter()
            .filter(|o| o.nodes >= 3 && o.expr.muscle >= 0.08 && !o.sessile_anchored)
            .count();
        let neural_gt01 = orgs.iter().filter(|o| o.expr.neural > 0.01).count();
        let neural_gt05 = orgs.iter().filter(|o| o.expr.neural > 0.05).count();
        let max_active_speed_ms = orgs.iter().map(|o| o.active_speed_ms).fold(0.0f64, f64::max);
        let living_biomass: i64 = orgs.iter().map(|o| o.biomass).sum();
        let spore_biomass: i64 = w.life.spores.iter().map(|s| s.biomass).sum();
        let cell_pom_total: i64 = w.life.cell_pom().iter().sum();
        let cell_det_total: i64 = w.life.cell_detritus().iter().sum();
        let bed_detritus_total = (cell_det_total - cell_pom_total).max(0);
        let cell_labile_total: i64 = w.life.cell_labile().iter().sum();
        let buried_detritus_total = (bed_detritus_total - cell_labile_total).max(0);
        let mean_nodes = orgs.iter().map(|o| o.nodes as f64).sum::<f64>() / orgs.len().max(1) as f64;
        let lipid_floater_n = orgs
            .iter()
            .filter(|o| o.expr.mineral < 0.12 && o.expr.lipid > 0.12)
            .count();
        let sea_level_now = w.geo.sea_level_m(w.tick);
        let shallow_lipid_floater_n = orgs
            .iter()
            .filter(|o| {
                if o.land.is_some()
                    || o.biomass <= 0
                    || o.expr.mineral >= 0.12
                    || o.expr.lipid <= 0.12
                {
                    return false;
                }
                let elev = w.geo.elevation_m(o.cell % sim_geo::mesh::CELLS, w.tick);
                sea_level_now.is_finite()
                    && elev.is_finite()
                    && elev < sea_level_now
                    && (sea_level_now - o.position[2]).max(0.0) < 0.5
            })
            .count();
        let emergent_floater_n = orgs
            .iter()
            .filter(|o| {
                if o.land.is_some() || o.biomass <= 0 {
                    return false;
                }
                let elev = w.geo.elevation_m(o.cell % sim_geo::mesh::CELLS, w.tick);
                sea_level_now.is_finite()
                    && elev.is_finite()
                    && elev < sea_level_now
                    && !sim_life::organism_is_fully_submerged(o, sea_level_now)
            })
            .count();
        let surface_bin0_photon_share = w.life.last_l1_surface_bin0_photon_share();
        let last_l1_photon_tick = w.life.last_l1_photon_tick();
        let motile_ge08_neural_gt002_n = orgs
            .iter()
            .filter(|o| {
                o.land.is_none()
                    && o.biomass > 0
                    && o.nodes >= 3
                    && !o.sessile_anchored
                    && o.expr.muscle >= 0.08
                    && o.expr.neural > 0.02
            })
            .count();
        let viral_prev = w.live_viral_prevalence();
        let viral_extant_strains = w.patho.extant_viral_strain_count();
        let viral_cap_refusals = w.patho.arena.total_capacity_refusals();
        let viral_excision_cap_refusals = w.patho.arena.excision_capacity_refusals;
        let viral_mutation_cap_refusals = w.patho.arena.mutation_capacity_refusals;

        let (cohort_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(orgs);
        let cohort_func_hetero_count = cohort_idx
            .iter()
            .filter_map(|&i| orgs.get(i))
            .filter(|o| o.ingested > o.fixed)
            .count();
        let cohort_nonzero_turn_count = cohort_idx
            .iter()
            .filter_map(|&i| orgs.get(i))
            .filter(|o| {
                o.brain.w_reflex[1].iter().any(|&x| x.abs() > 1e-6)
                    || o.brain.w_act[1].iter().any(|&x| x.abs() > 1e-6)
            })
            .count();

        let (canon_diag, _) = sim_life::taxis_assay_cohort_full_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            1.0,
            0.04,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
            true,
            true,
            0.0,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        let canonical_gate2a = json!({
            "v_ratio": canon_diag.v_ratio,
            "max_single_v_ratio": canon_diag.max_single_v_ratio,
            "taxis_gain": canon_diag.taxis_gain,
            "dx_real": canon_diag.dx_real,
            "dx_shuf": canon_diag.dx_shuf,
            "n_tested": canon_diag.n_tested,
            "n_photo_dom": canon_diag.n_photo_dom,
            "n_hetero_dom": canon_diag.n_hetero_dom,
            "cohort_tier": cohort_tier,
        });

        let mut rot_vr_sum = 0.0f64;
        let mut rot_g_sum = 0.0f64;
        let mut rot_min_g = f64::INFINITY;
        let mut rot_max_g = f64::NEG_INFINITY;
        let mut rot_pos = 0usize;
        for k in 0..8usize {
            let s_k = w.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let heading_offset_rad = (k as f64) * std::f64::consts::TAU / 8.0;
            let (d_k, _) = sim_life::taxis_assay_cohort_full_r2(
                orgs,
                cohort_tier,
                &cohort_idx,
                s_k,
                1.0,
                0.04,
                0.04,
                1.0,
                1.0,
                sim_life::TaxisTransferMode::CleanCadence4,
                true,
                true,
                heading_offset_rad,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_funded_target_slew,
                w.life.use_settled_interoception,
            );
            rot_vr_sum += d_k.v_ratio;
            rot_g_sum += d_k.taxis_gain;
            if d_k.taxis_gain < rot_min_g {
                rot_min_g = d_k.taxis_gain;
            }
            if d_k.taxis_gain > rot_max_g {
                rot_max_g = d_k.taxis_gain;
            }
            if d_k.taxis_gain > 0.0 {
                rot_pos += 1;
            }
        }
        let rotations_8 = json!({
            "mean_v_ratio": rot_vr_sum / 8.0,
            "mean_gain": rot_g_sum / 8.0,
            "min_gain": if rot_min_g.is_finite() { rot_min_g } else { 0.0 },
            "max_gain": if rot_max_g.is_finite() { rot_max_g } else { 0.0 },
            "pos_count": rot_pos,
        });

        let mut rot_rc_vr_sum = 0.0f64;
        let mut rot_rc_g_sum = 0.0f64;
        let mut rot_rc_min_g = f64::INFINITY;
        let mut rot_rc_max_g = f64::NEG_INFINITY;
        let mut rot_rc_pos = 0usize;
        for k in 0..8usize {
            let s_k = w.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let heading_offset_rad = (k as f64) * std::f64::consts::TAU / 8.0;
            let (d_k, _) = sim_life::taxis_assay_cohort_full_r2(
                orgs,
                cohort_tier,
                &cohort_idx,
                s_k,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                sim_life::TaxisTransferMode::GenomeResetCadence4,
                true,
                true,
                heading_offset_rad,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_funded_target_slew,
                w.life.use_settled_interoception,
            );
            rot_rc_vr_sum += d_k.v_ratio;
            rot_rc_g_sum += d_k.taxis_gain;
            if d_k.taxis_gain < rot_rc_min_g {
                rot_rc_min_g = d_k.taxis_gain;
            }
            if d_k.taxis_gain > rot_rc_max_g {
                rot_rc_max_g = d_k.taxis_gain;
            }
            if d_k.taxis_gain > 0.0 {
                rot_rc_pos += 1;
            }
        }
        let rotations_8_reset_cad4 = json!({
            "mean_v_ratio": rot_rc_vr_sum / 8.0,
            "mean_gain": rot_rc_g_sum / 8.0,
            "min_gain": if rot_rc_min_g.is_finite() { rot_rc_min_g } else { 0.0 },
            "max_gain": if rot_rc_max_g.is_finite() { rot_rc_max_g } else { 0.0 },
            "pos_count": rot_rc_pos,
        });

        let run_pm = |pred_eta: f64, policy_eta: f64| -> Value {
            let (d, _) = sim_life::taxis_assay_cohort_full_r2(
                orgs,
                cohort_tier,
                &cohort_idx,
                w.seed,
                1.0,
                pred_eta,
                policy_eta,
                1.0,
                1.0,
                sim_life::TaxisTransferMode::CleanCadence4,
                true,
                true,
                0.0,
                w.life.use_prepaid_stroke_escrow,
                w.life.disable_fixed_rollout_candidates,
                w.life.use_funded_target_slew,
                w.life.use_settled_interoception,
            );
            json!({
                "v_ratio": d.v_ratio,
                "taxis_gain": d.taxis_gain,
            })
        };
        let pred_motor_2x2 = json!({
            "p00_m00": run_pm(0.0, 0.0),
            "p04_m00": run_pm(0.04, 0.0),
            "p00_m04": run_pm(0.0, 0.04),
            "p04_m04": run_pm(0.04, 0.04),
        });

        let (reset_d, _) = sim_life::taxis_assay_cohort_full_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::GenomeReset,
            true,
            true,
            0.0,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        let reset_heritable = json!({
            "v_ratio": reset_d.v_ratio,
            "taxis_gain": reset_d.taxis_gain,
        });
        let (reset_cad4_d, _) = sim_life::taxis_assay_cohort_full_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::GenomeResetCadence4,
            true,
            true,
            0.0,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        let reset_heritable_cad4 = json!({
            "v_ratio": reset_cad4_d.v_ratio,
            "taxis_gain": reset_cad4_d.taxis_gain,
        });
        let (flat_d, _) = sim_life::taxis_assay_cohort_full_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            0.0,
            0.04,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
            true,
            true,
            0.0,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );

        let mut obj = serde_json::Map::new();
        obj.insert("tick".to_string(), json!(w.tick));
        obj.insert("zero_drift".to_string(), json!(zero_drift));
        obj.insert("mutation_rate".to_string(), json!(w.life.mutation_rate));
        obj.insert("intralocus_recomb".to_string(), json!(w.life.enable_intralocus_recomb));
        obj.insert("pop".to_string(), json!(orgs.len()));
        obj.insert("auto".to_string(), json!(metrics.autotroph_count));
        obj.insert("hetero".to_string(), json!(metrics.heterotroph_count));
        obj.insert("clades".to_string(), json!(metrics.isolated_clades));
        obj.insert("modal_sway".to_string(), json!(modal_sway));
        obj.insert("predation_deaths".to_string(), json!(w.life.predation_deaths));
        obj.insert("pred_funnel".to_string(), pred_funnel_json(&w.life));
        obj.insert("regeneration_events".to_string(), json!(w.life.regeneration_events));
        obj.insert("land_colonization_events".to_string(), json!(w.life.land_colonization_events));
        obj.insert("live_land".to_string(), json!(live_land));
        obj.insert("cap_denied_births".to_string(), json!(w.life.cap_denied_births));
        obj.insert("spore_cap_denied".to_string(), json!(w.life.spore_cap_denied));
        obj.insert("max_active_speed_ms".to_string(), json!(max_active_speed_ms));
        obj.insert("motile_ge08".to_string(), json!(motile_ge08));
        obj.insert("neural_gt01".to_string(), json!(neural_gt01));
        obj.insert("neural_gt05".to_string(), json!(neural_gt05));
        obj.insert("cohort_func_hetero_count".to_string(), json!(cohort_func_hetero_count));
        obj.insert("cohort_nonzero_turn_count".to_string(), json!(cohort_nonzero_turn_count));
        obj.insert("canonical_gate2a".to_string(), canonical_gate2a);
        obj.insert("rotations_8".to_string(), rotations_8);
        obj.insert("rotations_8_reset_cad4".to_string(), rotations_8_reset_cad4);
        obj.insert("pred_motor_2x2".to_string(), pred_motor_2x2);
        obj.insert("reset_heritable".to_string(), reset_heritable);
        obj.insert("reset_heritable_cad4".to_string(), reset_heritable_cad4);
        obj.insert("flat_field_gain".to_string(), json!(flat_d.taxis_gain));
        obj.insert("obs".to_string(), obs(w));
        obj.insert("living_biomass".to_string(), json!(living_biomass));
        obj.insert("spore_biomass".to_string(), json!(spore_biomass));
        obj.insert("bed_detritus_total".to_string(), json!(bed_detritus_total));
        obj.insert("cell_labile_total".to_string(), json!(cell_labile_total));
        obj.insert("buried_detritus_total".to_string(), json!(buried_detritus_total));
        obj.insert("birth_placement_denied".to_string(), json!(w.life.birth_placement_denied));
        obj.insert("senescence_deaths".to_string(), json!(cum_senescence_deaths));
        obj.insert("mean_nodes".to_string(), json!(mean_nodes));
        obj.insert("lipid_floater_n".to_string(), json!(lipid_floater_n));
        obj.insert(
            "shallow_lipid_floater_n".to_string(),
            json!(shallow_lipid_floater_n),
        );
        obj.insert("viral_live_prevalence".to_string(), json!(viral_prev.live_prevalence));
        obj.insert("viral_extant_strains".to_string(), json!(viral_extant_strains));
        obj.insert("viral_cap_refusals".to_string(), json!(viral_cap_refusals));
        obj.insert(
            "viral_excision_cap_refusals".to_string(),
            json!(viral_excision_cap_refusals),
        );
        obj.insert(
            "viral_mutation_cap_refusals".to_string(),
            json!(viral_mutation_cap_refusals),
        );
        obj.insert("emergent_floater_n".to_string(), json!(emergent_floater_n));
        obj.insert(
            "surface_bin0_photon_share".to_string(),
            json!(surface_bin0_photon_share),
        );
        obj.insert(
            "last_l1_photon_tick".to_string(),
            json!(last_l1_photon_tick),
        );
        obj.insert(
            "motile_ge08_neural_gt002_n".to_string(),
            json!(motile_ge08_neural_gt002_n),
        );
        obj.insert(
            "p1_interface_mix".to_string(),
            json!(!w.life.disable_p1_interface_mix),
        );
        obj.insert(
            "p2_spatial_eps".to_string(),
            json!(w.life.effective_p2_spatial_eps()),
        );
        obj.insert(
            "p3_mass_action_bed".to_string(),
            json!(!w.life.disable_p3_mass_action_bed),
        );
        obj.insert(
            "disable_optical_relief".to_string(),
            json!(w.life.disable_optical_relief),
        );
        obj.insert(
            "use_projected_area_optical".to_string(),
            json!(w.life.use_projected_area_optical),
        );
        obj.insert(
            "enable_f2_same_layer_par".to_string(),
            json!(w.life.enable_f2_same_layer_par),
        );
        obj.insert(
            "use_swept_contact_predation".to_string(),
            json!(w.life.use_swept_contact_predation),
        );
        obj.insert(
            "use_non_interpenetrating_birth".to_string(),
            json!(w.life.use_non_interpenetrating_birth),
        );
        obj.insert(
            "use_age_expenditure_senescence".to_string(),
            json!(w.life.use_age_expenditure_senescence),
        );
        obj.insert(
            "use_stock_dependent_sediment".to_string(),
            json!(w.life.use_stock_dependent_sediment),
        );
        obj.insert("mut_stats".to_string(), mut_stats_json(&w.life.mut_stats));
        obj.insert("window_death_causes".to_string(), json!(window_deaths));
        obj.insert(
            "substep_clamp_count".to_string(),
            json!(w.life.total_substep_clamp_count),
        );
        obj.insert(
            "substep_nonfinite_recoveries".to_string(),
            json!(w.life.total_substep_nonfinite_recoveries),
        );
        Ok(Value::Object(obj))
    };

    let observed_family_initial = if !obs_id_set.is_empty() {
        let mut init_active = Vec::new();
        let mut init_dormant = Vec::new();
        let mut init_details = Vec::new();
        let env_buf = w.env_buf();
        for o in &w.life.organisms {
            if o.biomass > 0 && obs_id_set.contains(&o.id) {
                init_active.push(o.id);
                let c = o.cell % CELLS;
                let env_opt = env_buf.get(c).copied();
                init_details.push(json!({
                    "id": o.id,
                    "state": "active",
                    "cell": c,
                    "nodes": o.nodes,
                    "biomass": o.biomass,
                    "senescence_load_ppm": o.senescence_load_ppm(),
                    "cell_labile": w.life.labile_detritus(c),
                    "cell_pom": w.life.cell_pom().get(c).copied().unwrap_or(0),
                    "cell_surface_par": env_opt.map(|e| e.par),
                    "local_h2s_norm": env_opt.map(|e| e.local_h2s_norm),
                }));
            }
        }
        for sp in &w.life.spores {
            if obs_id_set.contains(&sp.id) {
                init_dormant.push(sp.id);
                let c = sp.cell % CELLS;
                let env_opt = env_buf.get(c).copied();
                init_details.push(json!({
                    "id": sp.id,
                    "state": "dormant",
                    "cell": c,
                    "biomass": sp.biomass,
                    "encyst_tick": sp.encyst_tick,
                    "senescence_load_ppm": sp.senescence_load_ppm,
                    "cell_labile": w.life.labile_detritus(c),
                    "cell_pom": w.life.cell_pom().get(c).copied().unwrap_or(0),
                    "cell_surface_par": env_opt.map(|e| e.par),
                    "local_h2s_norm": env_opt.map(|e| e.local_h2s_norm),
                    "temp_k": env_opt.map(|env| if env.is_vent { env.vent_temp_k } else { env.temperature_k }),
                }));
            }
        }
        init_active.sort_unstable();
        init_dormant.sort_unstable();
        let init_missing: Vec<u64> = obs_id_set
            .iter()
            .copied()
            .filter(|id| !init_active.contains(id) && !init_dormant.contains(id))
            .collect();
        Some(json!({
            "ids": obs_id_set.iter().copied().collect::<Vec<u64>>(),
            "initial_active_ids": init_active,
            "initial_dormant_ids": init_dormant,
            "initial_missing_ids": init_missing,
            "initial_members": init_details,
        }))
    } else {
        None
    };
    let mut observed_family = if !obs_id_set.is_empty() {
        Some(CausalCohortAccum::new(&w, obs_id_set.clone()))
    } else {
        None
    };

    let (assay_tier0, assay_founders, swimmer_founders) = if causal_fork {
        let orgs0 = &w.life.organisms;
        let (tier0, idx0) = sim_life::select_taxis_cohort_indices(orgs0);
        let assay_f: BTreeSet<u64> = idx0
            .iter()
            .filter_map(|&i| orgs0.get(i).filter(|o| o.biomass > 0).map(|o| o.id))
            .collect();
        let swimmer_f: BTreeSet<u64> = orgs0
            .iter()
            .filter(|o| o.biomass > 0 && o.active_speed_ms > 0.002)
            .map(|o| o.id)
            .collect();
        (tier0, assay_f, swimmer_f)
    } else {
        (0usize, BTreeSet::new(), BTreeSet::new())
    };
    let mut causal_assay = if causal_fork {
        Some(CausalCohortAccum::new(&w, assay_founders))
    } else {
        None
    };
    let mut causal_swimmer = if causal_fork {
        Some(CausalCohortAccum::new(&w, swimmer_founders))
    } else {
        None
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let (
        samples,
        cum_senescence_deaths,
        world_paid_strokes_total,
        world_paid_stroke_uj_total,
        hazards,
        world_diag,
        causal_fork_trace,
        matched_1step_probes,
        intermediate_hashes,
        observed_family_trace,
        observed_family_assays,
        causal_assay,
        causal_swimmer,
        observed_family,
    ) = pool.install(
        || -> Result<(
            Vec<Value>,
            u64,
            u64,
            i64,
            NodeBucketHazardObserver,
            WorldDiagObserver,
            Vec<Value>,
            Vec<Value>,
            BTreeMap<String, String>,
            Vec<Value>,
            Vec<Value>,
            Option<CausalCohortAccum>,
            Option<CausalCohortAccum>,
            Option<CausalCohortAccum>,
        )> {
            let mut samples = Vec::new();
            let mut window_deaths: BTreeMap<String, u64> = BTreeMap::new();
            let mut cum_senescence_deaths = 0u64;
            let mut world_paid_strokes_total = 0u64;
            let mut world_paid_stroke_uj_total = 0i64;
            let mut hazards = NodeBucketHazardObserver::default();
            let mut world_diag = WorldDiagObserver::default();
            let mut causal_trace = Vec::new();
            let mut matched_1step_probes = Vec::new();
            let mut intermediate_hashes: BTreeMap<String, String> = BTreeMap::new();
            let mut observed_family_trace = Vec::new();
            let mut observed_family_assays = Vec::new();
            let push_causal_snap = |trace: &mut Vec<Value>,
                                    offset: u64,
                                    w_cur: &World,
                                    strokes_tot: u64,
                                    uj_tot: i64,
                                    c_a: &Option<CausalCohortAccum>,
                                    c_s: &Option<CausalCohortAccum>| {
                if let (Some(ca), Some(cs)) = (c_a.as_ref(), c_s.as_ref()) {
                    trace.push(json!({
                        "offset": offset,
                        "tick": w_cur.tick,
                        "zero_drift": w_cur.ledger.totals() == w_cur.initial,
                        "pop": w_cur.life.organisms.len(),
                        "world_paid_strokes_total": strokes_tot,
                        "world_paid_stroke_uj_total": uj_tot,
                        "assay": ca.snapshot_json(w_cur, Some(assay_tier0)),
                        "swimmer": cs.snapshot_json(w_cur, None),
                    }));
                }
            };
            let push_obs_snap = |trace: &mut Vec<Value>,
                                 offset: u64,
                                 w_cur: &World,
                                 obs_acc: &Option<CausalCohortAccum>| {
                if let Some(oa) = obs_acc.as_ref() {
                    trace.push(json!({
                        "offset": offset,
                        "tick": w_cur.tick,
                        "zero_drift": w_cur.ledger.totals() == w_cur.initial,
                        "pop": w_cur.life.organisms.len(),
                        "family": oa.snapshot_json(w_cur, None),
                    }));
                }
            };
            samples.push(sample_state(&w, &window_deaths, cum_senescence_deaths)?);
            if causal_fork {
                push_causal_snap(
                    &mut causal_trace,
                    0,
                    &w,
                    world_paid_strokes_total,
                    world_paid_stroke_uj_total,
                    &causal_assay,
                    &causal_swimmer,
                );
            }
            if let Some(obs) = observed_family.as_ref() {
                push_obs_snap(&mut observed_family_trace, 0, &w, &observed_family);
                observed_family_assays.push(assay_fixed_family(&w, obs));
            }
            const CAUSAL_OFFSETS: [u64; 10] = [1, 8, 256, 1024, 2048, 4096, 6144, 8192, 12288, 16384];
            const HASH_OFFSETS: [u64; 3] = [4096, 8192, 12288];
            const PROBE_OFFSETS: [u64; 4] = [0, 8, 256, 1024];
            for step_idx in 1..=extra_ticks {
                if causal_fork && PROBE_OFFSETS.contains(&(step_idx - 1)) {
                    let active_ref = if eff_focal_cohort == "assay" {
                        causal_assay.as_ref()
                    } else {
                        causal_swimmer.as_ref()
                    };
                    if let Some(af) = active_ref {
                        matched_1step_probes.push(run_1step_matched_probe(
                            &w,
                            step_idx - 1,
                            af,
                        )?);
                    }
                }
                match eff_actuator_mode {
                    FocalActuatorMode::AllOn => {
                        w.life.disable_actuator_strokes_diag = false;
                        if !matches!(w.life.actuator_mask_diag, sim_life::ActuatorMaskDiag::AllOn) {
                            w.life.actuator_mask_diag = sim_life::ActuatorMaskDiag::AllOn;
                        }
                    }
                    FocalActuatorMode::AllOff => {
                        w.life.disable_actuator_strokes_diag = true;
                        if !matches!(w.life.actuator_mask_diag, sim_life::ActuatorMaskDiag::AllOff) {
                            w.life.actuator_mask_diag = sim_life::ActuatorMaskDiag::AllOff;
                        }
                    }
                    FocalActuatorMode::FocalOff => {
                        w.life.disable_actuator_strokes_diag = false;
                        let active_mut = if eff_focal_cohort == "assay" {
                            causal_assay.as_mut()
                        } else {
                            causal_swimmer.as_mut()
                        };
                        if let Some(af) = active_mut {
                            if let Some(ids) = af.take_clean_sorted_ids_if_dirty() {
                                w.life.actuator_mask_diag =
                                    sim_life::ActuatorMaskDiag::SuppressListed(ids);
                            }
                        }
                    }
                    FocalActuatorMode::BackgroundOff => {
                        w.life.disable_actuator_strokes_diag = false;
                        let active_mut = if eff_focal_cohort == "assay" {
                            causal_assay.as_mut()
                        } else {
                            causal_swimmer.as_mut()
                        };
                        if let Some(af) = active_mut {
                            if let Some(ids) = af.take_clean_sorted_ids_if_dirty() {
                                w.life.actuator_mask_diag =
                                    sim_life::ActuatorMaskDiag::AllowOnlyListed(ids);
                            }
                        }
                    }
                }
                hazards.observe_pre_step(&w);
                world_diag.observe_pre_step(&w);
                if let Some(ca) = causal_assay.as_mut() {
                    ca.observe_pre_step(&w);
                }
                if let Some(cs) = causal_swimmer.as_mut() {
                    cs.observe_pre_step(&w);
                }
                if let Some(obs) = observed_family.as_mut() {
                    obs.observe_pre_step(&w);
                }
                sim(w.step())?;
                hazards.observe_post_step(&w);
                let active_post_ref = if eff_focal_cohort == "assay" {
                    causal_assay.as_ref()
                } else {
                    causal_swimmer.as_ref()
                };
                world_diag.observe_post_step(&w, active_post_ref);
                for ev in &w.life.last_step_paid_strokes {
                    if ev.paid_uj > 0 {
                        world_paid_strokes_total += 1;
                        world_paid_stroke_uj_total += ev.paid_uj;
                    }
                }
                if let Some(ca) = causal_assay.as_mut() {
                    ca.observe_post_step(&w);
                }
                if let Some(cs) = causal_swimmer.as_mut() {
                    cs.observe_post_step(&w);
                }
                if let Some(obs) = observed_family.as_mut() {
                    obs.observe_post_step(&w);
                }
                for d in &w.last_step_deaths {
                    if matches!(d.cause, protocol::DeathCause::Senescence) {
                        cum_senescence_deaths += 1;
                    }
                    *window_deaths.entry(format!("{:?}", d.cause)).or_insert(0) += 1;
                }
                let at_causal_offset = CAUSAL_OFFSETS.contains(&step_idx) || step_idx == extra_ticks;
                let at_sample_offset = step_idx % sample_every == 0 || step_idx == extra_ticks;
                if causal_fork && at_causal_offset {
                    push_causal_snap(
                        &mut causal_trace,
                        step_idx,
                        &w,
                        world_paid_strokes_total,
                        world_paid_stroke_uj_total,
                        &causal_assay,
                        &causal_swimmer,
                    );
                }
                if observed_family.is_some() && (at_causal_offset || at_sample_offset) {
                    push_obs_snap(&mut observed_family_trace, step_idx, &w, &observed_family);
                }
                if HASH_OFFSETS.contains(&step_idx) && step_idx < extra_ticks {
                    let h_mid = clean_world_hash(&mut w, prev_stroke_tel, prev_eco_ledger)?;
                    intermediate_hashes.insert(step_idx.to_string(), h_mid);
                }
                if step_idx == 4096 {
                    if let Some(mid_path) = save_mid_ckpt {
                        let _ = save_clean_ckpt(&mut w, mid_path, prev_stroke_tel, prev_eco_ledger)?;
                    }
                }
                if let Some(ckpt_path) = save_ckpt_map.get(&step_idx) {
                    let _ = save_clean_ckpt(&mut w, ckpt_path, prev_stroke_tel, prev_eco_ledger)?;
                }
                if at_sample_offset {
                    samples.push(sample_state(&w, &window_deaths, cum_senescence_deaths)?);
                    window_deaths.clear();
                    if let Some(obs) = observed_family.as_ref() {
                        observed_family_assays.push(assay_fixed_family(&w, obs));
                    }
                }
            }
            sim(w.audit())?;
            Ok((
                samples,
                cum_senescence_deaths,
                world_paid_strokes_total,
                world_paid_stroke_uj_total,
                hazards,
                world_diag,
                causal_trace,
                matched_1step_probes,
                intermediate_hashes,
                observed_family_trace,
                observed_family_assays,
                causal_assay,
                causal_swimmer,
                observed_family,
            ))
        },
    )?;

    w.life.track_stroke_telemetry = prev_stroke_tel;
    w.life.track_ecology_ledger = prev_eco_ledger;
    w.life.disable_actuator_strokes_diag = false;
    w.life.actuator_mask_diag = sim_life::ActuatorMaskDiag::AllOn;
    let end_blake3_hash = sim(w.hash())?;
    let end_substep_clamp_count = w.life.total_substep_clamp_count;
    let end_substep_nonfinite_recoveries = w.life.total_substep_nonfinite_recoveries;

    if let Some(save_path) = save_ckpt {
        if let Some(parent) = save_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let (_hash, bytes) = pack(&w)?;
        fs::write(save_path, bytes)?;
    }

    let mut out_obj = serde_json::Map::new();
    out_obj.insert("seed".to_string(), json!(w.seed));
    out_obj.insert("start_tick".to_string(), json!(start_tick));
    out_obj.insert("end_tick".to_string(), json!(end_tick));
    out_obj.insert("start_blake3_hash".to_string(), json!(start_blake3_hash));
    out_obj.insert("end_blake3_hash".to_string(), json!(end_blake3_hash));
    out_obj.insert("effective_disable_actuators".to_string(), json!(eff_disable_actuators));
    out_obj.insert(
        "effective_actuator_mode".to_string(),
        json!(eff_actuator_mode.as_str()),
    );
    out_obj.insert(
        "effective_focal_cohort".to_string(),
        json!(eff_focal_cohort),
    );
    out_obj.insert("world_paid_strokes_total".to_string(), json!(world_paid_strokes_total));
    out_obj.insert("world_paid_stroke_uj_total".to_string(), json!(world_paid_stroke_uj_total));
    out_obj.insert("mutation_rate".to_string(), json!(w.life.mutation_rate));
    out_obj.insert(
        "effective_enable_intralocus_recomb".to_string(),
        json!(w.life.enable_intralocus_recomb),
    );
    out_obj.insert(
        "effective_disable_p1".to_string(),
        json!(w.life.disable_p1_interface_mix),
    );
    out_obj.insert(
        "effective_p2_eps".to_string(),
        json!(w.life.effective_p2_spatial_eps()),
    );
    out_obj.insert(
        "effective_disable_p3".to_string(),
        json!(w.life.disable_p3_mass_action_bed),
    );
    out_obj.insert(
        "intralocus_recomb".to_string(),
        json!(w.life.enable_intralocus_recomb),
    );
    out_obj.insert(
        "p1_interface_mix".to_string(),
        json!(!w.life.disable_p1_interface_mix),
    );
    out_obj.insert(
        "p2_spatial_eps".to_string(),
        json!(w.life.effective_p2_spatial_eps()),
    );
    out_obj.insert(
        "p3_mass_action_bed".to_string(),
        json!(!w.life.disable_p3_mass_action_bed),
    );
    out_obj.insert(
        "disable_optical_relief".to_string(),
        json!(w.life.disable_optical_relief),
    );
    out_obj.insert(
        "use_projected_area_optical".to_string(),
        json!(w.life.use_projected_area_optical),
    );
    out_obj.insert(
        "enable_f2_same_layer_par".to_string(),
        json!(w.life.enable_f2_same_layer_par),
    );
    out_obj.insert(
        "use_swept_contact_predation".to_string(),
        json!(w.life.use_swept_contact_predation),
    );
    let cell_pom_final: i64 = w.life.cell_pom().iter().sum();
    let cell_det_final: i64 = w.life.cell_detritus().iter().sum();
    let bed_detritus_final = (cell_det_final - cell_pom_final).max(0);
    let cell_labile_final: i64 = w.life.cell_labile().iter().sum();
    let buried_detritus_final = (bed_detritus_final - cell_labile_final).max(0);
    out_obj.insert(
        "use_non_interpenetrating_birth".to_string(),
        json!(w.life.use_non_interpenetrating_birth),
    );
    out_obj.insert(
        "use_age_expenditure_senescence".to_string(),
        json!(w.life.use_age_expenditure_senescence),
    );
    out_obj.insert(
        "use_stock_dependent_sediment".to_string(),
        json!(w.life.use_stock_dependent_sediment),
    );
    out_obj.insert(
        "use_unified_feeding_kernel".to_string(),
        json!(w.life.use_unified_feeding_kernel),
    );
    out_obj.insert(
        "use_energetic_germination".to_string(),
        json!(w.life.use_energetic_germination),
    );
    out_obj.insert(
        "use_prepaid_stroke_escrow".to_string(),
        json!(w.life.use_prepaid_stroke_escrow),
    );
    out_obj.insert("cell_labile_total".to_string(), json!(cell_labile_final));
    out_obj.insert("buried_detritus_total".to_string(), json!(buried_detritus_final));
    out_obj.insert("birth_placement_denied".to_string(), json!(w.life.birth_placement_denied));
    out_obj.insert("senescence_deaths".to_string(), json!(cum_senescence_deaths));
    out_obj.insert("node_bucket_hazards".to_string(), hazards.to_json());
    out_obj.insert("stage_c1c_world_diag".to_string(), world_diag.to_json(&w));
    out_obj.insert("intermediate_hashes".to_string(), json!(intermediate_hashes));
    out_obj.insert(
        "start_substep_clamp_count".to_string(),
        json!(start_substep_clamp_count),
    );
    out_obj.insert(
        "end_substep_clamp_count".to_string(),
        json!(end_substep_clamp_count),
    );
    out_obj.insert(
        "delta_substep_clamp_count".to_string(),
        json!(end_substep_clamp_count.saturating_sub(start_substep_clamp_count)),
    );
    out_obj.insert(
        "start_substep_nonfinite_recoveries".to_string(),
        json!(start_substep_nonfinite_recoveries),
    );
    out_obj.insert(
        "end_substep_nonfinite_recoveries".to_string(),
        json!(end_substep_nonfinite_recoveries),
    );
    out_obj.insert(
        "delta_substep_nonfinite_recoveries".to_string(),
        json!(end_substep_nonfinite_recoveries.saturating_sub(start_substep_nonfinite_recoveries)),
    );
    if causal_fork {
        out_obj.insert("causal_fork_trace".to_string(), json!(causal_fork_trace));
        out_obj.insert("matched_1step_probes".to_string(), json!(matched_1step_probes));
        let active_focal_final = if eff_focal_cohort == "assay" {
            causal_assay.as_ref()
        } else {
            causal_swimmer.as_ref()
        };
        if let Some(af) = active_focal_final {
            out_obj.insert("focal_wake_ledger".to_string(), af.wake_ledger.to_json());
        }
    }
    if let Some(obs_init) = observed_family_initial {
        out_obj.insert("observed_family_initial".to_string(), obs_init);
        out_obj.insert("observed_family_trace".to_string(), json!(observed_family_trace));
        if let Some(obs_acc) = observed_family.as_ref() {
            out_obj.insert(
                "observed_family_wake_ledger".to_string(),
                obs_acc.wake_ledger.to_json(),
            );
        }
        out_obj.insert("observed_family_assays".to_string(), json!(observed_family_assays));
    }
    out_obj.insert("mut_stats".to_string(), mut_stats_json(&w.life.mut_stats));
    out_obj.insert(
        "use_settled_interoception".to_string(),
        json!(w.life.use_settled_interoception),
    );
    out_obj.insert(
        "disable_sh_linear_slip".to_string(),
        json!(w.life.disable_sh_linear_slip()),
    );
    if w.life.water_renewal_on() {
        out_obj.insert("use_water_renewal".to_string(), json!(true));
    }
    out_obj.insert(
        "use_physical_modal_admission".to_string(),
        json!(w.life.use_physical_modal_admission),
    );
    out_obj.insert(
        "disable_fixed_rollout_candidates".to_string(),
        json!(w.life.disable_fixed_rollout_candidates),
    );
    out_obj.insert(
        "use_funded_target_slew".to_string(),
        json!(w.life.use_funded_target_slew),
    );
    out_obj.insert(
        "arena_capacity_audit".to_string(),
        arena_capacity_audit(&w),
    );
    out_obj.insert("r2_audit".to_string(), r2_world_audit_json(&w));
    out_obj.insert("samples".to_string(), json!(samples));
    let out = Value::Object(out_obj);
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn run_forensics_64k(
    ckpt: &Path,
    out_target: &Path,
    save_64k_ckpt: Option<&Path>,
    mutation_rate: f64,
    p2_eps: f64,
    disable_p1: bool,
    disable_p3: bool,
    enable_intralocus_recomb: bool,
) -> Result<()> {
    use std::collections::BTreeSet;

    const START_SAMPLE_TICK: u64 = 56_384;
    const PEAK_TICK: u64 = 64_576;
    const FORK_END_TICK: u64 = 72_768;
    const END_SAMPLE_TICK: u64 = 80_960;
    const SAMPLE_STEP: u64 = 256;

    let raw_bytes = fs::read(ckpt).with_context(|| format!("read {}", ckpt.display()))?;
    let unpacked = unpack_with_provenance(&raw_bytes)?;
    let mut w = unpacked.world;
    w.life.enable_intralocus_recomb = enable_intralocus_recomb;
    w.life.disable_p1_interface_mix = disable_p1;
    w.life.set_p2_spatial_eps(p2_eps);
    w.life.disable_p3_mass_action_bed = disable_p3;
    w.life.mutation_rate = mutation_rate;
    sim(w.audit())?;
    let init_drift = drift(&w);
    ensure!(
        init_drift.iter().all(|x| x == "0"),
        "initial checkpoint has non-zero drift: {:?}",
        init_drift
    );
    ensure!(
        w.tick <= START_SAMPLE_TICK,
        "forensics-64k expects ckpt tick <= {START_SAMPLE_TICK}, got {}",
        w.tick
    );

    let sample_point = |w: &World,
                        wd: &BTreeMap<String, u64>,
                        wb: u64,
                        we: u64,
                        ww: u64|
     -> Result<Value> {
        let zero_drift = w.ledger.totals() == w.initial;
        ensure!(zero_drift, "conservation drift at tick {}: {:?}", w.tick, drift(w));
        let orgs = &w.life.organisms;
        let sea_now = w.geo.sea_level_m(w.tick);
        let living_biomass: i64 = orgs.iter().map(|o| o.biomass).sum();
        let spore_biomass: i64 = w.life.spores.iter().map(|s| s.biomass).sum();
        let mean_temp_k = w.geo.temperature_k();
        let cold_bands_lt_274k = w.geo.temps.iter().filter(|&&t| t < 274.0).count();
        let viral_prev = w.live_viral_prevalence();
        let viral_extant_strains = w.patho.extant_viral_strain_count();
        let emergent_floater_n = orgs
            .iter()
            .filter(|o| {
                if o.land.is_some() || o.biomass <= 0 {
                    return false;
                }
                let elev = w.geo.elevation_m(o.cell % CELLS, w.tick);
                sea_now.is_finite()
                    && elev.is_finite()
                    && elev < sea_now
                    && !sim_life::organism_is_fully_submerged(o, sea_now)
            })
            .count();
        let motile_ge08 = orgs
            .iter()
            .filter(|o| o.nodes >= 3 && o.expr.muscle >= 0.08 && !o.sessile_anchored)
            .count();
        let neural_gt05 = orgs.iter().filter(|o| o.expr.neural > 0.05).count();
        let (cohort_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(orgs);
        let cohort_func_hetero_count = cohort_idx
            .iter()
            .filter_map(|&i| orgs.get(i))
            .filter(|o| o.ingested > o.fixed)
            .count();
        let (canon_d, _) = sim_life::taxis_assay_cohort_opts_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            1.0,
            0.04,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanCadence4,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        let (rc4_d, _) = sim_life::taxis_assay_cohort_opts_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            1.0,
            0.0,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::GenomeResetCadence4,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        let (rleg_d, _) = sim_life::taxis_assay_cohort_opts_r2(
            orgs,
            cohort_tier,
            &cohort_idx,
            w.seed,
            1.0,
            0.0,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::GenomeReset,
            w.life.use_prepaid_stroke_escrow,
            w.life.disable_fixed_rollout_candidates,
            w.life.use_funded_target_slew,
            w.life.use_settled_interoception,
        );
        Ok(json!({
            "tick": w.tick,
            "zero_drift": zero_drift,
            "pop": orgs.len(),
            "spores": w.life.spores.len(),
            "living_biomass": living_biomass,
            "spore_biomass": spore_biomass,
            "mean_temp_k": mean_temp_k,
            "cold_bands_lt_274k": cold_bands_lt_274k,
            "viral_live_prevalence": viral_prev.live_prevalence,
            "viral_extant_strains": viral_extant_strains,
            "emergent_floater_n": emergent_floater_n,
            "motile_ge08": motile_ge08,
            "neural_gt05": neural_gt05,
            "cohort_tier": cohort_tier,
            "n_tested": canon_d.n_tested,
            "cohort_func_hetero_count": cohort_func_hetero_count,
            "cVR": canon_d.v_ratio,
            "cTG": canon_d.taxis_gain,
            "rVR_cad4": rc4_d.v_ratio,
            "rTG_cad4": rc4_d.taxis_gain,
            "rVR_legacy": rleg_d.v_ratio,
            "rTG_legacy": rleg_d.taxis_gain,
            "window_death_causes": wd,
            "births_in_window": wb,
            "encystments_in_window": we,
            "germinations_in_window": ww,
        }))
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;

    let mut trajectory = Vec::new();
    let mut peak_ablation = Value::Null;
    let mut peak_cohort_profiles: Vec<Value> = Vec::new();
    let mut w_at_peak: Option<World> = None;
    let mut cohort64_ids: BTreeSet<u64> = BTreeSet::new();
    let mut lineage_ids: BTreeSet<u64> = BTreeSet::new();
    let mut lineage_root: BTreeMap<u64, u64> = BTreeMap::new();
    let mut original_deaths: Vec<Value> = Vec::new();
    let mut descendant_deaths: Vec<Value> = Vec::new();
    let mut descendant_births: u64 = 0;
    let mut lineage_72k_snapshot = Value::Null;

    pool.install(|| -> Result<()> {
        while w.tick < START_SAMPLE_TICK {
            sim(w.step())?;
        }
        sim(w.audit())?;
        w.life.track_ecology_ledger = true;

        let mut prev_spore_ids: BTreeSet<u64> = w.life.spores.iter().map(|s| s.id).collect();
        let mut window_deaths: BTreeMap<String, u64> = BTreeMap::new();
        let mut window_births: u64 = 0;
        let mut window_encysts: u64 = 0;
        let mut window_wakes: u64 = 0;

        trajectory.push(sample_point(
            &w,
            &window_deaths,
            window_births,
            window_encysts,
            window_wakes,
        )?);

        while w.tick < END_SAMPLE_TICK {
            sim(w.step())?;
            for d in &w.last_step_deaths {
                *window_deaths.entry(format!("{:?}", d.cause)).or_insert(0) += 1;
            }
            window_births += w.life.last_step_births.len() as u64;

            let cur_spore_ids: BTreeSet<u64> = w.life.spores.iter().map(|s| s.id).collect();
            for sp in &w.life.spores {
                if sp.encyst_tick == w.tick && !prev_spore_ids.contains(&sp.id) {
                    window_encysts += 1;
                }
            }
            for o in &w.life.organisms {
                if prev_spore_ids.contains(&o.id) && !cur_spore_ids.contains(&o.id) {
                    window_wakes += 1;
                }
            }
            prev_spore_ids = cur_spore_ids;

            if w.tick > PEAK_TICK && w.tick <= FORK_END_TICK {
                for ev in &w.life.last_step_births {
                    let root_opt = lineage_root
                        .get(&ev.parent_a)
                        .copied()
                        .or_else(|| lineage_root.get(&ev.parent_b).copied());
                    if let Some(root_id) = root_opt {
                        lineage_ids.insert(ev.child_id);
                        lineage_root.insert(ev.child_id, root_id);
                        descendant_births += 1;
                    }
                }
                for d in &w.last_step_deaths {
                    if cohort64_ids.contains(&d.id) {
                        original_deaths.push(json!({
                            "tick": w.tick,
                            "id": d.id,
                            "cause": format!("{:?}", d.cause),
                            "biomass": d.biomass,
                        }));
                    } else if let Some(&root_id) = lineage_root.get(&d.id) {
                        descendant_deaths.push(json!({
                            "tick": w.tick,
                            "id": d.id,
                            "root_ancestor": root_id,
                            "cause": format!("{:?}", d.cause),
                            "biomass": d.biomass,
                        }));
                    }
                }
            }

            if w.tick % SAMPLE_STEP == 0 || w.tick == END_SAMPLE_TICK {
                trajectory.push(sample_point(
                    &w,
                    &window_deaths,
                    window_births,
                    window_encysts,
                    window_wakes,
                )?);
                window_deaths.clear();
                window_births = 0;
                window_encysts = 0;
                window_wakes = 0;
            }

            if w.tick == PEAK_TICK {
                sim(w.audit())?;
                if let Some(save_path) = save_64k_ckpt {
                    if let Some(parent) = save_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)?;
                        }
                    }
                    let (_h, bytes) = pack(&w)?;
                    fs::write(save_path, bytes)?;
                }
                let orgs = &w.life.organisms;
                peak_ablation = cohort_ablation_audit(
                    orgs,
                    w.seed,
                    w.life.use_prepaid_stroke_escrow,
                    w.life.disable_fixed_rollout_candidates,
                    w.life.use_funded_target_slew,
                    w.life.use_settled_interoception,
                );
                let (_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(orgs);
                for &idx in &cohort_idx {
                    if let Some(o) = orgs.get(idx) {
                        cohort64_ids.insert(o.id);
                        lineage_ids.insert(o.id);
                        lineage_root.insert(o.id, o.id);
                        let tp = sim_life::audit_organism_tissue_profile(o);
                        peak_cohort_profiles.push(json!({
                            "id": o.id,
                            "parent": o.parent,
                            "generation": o.generation,
                            "nodes": o.nodes,
                            "biomass": o.biomass,
                            "age_ticks": w.tick.saturating_sub(o.birth_tick),
                            "oxidized": o.oxidized,
                            "fermented": o.fermented,
                            "fixed": o.fixed,
                            "ingested": o.ingested,
                            "atp_uj": o.atp_uj,
                            "tissue_profile": tp,
                            "expr": {
                                "photo": o.expr.photo,
                                "chemo": o.expr.chemo,
                                "gut": o.expr.gut,
                                "muscle": o.expr.muscle,
                                "neural": o.expr.neural,
                                "lipid": o.expr.lipid,
                                "mineral": o.expr.mineral,
                                "vasc": o.expr.vasc,
                            },
                            "w_reflex": o.brain.w_reflex,
                            "w_act": o.brain.w_act,
                        }));
                    }
                }
                w_at_peak = Some(w.clone());
            }

            if w.tick == FORK_END_TICK {
                let orgs = &w.life.organisms;
                let (tier72, cidx72) = sim_life::select_taxis_cohort_indices(orgs);
                let cset72: BTreeSet<u64> = cidx72
                    .iter()
                    .filter_map(|&i| orgs.get(i).map(|o| o.id))
                    .collect();
                let orig_alive_orgs: Vec<u64> = orgs
                    .iter()
                    .filter(|o| cohort64_ids.contains(&o.id))
                    .map(|o| o.id)
                    .collect();
                let orig_alive_spores: Vec<u64> = w
                    .life
                    .spores
                    .iter()
                    .filter(|s| cohort64_ids.contains(&s.id))
                    .map(|s| s.id)
                    .collect();
                let mut desc_alive_orgs = 0usize;
                let mut desc_in_cohort72 = 0usize;
                let mut desc_excl_nodes_lt3 = 0usize;
                let mut desc_excl_anchored = 0usize;
                let mut desc_excl_muscle_lt008 = 0usize;
                let mut desc_excl_other_tier_or_cap = 0usize;
                for o in orgs {
                    if lineage_ids.contains(&o.id) {
                        desc_alive_orgs += 1;
                        if cset72.contains(&o.id) {
                            desc_in_cohort72 += 1;
                        } else if o.nodes < 3 {
                            desc_excl_nodes_lt3 += 1;
                        } else if o.sessile_anchored {
                            desc_excl_anchored += 1;
                        } else if o.expr.muscle < 0.08 {
                            desc_excl_muscle_lt008 += 1;
                        } else {
                            desc_excl_other_tier_or_cap += 1;
                        }
                    }
                }
                let desc_alive_spores = w
                    .life
                    .spores
                    .iter()
                    .filter(|s| lineage_ids.contains(&s.id))
                    .count();
                lineage_72k_snapshot = json!({
                    "cohort64_n": cohort64_ids.len(),
                    "orig_alive_orgs_n": orig_alive_orgs.len(),
                    "orig_alive_org_ids": orig_alive_orgs,
                    "orig_alive_spores_n": orig_alive_spores.len(),
                    "orig_deaths_in_64k_to_72k": original_deaths.len(),
                    "total_lineage_ids_created": lineage_ids.len(),
                    "descendant_births": descendant_births,
                    "descendant_deaths_n": descendant_deaths.len(),
                    "desc_alive_orgs_72k": desc_alive_orgs,
                    "desc_alive_spores_72k": desc_alive_spores,
                    "cohort72_tier": tier72,
                    "cohort72_len": cidx72.len(),
                    "desc_in_cohort72": desc_in_cohort72,
                    "desc_excluded_reasons": {
                        "nodes_lt3": desc_excl_nodes_lt3,
                        "sessile_anchored": desc_excl_anchored,
                        "muscle_lt008": desc_excl_muscle_lt008,
                        "other_tier_or_cap": desc_excl_other_tier_or_cap,
                    },
                });
            }
        }
        sim(w.audit())?;
        Ok(())
    })?;

    #[derive(Clone, Copy)]
    enum CausalForkMode {
        Normal,
        VirusFree,
        ClimateFrozen,
    }
    let w_peak = w_at_peak.context("missing snapshot at peak tick 64576")?;
    let run_fork = |mode: CausalForkMode| -> Result<Vec<Value>> {
        let mut wf = w_peak.clone();
        match mode {
            CausalForkMode::Normal => {}
            CausalForkMode::VirusFree => {
                sim(wf.patho.sequester_viruses_only(&mut wf.ledger))?;
            }
            CausalForkMode::ClimateFrozen => {}
        }
        let saved_temps = wf.geo.temps;
        let mut fork_samples = Vec::new();
        let mut f_wd: BTreeMap<String, u64> = BTreeMap::new();
        let mut f_wb: u64 = 0;
        let mut f_we: u64 = 0;
        let mut f_ww: u64 = 0;
        let mut prev_sp: BTreeSet<u64> = wf.life.spores.iter().map(|s| s.id).collect();
        pool.install(|| -> Result<()> {
            fork_samples.push(sample_point(&wf, &f_wd, f_wb, f_we, f_ww)?);
            while wf.tick < FORK_END_TICK {
                sim(wf.step())?;
                if matches!(mode, CausalForkMode::ClimateFrozen) && wf.geo.temps != saved_temps {
                    wf.geo.temps = saved_temps;
                    wf.geo.refresh_l2_now(wf.tick);
                }
                for d in &wf.last_step_deaths {
                    *f_wd.entry(format!("{:?}", d.cause)).or_insert(0) += 1;
                }
                f_wb += wf.life.last_step_births.len() as u64;
                let cur_sp: BTreeSet<u64> = wf.life.spores.iter().map(|s| s.id).collect();
                for sp in &wf.life.spores {
                    if sp.encyst_tick == wf.tick && !prev_sp.contains(&sp.id) {
                        f_we += 1;
                    }
                }
                for o in &wf.life.organisms {
                    if prev_sp.contains(&o.id) && !cur_sp.contains(&o.id) {
                        f_ww += 1;
                    }
                }
                prev_sp = cur_sp;
                if (wf.tick - PEAK_TICK) % 1024 == 0 || wf.tick == FORK_END_TICK {
                    fork_samples.push(sample_point(&wf, &f_wd, f_wb, f_we, f_ww)?);
                    f_wd.clear();
                    f_wb = 0;
                    f_we = 0;
                    f_ww = 0;
                }
            }
            sim(wf.audit())?;
            Ok(())
        })?;
        Ok(fork_samples)
    };

    let fork_normal = run_fork(CausalForkMode::Normal)?;
    let fork_virus_free = run_fork(CausalForkMode::VirusFree)?;
    let fork_climate_frozen = run_fork(CausalForkMode::ClimateFrozen)?;

    let out_doc = json!({
        "config": {
            "ckpt": ckpt.display().to_string(),
            "mutation_rate": mutation_rate,
            "p2_eps": p2_eps,
            "disable_p1": disable_p1,
            "disable_p3": disable_p3,
            "enable_intralocus_recomb": enable_intralocus_recomb,
            "start_sample_tick": START_SAMPLE_TICK,
            "peak_tick": PEAK_TICK,
            "fork_end_tick": FORK_END_TICK,
            "end_sample_tick": END_SAMPLE_TICK,
            "sample_every": SAMPLE_STEP,
        },
        "trajectory_256t": trajectory,
        "peak_64576": {
            "ablation_audit": peak_ablation,
            "cohort_profiles": peak_cohort_profiles,
        },
        "lineage_fate_64k_to_72k": {
            "summary": lineage_72k_snapshot,
            "original_cohort_deaths": original_deaths,
            "descendant_deaths": descendant_deaths,
        },
        "causal_forks_64k_to_72k": {
            "normal": fork_normal,
            "virus_free": fork_virus_free,
            "climate_frozen": fork_climate_frozen,
        },
    });

    let report_path = if out_target
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        out_target.to_path_buf()
    } else {
        out_target.join("forensics_64k.json")
    };
    if let Some(parent) = report_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&report_path, serde_json::to_vec_pretty(&out_doc)?)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "report": report_path.display().to_string(),
            "samples": out_doc["trajectory_256t"].as_array().map(|a| a.len()).unwrap_or(0),
            "lineage_summary": out_doc["lineage_fate_64k_to_72k"]["summary"],
            "forks_end": {
                "normal": fork_normal.last().cloned().unwrap_or(Value::Null),
                "virus_free": fork_virus_free.last().cloned().unwrap_or(Value::Null),
                "climate_frozen": fork_climate_frozen.last().cloned().unwrap_or(Value::Null),
            }
        }))?
    );
    Ok(())
}

fn mut_stats_json(m: &sim_life::MutationStats) -> Value {
    let births = m.births_checked.max(1) as f64;
    let props = m.proposals_mutated.max(1) as f64;
    let struct_cnt = m.locus_duplication + m.locus_pruning;
    json!({
        "births_checked": m.births_checked,
        "proposals_mutated": m.proposals_mutated,
        "genome_changed": m.genome_changed,
        "somatic_point": m.somatic_point,
        "neural_cis": m.neural_cis,
        "locus_duplication": m.locus_duplication,
        "locus_pruning": m.locus_pruning,
        "surface_motif": m.surface_motif,
        "other": m.other,
        "uv_mult_sum": m.uv_mult_sum,
        "mean_uv_mult": m.uv_mult_sum / births,
        "realized_proposal_rate": m.proposals_mutated as f64 / births,
        "realized_genome_changed_rate": m.genome_changed as f64 / births,
        "realized_structural_rate": struct_cnt as f64 / births,
        "realized_locus_duplication_rate": m.locus_duplication as f64 / births,
        "realized_neural_cis_rate": m.neural_cis as f64 / births,
        "duplication_fraction_of_proposals": m.locus_duplication as f64 / props,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BiteKinship {
    BiologicalParent,
    SameLineageNonParent,
    External,
    UnknownAncestry,
}

#[derive(Clone, Debug)]
struct LineageTracker {
    parent_map: BTreeMap<u64, (u64, u64)>,
    ancestry_roots: BTreeMap<u64, std::collections::BTreeSet<u64>>,
    cohort_ids: std::collections::BTreeSet<u64>,
    cohort_roots: std::collections::BTreeSet<u64>,
    cohort_descendants: std::collections::BTreeSet<u64>,
}

impl LineageTracker {
    fn trace_ancestors_iterative(
        start_id: u64,
        parent_map: &BTreeMap<u64, (u64, u64)>,
    ) -> std::collections::BTreeSet<u64> {
        let mut roots = std::collections::BTreeSet::new();
        let mut visited = std::collections::BTreeSet::new();
        let mut stack = vec![start_id];
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            match parent_map.get(&cur) {
                None => {
                    roots.insert(cur);
                }
                Some(&(0, 0)) => {
                    roots.insert(cur);
                }
                Some(&(pa, pb)) => {
                    for p in [pa, pb] {
                        if p != 0 && !visited.contains(&p) {
                            stack.push(p);
                        }
                    }
                }
            }
        }
        if roots.is_empty() {
            roots.insert(start_id);
        }
        roots
    }

    fn new(w0: &World, cohort_ids: &std::collections::BTreeSet<u64>) -> Self {
        let mut parent_map: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut merge_parents = |id: u64, pa: u64, pb: u64| {
            parent_map
                .entry(id)
                .and_modify(|(cur_a, cur_b)| {
                    if *cur_a == 0 {
                        if pa != 0 && pa != *cur_b {
                            *cur_a = pa;
                        } else if pb != 0 && pb != *cur_b {
                            *cur_a = pb;
                        }
                    }
                    if *cur_b == 0 {
                        if pb != 0 && pb != *cur_a {
                            *cur_b = pb;
                        } else if pa != 0 && pa != *cur_a {
                            *cur_b = pa;
                        }
                    }
                })
                .or_insert((pa, pb));
        };
        for o in &w0.life.organisms {
            merge_parents(o.id, o.parent, o.second_parent);
        }
        for s in &w0.life.spores {
            merge_parents(s.id, s.parent, s.second_parent);
        }
        for rec in &w0.life.lineage_log {
            merge_parents(rec.child_id, rec.parent_a, rec.parent_b);
        }
        let ids: Vec<u64> = parent_map.keys().copied().collect();
        let mut ancestry_roots = BTreeMap::new();
        for id in ids {
            let roots = Self::trace_ancestors_iterative(id, &parent_map);
            ancestry_roots.insert(id, roots);
        }
        let mut cohort_roots = std::collections::BTreeSet::new();
        for cid in cohort_ids {
            if let Some(rs) = ancestry_roots.get(cid) {
                cohort_roots.extend(rs.iter().copied());
            }
        }
        Self {
            parent_map,
            ancestry_roots,
            cohort_ids: cohort_ids.clone(),
            cohort_roots,
            cohort_descendants: std::collections::BTreeSet::new(),
        }
    }

    fn on_birth(&mut self, child_id: u64, parent_a: u64, parent_b: u64) -> bool {
        self.parent_map.insert(child_id, (parent_a, parent_b));
        if parent_a == 0 && parent_b == 0 {
            let mut roots = std::collections::BTreeSet::new();
            roots.insert(child_id);
            self.ancestry_roots.insert(child_id, roots);
            return false;
        }
        let mut roots = std::collections::BTreeSet::new();
        let mut all_parents_known = true;
        for p in [parent_a, parent_b] {
            if p == 0 {
                continue;
            }
            if let Some(pr) = self.ancestry_roots.get(&p) {
                roots.extend(pr.iter().copied());
            } else {
                all_parents_known = false;
            }
        }
        if all_parents_known && !roots.is_empty() {
            self.ancestry_roots.insert(child_id, roots);
        }
        let in_cohort = [parent_a, parent_b].iter().any(|&p| {
            p != 0 && (self.cohort_ids.contains(&p) || self.cohort_descendants.contains(&p))
        });
        if in_cohort && !self.cohort_ids.contains(&child_id) {
            self.cohort_descendants.insert(child_id);
            true
        } else {
            false
        }
    }

    fn observe_post_step_abiogenesis(&mut self, w: &World) {
        for o in &w.life.organisms {
            if o.parent == 0 && o.second_parent == 0 && !self.parent_map.contains_key(&o.id) {
                self.parent_map.insert(o.id, (0, 0));
                let mut roots = std::collections::BTreeSet::new();
                roots.insert(o.id);
                self.ancestry_roots.insert(o.id, roots);
            }
        }
    }

    #[inline]
    fn is_cohort_descendant(&self, id: u64) -> bool {
        self.cohort_descendants.contains(&id)
    }

    fn classify_bite(&self, attacker_id: u64, prey_id: u64) -> BiteKinship {
        if attacker_id != 0
            && self
                .parent_map
                .get(&prey_id)
                .is_some_and(|&(pa, pb)| attacker_id == pa || attacker_id == pb)
        {
            return BiteKinship::BiologicalParent;
        }
        match (
            self.ancestry_roots.get(&attacker_id),
            self.ancestry_roots.get(&prey_id),
        ) {
            (Some(att_roots), Some(prey_roots))
                if !att_roots.is_empty() && !prey_roots.is_empty() =>
            {
                if !att_roots.is_disjoint(prey_roots) {
                    BiteKinship::SameLineageNonParent
                } else {
                    BiteKinship::External
                }
            }
            _ => BiteKinship::UnknownAncestry,
        }
    }
}

fn run_forensics_2x2(ckpt: &Path, shared40: &Path, out_target: &Path) -> Result<()> {
    use std::collections::BTreeSet;

    const PEAK_TICK: u64 = 64_576;
    const FORK_END_TICK: u64 = 72_768;
    const BUCKET_NAMES: [&str; 4] = ["1", "2", "3..5", "6+"];

    #[derive(Clone, Default)]
    struct BiteStats {
        bites: u64,
        kills: u64,
        bite_umol: i64,
        assim_umol: i64,
        scraps_umol: i64,
        severed_umol: i64,
    }
    impl BiteStats {
        fn add(&mut self, ev: &sim_life::PredationBiteEvent) {
            self.bites += 1;
            if ev.lethal {
                self.kills += 1;
            }
            self.bite_umol += ev.bite_umol;
            self.assim_umol += ev.assim_umol;
            self.scraps_umol += ev.scraps_umol;
            self.severed_umol += ev.severed_umol;
        }
        fn to_json(&self) -> Value {
            json!({
                "bites": self.bites,
                "kills": self.kills,
                "bite_umol": self.bite_umol,
                "assim_umol": self.assim_umol,
                "scraps_umol": self.scraps_umol,
                "severed_umol": self.severed_umol,
            })
        }
    }

    let node_bucket_idx = |nodes: usize| -> usize {
        match nodes {
            0 | 1 => 0,
            2 => 1,
            3..=5 => 2,
            _ => 3,
        }
    };
    let quantiles_json = |vals: &[f64]| -> Value {
        if vals.is_empty() {
            return json!({ "count": 0 });
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let q = |p: f64| -> f64 {
            let idx = ((p * (s.len() - 1) as f64).round() as usize).min(s.len() - 1);
            s[idx]
        };
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        json!({
            "count": s.len(),
            "mean": mean,
            "min": s[0],
            "p10": q(0.10),
            "p50": q(0.50),
            "p90": q(0.90),
            "max": s[s.len() - 1],
        })
    };

    let raw_bytes = fs::read(ckpt).with_context(|| format!("read {}", ckpt.display()))?;
    let unpacked = unpack_with_provenance(&raw_bytes)?;
    let w0 = unpacked.world;
    ensure!(
        w0.tick == PEAK_TICK,
        "forensics2x2 expects ckpt at tick {PEAK_TICK}, got {}",
        w0.tick
    );
    sim(w0.audit())?;
    ensure!(
        w0.ledger.totals() == w0.initial,
        "initial ckpt non-zero drift: {:?}",
        drift(&w0)
    );

    let (_tier64, cohort_idx64) = sim_life::select_taxis_cohort_indices(&w0.life.organisms);
    let mut cohort64_ids: BTreeSet<u64> = BTreeSet::new();
    for &idx in &cohort_idx64 {
        if let Some(o) = w0.life.organisms.get(idx) {
            cohort64_ids.insert(o.id);
        }
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;

    let arms = [
        ("A_old_old", false, false, false),
        ("B_swept_old", true, false, false),
        ("C_old_noninterp", false, true, false),
        ("D_swept_noninterp", true, true, false),
        ("E_swept_noninterp_no_act", true, true, true),
    ];

    let mut arm_results = serde_json::Map::new();
    let mut all_zero_drift = true;

    for &(arm_name, swept, non_interp, disable_act) in &arms {
        let mut w = w0.clone();
        w.life.set_predation_birth_modes(swept, non_interp);
        w.life.disable_actuator_strokes_diag = disable_act;
        w.life.track_predation_events = true;
        w.life.track_ecology_ledger = true;
        w.life.track_stroke_telemetry = true;
        w.life.track_mutation_stats = true;

        let mut lineage = LineageTracker::new(&w, &cohort64_ids);

        let mut last_org_state: BTreeMap<u64, (usize, u64)> = BTreeMap::new();
        let mut org_ticks_by_bucket = [0u64; 4];
        let mut deaths_by_bucket: [BTreeMap<String, u64>; 4] = Default::default();
        let mut total_deaths_by_bucket = [0u64; 4];
        let mut sen_count = [0u64; 4];
        let mut sen_age_sum = [0u64; 4];

        let mut descendant_births = 0u64;
        let mut total_births = 0u64;
        let mut descendant_deaths_by_cause: BTreeMap<String, u64> = BTreeMap::new();
        let mut cohort_deaths_by_cause: BTreeMap<String, u64> = BTreeMap::new();

        let mut desc_parent_bites = BiteStats::default();
        let mut desc_lin_bites = BiteStats::default();
        let mut desc_ext_bites = BiteStats::default();
        let mut desc_unk_bites = BiteStats::default();
        let mut all_parent_bites = BiteStats::default();
        let mut all_lin_bites = BiteStats::default();
        let mut all_ext_bites = BiteStats::default();
        let mut all_unk_bites = BiteStats::default();

        let mut bite_gaps: Vec<f64> = Vec::new();
        let mut desc_bite_gaps: Vec<f64> = Vec::new();
        let mut contact_time_seps: Vec<f64> = Vec::new();
        let mut contact_time_norm_seps: Vec<f64> = Vec::new();
        let mut desc_contact_time_seps: Vec<f64> = Vec::new();
        let mut contact_time_air_gap_bites = 0u64;
        let mut air_gap_bites = 0u64;
        let mut swept_early_bites = 0u64;
        let mut birth_gaps: Vec<f64> = Vec::new();
        let mut desc_birth_gaps: Vec<f64> = Vec::new();
        let mut birth_interpen = 0u64;
        let mut birth_lt_5mm = 0u64;
        let mut cross_cell_dispersal_births = 0u64;

        pool.install(|| -> Result<()> {
            while w.tick < FORK_END_TICK {
                for o in &w.life.organisms {
                    if o.biomass > 0 {
                        let b = node_bucket_idx(o.nodes);
                        org_ticks_by_bucket[b] += 1;
                        last_org_state.insert(o.id, (b, o.birth_tick));
                    }
                }
                sim(w.step())?;
                for ev in &w.life.last_step_births {
                    total_births += 1;
                    last_org_state.entry(ev.child_id).or_insert((0, w.tick));
                    if lineage.on_birth(ev.child_id, ev.parent_a, ev.parent_b) {
                        descendant_births += 1;
                    }
                }
                lineage.observe_post_step_abiogenesis(&w);
                for ev in &w.life.last_step_bite_events {
                    let kinship = lineage.classify_bite(ev.attacker_id, ev.prey_id);
                    match kinship {
                        BiteKinship::BiologicalParent => all_parent_bites.add(ev),
                        BiteKinship::SameLineageNonParent => all_lin_bites.add(ev),
                        BiteKinship::External => all_ext_bites.add(ev),
                        BiteKinship::UnknownAncestry => all_unk_bites.add(ev),
                    }
                    let is_desc_prey = lineage.is_cohort_descendant(ev.prey_id);
                    let indep_sep = if ev.ra + ev.rb > 0.0 {
                        let span_a = (ev.ta1 - ev.ta0).max(1e-6);
                        let fa = ((ev.s_tick - ev.ta0) / span_a).clamp(0.0, 1.0);
                        let pa = [
                            ev.pa0[0] + fa * (ev.pa1[0] - ev.pa0[0]),
                            ev.pa0[1] + fa * (ev.pa1[1] - ev.pa0[1]),
                            ev.pa0[2] + fa * (ev.pa1[2] - ev.pa0[2]),
                        ];
                        let span_b = (ev.tb1 - ev.tb0).max(1e-6);
                        let fb = ((ev.s_tick - ev.tb0) / span_b).clamp(0.0, 1.0);
                        let pb = [
                            ev.pb0[0] + fb * (ev.pb1[0] - ev.pb0[0]),
                            ev.pb0[1] + fb * (ev.pb1[1] - ev.pb0[1]),
                            ev.pb0[2] + fb * (ev.pb1[2] - ev.pb0[2]),
                        ];
                        let dx = pa[0] - pb[0];
                        let dy = pa[1] - pb[1];
                        let dz = pa[2] - pb[2];
                        let sep = (dx * dx + dy * dy + dz * dz).sqrt() - (ev.ra + ev.rb);
                        let norm_sep = sep / (ev.ra + ev.rb).max(1e-12);
                        contact_time_seps.push(sep);
                        contact_time_norm_seps.push(norm_sep);
                        Some(sep)
                    } else {
                        contact_time_seps.push(ev.min_sep_at_contact_m);
                        contact_time_norm_seps.push(ev.norm_sep_at_contact);
                        None
                    };
                    if is_desc_prey {
                        match kinship {
                            BiteKinship::BiologicalParent => desc_parent_bites.add(ev),
                            BiteKinship::SameLineageNonParent => desc_lin_bites.add(ev),
                            BiteKinship::External => desc_ext_bites.add(ev),
                            BiteKinship::UnknownAncestry => desc_unk_bites.add(ev),
                        }
                        desc_bite_gaps.push(ev.min_surface_gap_m);
                        desc_contact_time_seps.push(indep_sep.unwrap_or(ev.min_sep_at_contact_m));
                    }
                    bite_gaps.push(ev.min_surface_gap_m);
                    if ev.min_surface_gap_m > 1e-6 {
                        air_gap_bites += 1;
                    }
                    if indep_sep.unwrap_or(ev.min_sep_at_contact_m) > 1e-6 {
                        contact_time_air_gap_bites += 1;
                    }
                    if ev.s_star < 1.0 - 1e-9 {
                        swept_early_bites += 1;
                    }
                }
                for bp in &w.life.last_step_birth_placements {
                    if !bp.same_cell_parent || !bp.min_parent_surface_gap_m.is_finite() {
                        cross_cell_dispersal_births += 1;
                        continue;
                    }
                    birth_gaps.push(bp.min_parent_surface_gap_m);
                    if lineage.is_cohort_descendant(bp.child_id) {
                        desc_birth_gaps.push(bp.min_parent_surface_gap_m);
                    }
                    if bp.min_parent_surface_gap_m < 0.0 {
                        birth_interpen += 1;
                    }
                    if bp.min_parent_surface_gap_m < 0.005 - 1e-9 {
                        birth_lt_5mm += 1;
                    }
                }
                for d in &w.last_step_deaths {
                    let cause_s = format!("{:?}", d.cause);
                    if cohort64_ids.contains(&d.id) {
                        *cohort_deaths_by_cause.entry(cause_s.clone()).or_insert(0) += 1;
                    } else if lineage.is_cohort_descendant(d.id) {
                        *descendant_deaths_by_cause
                            .entry(cause_s.clone())
                            .or_insert(0) += 1;
                    }
                    let (b, bt) = last_org_state.get(&d.id).copied().unwrap_or((0, d.tick));
                    *deaths_by_bucket[b].entry(cause_s).or_insert(0) += 1;
                    total_deaths_by_bucket[b] += 1;
                    if matches!(d.cause, protocol::DeathCause::Senescence) {
                        sen_count[b] += 1;
                        sen_age_sum[b] += d.tick.saturating_sub(bt);
                    }
                }
            }
            Ok(())
        })?;

        sim(w.audit())?;
        let zero_drift = w.ledger.totals() == w.initial;
        if !zero_drift {
            all_zero_drift = false;
        }
        let w_hash = sim(w.hash())?;

        let orgs = &w.life.organisms;
        let (tier72, cidx72) = sim_life::select_taxis_cohort_indices(orgs);
        let cset72: BTreeSet<u64> = cidx72
            .iter()
            .filter_map(|&i| orgs.get(i).map(|o| o.id))
            .collect();
        let desc_alive_orgs_72k = orgs
            .iter()
            .filter(|o| lineage.is_cohort_descendant(o.id))
            .count();
        let desc_in_cohort72 = orgs
            .iter()
            .filter(|o| lineage.is_cohort_descendant(o.id) && cset72.contains(&o.id))
            .count();
        let (diag_clean, _) = sim_life::taxis_assay_cohort_opts(
            orgs,
            tier72,
            &cidx72,
            w.seed,
            1.0,
            0.05,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::CleanTransfer,
        );
        let (diag_raw, _) = sim_life::taxis_assay_cohort_opts(
            orgs,
            tier72,
            &cidx72,
            w.seed,
            1.0,
            0.05,
            1.0,
            1.0,
            sim_life::TaxisTransferMode::RawLive,
        );

        let mut surv_table = serde_json::Map::new();
        let mut sen_table = serde_json::Map::new();
        for b in 0..4 {
            let ot = org_ticks_by_bucket[b];
            let denom = ot.max(1) as f64;
            surv_table.insert(
                BUCKET_NAMES[b].to_string(),
                json!({
                    "org_ticks": ot,
                    "total_deaths": total_deaths_by_bucket[b],
                    "hazard_per_10k_org_ticks": total_deaths_by_bucket[b] as f64 * 10_000.0 / denom,
                    "deaths_by_cause": deaths_by_bucket[b],
                }),
            );
            let sc = sen_count[b];
            sen_table.insert(
                BUCKET_NAMES[b].to_string(),
                json!({
                    "org_ticks": ot,
                    "senescence_deaths": sc,
                    "senescence_hazard_per_10k_org_ticks": sc as f64 * 10_000.0 / denom,
                    "mean_age_at_senescence_ticks": if sc > 0 { sen_age_sum[b] as f64 / sc as f64 } else { 0.0 },
                }),
            );
        }

        let air_gap_frac = if !bite_gaps.is_empty() {
            air_gap_bites as f64 / bite_gaps.len() as f64
        } else {
            0.0
        };

        arm_results.insert(
            arm_name.to_string(),
            json!({
                "swept": swept,
                "non_interpenetrating_birth": non_interp,
                "disable_actuator_strokes_diag": disable_act,
                "zero_drift": zero_drift,
                "blake3_hash": w_hash,
                "pop_72k": orgs.len(),
                "total_births": total_births,
                "descendant_births": descendant_births,
                "desc_alive_orgs_72k": desc_alive_orgs_72k,
                "desc_in_cohort72": desc_in_cohort72,
                "cohort72_tier": tier72,
                "cohort72_len": cidx72.len(),
                "cohort_roots_count": lineage.cohort_roots.len(),
                "cohort_deaths_by_cause": cohort_deaths_by_cause,
                "descendant_deaths_by_cause": descendant_deaths_by_cause,
                "descendant_bites": {
                    "by_biological_parent": desc_parent_bites.to_json(),
                    "by_same_lineage_non_parent": desc_lin_bites.to_json(),
                    "by_external": desc_ext_bites.to_json(),
                    "by_unknown_ancestry": desc_unk_bites.to_json(),
                    "endpoint_surface_gap_m": quantiles_json(&desc_bite_gaps),
                    "contact_time_min_sep_m": quantiles_json(&desc_contact_time_seps),
                    "min_surface_gap_m": quantiles_json(&desc_bite_gaps),
                },
                "all_population_bites": {
                    "by_biological_parent": all_parent_bites.to_json(),
                    "by_same_lineage_non_parent": all_lin_bites.to_json(),
                    "by_external": all_ext_bites.to_json(),
                    "by_unknown_ancestry": all_unk_bites.to_json(),
                    "air_gap_bite_count": air_gap_bites,
                    "air_gap_bite_frac": air_gap_frac,
                    "contact_time_air_gap_bite_count": contact_time_air_gap_bites,
                    "contact_time_min_sep_m": quantiles_json(&contact_time_seps),
                    "contact_time_norm_sep": quantiles_json(&contact_time_norm_seps),
                    "endpoint_surface_gap_m": quantiles_json(&bite_gaps),
                    "swept_early_bite_count": swept_early_bites,
                    "min_surface_gap_m": quantiles_json(&bite_gaps),
                },
                "birth_placement": {
                    "interpenetration_count": birth_interpen,
                    "lt_5mm_count": birth_lt_5mm,
                    "cross_cell_dispersal_count": cross_cell_dispersal_births,
                    "all_min_parent_surface_gap_m": quantiles_json(&birth_gaps),
                    "descendant_min_parent_surface_gap_m": quantiles_json(&desc_birth_gaps),
                },
                "survival_by_node_bucket": surv_table,
                "senescence_by_node_bucket": sen_table,
                "taxis_72k": {
                    "clean_transfer": {
                        "v_ratio": diag_clean.v_ratio,
                        "taxis_gain": diag_clean.taxis_gain,
                        "dx_real": diag_clean.dx_real,
                        "dx_shuf": diag_clean.dx_shuf,
                    },
                    "raw_live": {
                        "v_ratio": diag_raw.v_ratio,
                        "taxis_gain": diag_raw.taxis_gain,
                        "dx_real": diag_raw.dx_real,
                        "dx_shuf": diag_raw.dx_shuf,
                    },
                },
                "mut_stats": mut_stats_json(&w.life.mut_stats),
            }),
        );
    }

    // Part 2: 1-ecology-block (8-tick) same-state optical matrix across 6 modes x 3 depletion_radius_m scales on shared40.
    let s40_bytes =
        fs::read(shared40).with_context(|| format!("read {}", shared40.display()))?;
    let s40_unpacked = unpack_with_provenance(&s40_bytes)?;
    let w_s40 = s40_unpacked.world;
    sim(w_s40.audit())?;
    ensure!(
        w_s40.ledger.totals() == w_s40.initial,
        "shared40 non-zero drift"
    );

    let opt_modes = [
        ("Base", false, false, false),
        ("F1a", true, false, false),
        ("F2", false, false, true),
        ("F1a+F2", true, false, true),
        ("F1b", false, true, false),
        ("F1b+F2", false, true, true),
    ];
    let dep_scales = [0.5f64, 1.0, 2.0];
    let mut optical_matrix = Vec::new();

    for &(mode_name, d_rel, proj_a, f2_par) in &opt_modes {
        for &dep_scale in &dep_scales {
            let mut w = w_s40.clone();
            w.life.depletion_radius_m *= dep_scale;
            w.life.set_optical_modes(d_rel, proj_a, f2_par);
            let gf0 = w.life.gross_fixed;
            let prev_sp: BTreeSet<u64> = w.life.spores.iter().map(|s| s.id).collect();
            let start_t = w.tick;
            pool.install(|| -> Result<()> {
                for _ in 0..8u64 {
                    sim(w.step())?;
                }
                Ok(())
            })?;
            sim(w.audit())?;
            let zero_drift = w.ledger.totals() == w.initial;
            if !zero_drift {
                all_zero_drift = false;
            }
            let gf_delta = w.life.gross_fixed.saturating_sub(gf0);
            let spore_encyst_events = w
                .life
                .spores
                .iter()
                .filter(|sp| !prev_sp.contains(&sp.id) && sp.encyst_tick > start_t)
                .count();
            let env_cells = w.env_buf();
            let mut par_uni_sum = 0.0f64;
            let mut par_uni_n = 0usize;
            let mut par_multi_sum = 0.0f64;
            let mut par_multi_n = 0usize;
            let mut lt_015_all = 0usize;
            let mut lt_015_photo = 0usize;
            let mut photo_n = 0usize;
            let mut sigma_multi_sum = 0.0f64;
            let mut w_multi_sum = 0.0f64;
            let mut w_over_sigma_sum = 0.0f64;
            let mut multi_photo_n = 0usize;
            let kappa = (w.life.depletion_radius_m * 14.0).max(1e-9);
            for (idx, o) in w.life.organisms.iter().enumerate() {
                if o.biomass <= 0 {
                    continue;
                }
                let par_loc = w.life.organism_local_par_3d(idx, env_cells);
                if par_loc < 0.15 {
                    lt_015_all += 1;
                }
                if o.expr.photo > 0.0 {
                    photo_n += 1;
                    if par_loc < 0.15 {
                        lt_015_photo += 1;
                    }
                }
                if o.nodes == 1 {
                    par_uni_sum += par_loc;
                    par_uni_n += 1;
                } else if o.nodes >= 3 {
                    par_multi_sum += par_loc;
                    par_multi_n += 1;
                    if o.expr.photo > 0.0 {
                        let (sg, wt) = o.photic_cross_section_mode(kappa, d_rel, proj_a);
                        if sg > 0.0 {
                            sigma_multi_sum += sg;
                            w_multi_sum += wt;
                            w_over_sigma_sum += wt / sg;
                            multi_photo_n += 1;
                        }
                    }
                }
            }
            let pop_n = w.life.organisms.iter().filter(|o| o.biomass > 0).count().max(1);
            optical_matrix.push(json!({
                "mode": mode_name,
                "disable_optical_relief": d_rel,
                "use_projected_area_optical": proj_a,
                "enable_f2_same_layer_par": f2_par,
                "dep_scale": dep_scale,
                "depletion_radius_m": w.life.depletion_radius_m,
                "zero_drift": zero_drift,
                "gross_fixed_delta": gf_delta,
                "mean_par_unicell": if par_uni_n > 0 { par_uni_sum / par_uni_n as f64 } else { 0.0 },
                "mean_par_multi": if par_multi_n > 0 { par_multi_sum / par_multi_n as f64 } else { 0.0 },
                "par_lt_015_frac": lt_015_all as f64 / pop_n as f64,
                "par_lt_015_frac_photo": if photo_n > 0 { lt_015_photo as f64 / photo_n as f64 } else { 0.0 },
                "spore_encyst_events": spore_encyst_events,
                "multi_photo_count": multi_photo_n,
                "mean_sigma_multi": if multi_photo_n > 0 { sigma_multi_sum / multi_photo_n as f64 } else { 0.0 },
                "mean_w_multi": if multi_photo_n > 0 { w_multi_sum / multi_photo_n as f64 } else { 0.0 },
                "mean_w_over_sigma_multi": if multi_photo_n > 0 { w_over_sigma_sum / multi_photo_n as f64 } else { 0.0 },
            }));
        }
    }

    let doc = json!({
        "all_zero_drift": all_zero_drift,
        "ckpt_64k": ckpt.display().to_string(),
        "shared40": shared40.display().to_string(),
        "cohort64_n": cohort64_ids.len(),
        "replays_64k_to_72k": arm_results,
        "shared40_optical_8t_matrix": optical_matrix,
    });
    save(out_target, "forensics_2x2.json", &doc)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "report": out_target.join("forensics_2x2.json").display().to_string(),
            "all_zero_drift": all_zero_drift,
            "cohort64_n": cohort64_ids.len(),
            "A_old_old_summary": {
                "descendant_births": doc["replays_64k_to_72k"]["A_old_old"]["descendant_births"],
                "descendant_deaths_by_cause": doc["replays_64k_to_72k"]["A_old_old"]["descendant_deaths_by_cause"],
                "descendant_bites_by_parent": doc["replays_64k_to_72k"]["A_old_old"]["descendant_bites"]["by_biological_parent"],
            },
            "D_swept_noninterp_summary": {
                "descendant_births": doc["replays_64k_to_72k"]["D_swept_noninterp"]["descendant_births"],
                "descendant_deaths_by_cause": doc["replays_64k_to_72k"]["D_swept_noninterp"]["descendant_deaths_by_cause"],
                "descendant_bites_by_parent": doc["replays_64k_to_72k"]["D_swept_noninterp"]["descendant_bites"]["by_biological_parent"],
            },
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate2c_lineage_subs_handles_u32_max_plus_one() {
        let mut arena = sim_patho::strain::StrainArena::new();

        let mut s1 =
            sim_patho::strain::MobileStrain::new_excised(0, 100, 0x1111, 0x2222, [None, None]);
        s1.key_substitutions = u32::MAX;
        s1.neutral_substitutions = 1;
        let id1 = arena.insert_custom(s1).unwrap();
        arena.get_mut(id1).unwrap().active_hosts = 1;

        let s2 =
            sim_patho::strain::MobileStrain::new_excised(0, 100, 0x3333, 0x4444, [None, None]);
        let id2 = arena.insert_custom(s2).unwrap();
        arena.get_mut(id2).unwrap().active_hosts = 1;

        let mut s3 =
            sim_patho::strain::MobileStrain::new_excised(0, 100, 0x5555, 0x6666, [None, None]);
        s3.neutral_substitutions = u32::MAX;
        let id3 = arena.insert_custom(s3).unwrap();
        arena.get_mut(id3).unwrap().field_mass = 1;

        let subs = collect_lineage_subs(&arena);
        assert_eq!(subs, vec![[u32::MAX, 1], [0, u32::MAX]]);

        let omega = arena.omega_summary();
        assert_eq!(omega.extant_count, 3);
        assert_eq!(omega.total_key_subs, u64::from(u32::MAX));
        assert_eq!(omega.total_neutral_subs, u64::from(u32::MAX) + 1);
    }

    fn make_stage1_swimmer(
        template: &sim_life::Organism,
        id: u64,
        parent: u64,
        tick: u64,
        cell: usize,
    ) -> sim_life::Organism {
        let mut g = sim_life::development::anguilliform_swimmer_fixture();
        g.loci[0].weights[0] = -24000;
        g.loci[0].weights[1] = -24000;
        g.loci[0].weights[2] = 28000;
        g.loci[0].weights[3] = 20000;
        g.loci[0].weights[4] = 12000;
        let mut o = template.clone();
        o.id = id;
        o.parent = parent;
        o.second_parent = 0;
        o.birth_tick = tick;
        o.generation = 2;
        o.cell = cell;
        o.position = [0.0, 0.0, -2.0];
        o.biomass = 32;
        o.atp_uj = 50_000;
        o.graph = sim_life::development::develop(&g, 1.0, 0.0);
        o.expr = sim_life::development::express(&g);
        o.expr.muscle = 0.25;
        o.expr.neural = 0.08;
        *o.genome = g;
        o.nodes = 3;
        o.sessile_anchored = false;
        o
    }

    #[test]
    fn d5b_funnel_event_time_eligibility_same_tick_death_and_reproduction() {
        let mut w0 = World::new(825).unwrap();
        let template = w0.life.organisms[0].clone();
        w0.life.organisms.clear();
        w0.life.spores.clear();
        let mut tracker = D5bFunnelTracker::new(&w0);
        let cell = 10usize;

        // Tick 1: 5 post-t0 Stage-1 organisms enter live population via BirthLedgerEvent:
        // - 101: Stage-3/4 stroke + death on tick 2
        // - 102: Stage-3/4 stroke + reproduction (`107`) on tick 2 + cap-denied
        // - 103: `nodes=2` stroke on tick 2, then matures to 3 nodes at end of tick 2
        // - 104: Stage-3 on tick 1, becomes `anchored: true` before Phase-5 stroke on tick 2
        // - 105: starts at `nodes=2` on tick 1, grows 3rd node in Phase 6 + immediately divides (`108`) on tick 2
        // Plus 106 (no neural at tick 1 -> enters Stage-3 + Stage-4 in Phase 5 on tick 2 AND dies on tick 2!).
        let mut w = w0.clone();
        let mut oa = make_stage1_swimmer(&template, 101, 1, 1, cell);
        oa.brain.w_act[0][0] = 0.5;
        let mut ob = make_stage1_swimmer(&template, 102, 1, 1, cell);
        ob.brain.w_act[0][0] = 0.5;
        ob.brain.w_act[1][0] = 0.5;
        let mut oc = make_stage1_swimmer(&template, 103, 1, 1, cell);
        oc.nodes = 2;
        let od = make_stage1_swimmer(&template, 104, 1, 1, cell);
        let mut oe = make_stage1_swimmer(&template, 105, 1, 1, cell);
        oe.nodes = 2;
        let mut of = make_stage1_swimmer(&template, 106, 1, 1, cell);
        of.expr.neural = 0.0; // Not yet Stage-3 at tick 1; gains Stage-3 + Stage-4 on tick 2 then dies!
        // Case (g_setup): 110 starts at `nodes=2` (`stage1_birth = true`, `turn_only`), grows 3rd node
        // in Phase 6 on tick 2 and dies in the pathogen step before end-of-tick survivor scan (no offspring).
        let mut og = make_stage1_swimmer(&template, 110, 1, 1, cell);
        og.nodes = 2;
        og.brain.w_act[1][0] = 0.5;
        // Case (h_setup): 111 is Stage 2 (`nodes=3`, `neural=0.0`) at tick 1, reproduces (`112`)
        // in Phase 6b on tick 2 while STILL non-S3, THEN enters S3 in `step_patho_coupled` and dies (`ViralLysis`).
        let mut oh = make_stage1_swimmer(&template, 111, 1, 1, cell);
        oh.expr.neural = 0.0;
        w.life.organisms = vec![
            oa.clone(),
            ob.clone(),
            oc.clone(),
            od.clone(),
            oe.clone(),
            of.clone(),
            og.clone(),
            oh.clone(),
        ];
        for &id in &[101u64, 102, 103, 104, 105, 106, 110, 111] {
            w.life.last_step_births.push(sim_life::BirthLedgerEvent {
                child_id: id,
                parent_a: 1,
                parent_b: 0,
                mass_a: 32,
                mass_b: 0,
                child_stage1: true,
                parent_a_s2: false,
                parent_a_s3: false,
                parent_b_s2: false,
                parent_b_s3: false,
                ..Default::default()
            });
        }
        tracker.observe_tick(&w, 1);

        w.life.last_step_births.clear();
        w.life.last_step_paid_strokes.clear();
        w.life.last_step_external_losses.clear();
        w.life.last_step_cap_denied.clear();
        w.life.last_step_lifecycle_stages.clear();
        w.life.last_step_patho_death_stages.clear();
        w.last_step_deaths.clear();

        // Case (a): 101 executes valid Stage-3 stroke in Phase 5 AND dies in Phase 6 on tick 2.
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 101,
            paid_uj: 420,
            nodes: 3,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: true,
            l_turn: false,
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 2,
            id: 101,
            cell,
            cause: protocol::DeathCause::Predation,
            biomass: 32,
            mineral_fraction: 0.0,
            fossil: oa.fossil_summary(2, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });

        // Case (b): 102 executes valid Stage-3 stroke in Phase 5 AND reproduces (`107`) in Phase 6 on tick 2 + cap-denied.
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 102,
            paid_uj: 310,
            nodes: 3,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: true,
            l_turn: true,
        });
        let ochild_b = make_stage1_swimmer(&template, 107, 102, 2, cell);
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 107,
            parent_a: 102,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            parent_a_s2: true,
            parent_a_s3: true,
            parent_b_s2: false,
            parent_b_s3: false,
            parent_a_multi_unanchored: true,
            ..Default::default()
        });
        w.life.last_step_cap_denied.push(102);

        // Case (c1): 103 was not Stage-3 (`nodes = 2` at Phase 5), then matures to 3 nodes at end of tick 2.
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 103,
            paid_uj: 150,
            nodes: 2,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: false,
            l_turn: false,
        });
        oc.nodes = 3;

        // Case (c2): 104 was Stage-3 on tick 1, becomes anchored (`anchored: true`) at stroke time.
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 104,
            paid_uj: 95,
            nodes: 3,
            anchored: true,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: false,
            l_turn: false,
        });
        let mut od_after = od.clone();
        od_after.sessile_anchored = true;

        // Case (d): 106 enters S3 + S4 on tick 2 Phase 5 AND dies on tick 2 -> still records genome + live splits!
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 106,
            paid_uj: 200,
            nodes: 3,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: false,
            l_turn: true,
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 2,
            id: 106,
            cell,
            cause: protocol::DeathCause::AtpStarvation,
            biomass: 32,
            mineral_fraction: 0.0,
            fossil: of.fossil_summary(2, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });

        // Case (e): 105 grows 3rd node in Phase 6 and immediately divides (`108`) -> reproduced_after_stage2 & stage3!
        oe.nodes = 3;
        let ochild_e = make_stage1_swimmer(&template, 108, 105, 2, cell);
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 108,
            parent_a: 105,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            parent_a_s2: true,
            parent_a_s3: true,
            parent_b_s2: false,
            parent_b_s3: false,
            parent_a_multi_unanchored: true,
            ..Default::default()
        });

        // Case (f): committed newborn `109` born in Phase 6b AND dying on its own birth tick 2.
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 109,
            parent_a: 1,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            parent_a_s2: false,
            parent_a_s3: false,
            parent_b_s2: false,
            parent_b_s3: false,
            ..Default::default()
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 2,
            id: 109,
            cell,
            cause: protocol::DeathCause::Mechanical,
            biomass: 16,
            mineral_fraction: 0.0,
            fossil: oa.fossil_summary(2, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });

        // Case (g): non-reproducing `110` grows its 3rd node in Phase 6 (`LifecycleStageEvent`),
        // never strokes or reproduces, and dies in the pathogen step (`ViralLysis`) on tick 2.
        w.life
            .last_step_lifecycle_stages
            .push(sim_life::LifecycleStageEvent {
                org_id: 110,
                s2: true,
                s3: true,
                l_drive: false,
                l_turn: true,
            });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 2,
            id: 110,
            cell,
            cause: protocol::DeathCause::ViralLysis,
            biomass: 32,
            mineral_fraction: 0.0,
            fossil: og.fossil_summary(2, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });

        // Case (h): `111` (Stage 2 only, non-S3) reproduces `112` in Phase 6b, then becomes S3
        // (`drive_only`) in post-birth `step_patho_coupled` before dying (`ViralLysis`) -> must enter
        // S3 without retroactively crediting `reproduced_after_stage3_count`.
        let ochild_h = make_stage1_swimmer(&template, 112, 111, 2, cell);
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 112,
            parent_a: 111,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            parent_a_s2: true,
            parent_a_s3: false,
            parent_b_s2: false,
            parent_b_s3: false,
            parent_a_multi_unanchored: true,
            ..Default::default()
        });
        w.life
            .last_step_patho_death_stages
            .push(sim_life::LifecycleStageEvent {
                org_id: 111,
                s2: true,
                s3: true,
                l_drive: true,
                l_turn: false,
            });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 2,
            id: 111,
            cell,
            cause: protocol::DeathCause::ViralLysis,
            biomass: 32,
            mineral_fraction: 0.0,
            fossil: oh.fossil_summary(2, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });

        w.life.organisms = vec![ob, oc, od_after, oe, ochild_b, ochild_e, ochild_h];
        tracker.observe_tick(&w, 2);

        let out = tracker.finalize(&w, 2);
        assert_eq!(out["births_post_t0"].as_u64(), Some(12));
        assert_eq!(out["same_tick_newborn_deaths"].as_u64(), Some(1));
        assert_eq!(out["unmatched_deaths"].as_u64(), Some(0));
        assert_eq!(out["aborted_newborn_deaths"].as_u64(), Some(1));
        assert_eq!(out["stage1_birth_motile_graph3_mus008"].as_u64(), Some(12));
        assert_eq!(out["stage2_matured_nodes3_unanchored"].as_u64(), Some(11));
        assert_eq!(out["stage3_neuromuscular_neural002"].as_u64(), Some(11));
        assert_eq!(out["stage4_paid_stroke_positive"].as_u64(), Some(3));
        assert_eq!(out["any_paid_stroke_non_stage4_count"].as_u64(), Some(2));
        // Both 103 (matured at end of tick 2) and 104 (matured on tick 1 before anchoring) reached Stage 3.
        assert_eq!(out["any_paid_stroke_never_stage3_count"].as_u64(), Some(0));
        assert_eq!(out["any_paid_stroke_count"].as_u64(), Some(5));
        assert_eq!(out["missing_s3_brain_obs"].as_u64(), Some(0));
        assert_eq!(out["paid_stroke_events_total"].as_u64(), Some(5));
        assert_eq!(out["paid_stroke_uj_total"].as_i64(), Some(1175));
        assert_eq!(out["post_t0_paid_stroke_events"].as_u64(), Some(5));
        assert_eq!(out["post_t0_paid_stroke_uj"].as_i64(), Some(1175));
        assert_eq!(out["stage4_paid_stroke_events"].as_u64(), Some(3));
        assert_eq!(out["stage4_paid_stroke_uj"].as_i64(), Some(930));
        assert_eq!(
            out["stage4_outcomes"]["death_causes"]["Predation"].as_u64(),
            Some(1)
        );
        assert_eq!(
            out["stage4_outcomes"]["death_causes"]["AtpStarvation"].as_u64(),
            Some(1)
        );
        assert_eq!(
            out["stage4_outcomes"]["reproduced_after_stroke_count"].as_u64(),
            Some(1)
        );
        assert_eq!(
            out["stage4_outcomes"]["saw_cap_denied_stroke_count"].as_u64(),
            Some(1)
        );
        // 102, 105, and 111 reproduced AFTER Stage 2, while ONLY 102 and 105 reproduced AFTER Stage 3.
        assert_eq!(
            out["stage2_outcomes"]["reproduced_after_stage2_count"].as_u64(),
            Some(3)
        );
        assert_eq!(
            out["stage3_outcomes"]["reproduced_after_stage3_count"].as_u64(),
            Some(2)
        );
        // Non-reproducing `110` (Phase-6) & post-birth `111` (pathogen step) exited on ViralLysis.
        assert_eq!(
            out["stage3_outcomes"]["death_causes"]["ViralLysis"].as_u64(),
            Some(2)
        );
        // Per-organism cap-denial only marked `102` (not `101`, `106`, or any other Stage-3 organism).
        assert_eq!(
            out["stage3_outcomes"]["saw_cap_denied_stage3_count"].as_u64(),
            Some(1)
        );
        // Live split sums exactly to S3=11 (both `drive_only=2 (101, 111)`, `both=1 (102)`, `turn_only=2 (106, 110)`).
        assert_eq!(
            out["stage3_weight_splits"]["live_plastic_entry"]["both"].as_u64(),
            Some(1)
        );
        assert_eq!(
            out["stage3_weight_splits"]["live_plastic_entry"]["drive_only"].as_u64(),
            Some(2)
        );
        assert_eq!(
            out["stage3_weight_splits"]["live_plastic_entry"]["turn_only"].as_u64(),
            Some(2)
        );
    }

    #[test]
    fn b0_checkpoint_resume_preserves_whole_locus_and_matches_uninterrupted() {
        let mut uninterrupted = World::new(20261130).unwrap();
        uninterrupted.life.mutation_rate = 0.20;
        uninterrupted.life.enable_intralocus_recomb = false;
        uninterrupted.advance(515).unwrap();
        assert_eq!(uninterrupted.tick % 8, 3);

        let (_h, packed) = pack(&uninterrupted).unwrap();
        let mut reloaded = unpack_with_provenance(&packed).unwrap().world;
        assert_eq!(reloaded.life.mutation_rate, 0.20);
        assert!(!reloaded.life.enable_intralocus_recomb);
        assert!(!reloaded.life.disable_p1_interface_mix);
        assert!(
            (reloaded.life.p2_spatial_eps - sim_life::DEFAULT_P2_SPATIAL_EPS).abs() < 1e-12
        );
        assert!(!reloaded.life.disable_p3_mass_action_bed);

        uninterrupted.advance(515 + 253).unwrap();
        reloaded.advance(515 + 253).unwrap();
        assert_eq!(
            uninterrupted.hash().unwrap(),
            reloaded.hash().unwrap(),
            "resumed mid-L1 B0 world diverged from uninterrupted run after 253 ticks"
        );

        let sex_at_768 = uninterrupted.life.sexual_births;
        uninterrupted.advance(2048).unwrap();
        reloaded.advance(2048).unwrap();
        assert!(
            uninterrupted.life.sexual_births > sex_at_768,
            "expected sexual births in 768..2048 window to test live crossover parity"
        );
        assert_eq!(
            uninterrupted.hash().unwrap(),
            reloaded.hash().unwrap(),
            "resumed B0 world diverged from uninterrupted run across live sexual births"
        );
    }

    #[test]
    fn gate2c_viral_persistence_rejects_commensal_only_and_detects_extinction_gaps() {
        // Part (a): Real World carrying commensal microbiome ONLY (`has_live_virus() == false`) yields 0 persistence.
        let mut w = World::new(826).unwrap();
        w.advance(160).unwrap();
        while (0..CELLS).map(|c| w.life.bed_detritus(c)).max().unwrap_or(0) == 0 && w.tick < 2_000 {
            w.advance(w.tick + 200).unwrap();
        }
        if w.patho.viral_mass_total() > 0 || w.patho.arena.active_count() > 0 {
            w.patho.sequester_viruses_only(&mut w.ledger).unwrap();
            w.patho.arena.clear_extant();
        }
        let hid = w.life.organisms[0].id;
        let c0 = (0..CELLS).max_by_key(|&c| w.life.bed_detritus(c)).unwrap();
        let moved = w.life.bed_detritus(c0).min(5);
        assert!(moved > 0);
        w.life.debit_bed_detritus(c0, moved);
        w.ledger
            .transfer(Pool::Detritus, Pool::Particles, Species::Organic, moved)
            .unwrap();
        w.patho.ensure_host(hid).add_microbiome_mass(1, moved).unwrap();
        assert_eq!(w.patho.microbiome_total(), moved);
        assert_eq!(w.patho.particle_total(), moved);
        assert_eq!(w.patho.viral_mass_total(), 0);
        assert!(!w.patho.has_live_virus());
        assert_eq!(w.patho.extant_viral_strain_count(), 0);

        let mut t_comm = ViralPersistenceTracker::new(w.patho.total_excisions, w.patho.has_live_virus());
        for step in 1..=60_000u64 {
            t_comm.observe_tick(step, w.patho.has_live_virus(), w.patho.total_excisions);
        }
        let s_comm = t_comm.finalize();
        assert_eq!(s_comm.max_continuous_ticks, 0);
        assert_eq!(s_comm.extinction_transitions, 0);
        assert_eq!(s_comm.reappearances, 0);
        assert!(s_comm.episodes.is_empty());

        // Part (b): Hidden short extinction gap on ticks 15_008..=15_015 between 500-tick series samples.
        let mut t_hidden = ViralPersistenceTracker::new(3, false);
        for step in 1..=30_000u64 {
            let active = !(15_008..=15_015).contains(&step);
            let exc = if step >= 15_016 { 4 } else { 3 };
            t_hidden.observe_tick(step, active, exc);
        }
        let s_hidden = t_hidden.finalize();
        assert_eq!(s_hidden.max_continuous_ticks, 15_007);
        assert_eq!(s_hidden.extinction_transitions, 1);
        assert_eq!(s_hidden.reappearances, 1);
        assert_eq!(s_hidden.re_excisions_after_gap, 1);
        assert_eq!(
            s_hidden.episodes,
            vec![(1, 15_007, 15_007), (15_016, 30_000, 14_985)]
        );
        for &(a, b, len) in &s_hidden.episodes {
            assert_eq!(len, b - a + 1);
        }

        // Part (c): Single occupied tick (`step = 42`) and terminal extinction.
        let mut t_single = ViralPersistenceTracker::new(0, false);
        for step in 1..=100u64 {
            t_single.observe_tick(step, step == 42, 0);
        }
        let s_single = t_single.finalize();
        assert_eq!(s_single.max_continuous_ticks, 1);
        assert_eq!(s_single.extinction_transitions, 1);
        assert_eq!(s_single.reappearances, 0);
        assert_eq!(s_single.episodes, vec![(42, 42, 1)]);

        let mut t_term = ViralPersistenceTracker::new(0, false);
        for step in 1..=30_000u64 {
            t_term.observe_tick(step, step <= 12_000, 0);
        }
        let s_term = t_term.finalize();
        assert_eq!(s_term.max_continuous_ticks, 12_000);
        assert_eq!(s_term.extinction_transitions, 1);
        assert_eq!(s_term.reappearances, 0);
        assert_eq!(s_term.episodes, vec![(1, 12_000, 12_000)]);

        // Part (d): Exact 29,999 vs 30,000 continuous-occupancy boundary.
        let mut t_29999 = ViralPersistenceTracker::new(0, false);
        for step in 1..=30_000u64 {
            t_29999.observe_tick(step, step <= 29_999, 0);
        }
        let s_29999 = t_29999.finalize();
        assert_eq!(s_29999.max_continuous_ticks, 29_999);
        assert_eq!(s_29999.extinction_transitions, 1);

        let mut t_30000 = ViralPersistenceTracker::new(0, false);
        for step in 1..=30_000u64 {
            t_30000.observe_tick(step, true, 0);
        }
        let s_30000 = t_30000.finalize();
        assert_eq!(s_30000.max_continuous_ticks, 30_000);
        assert_eq!(s_30000.extinction_transitions, 0);

        // Part (e): Tick-0 occupied boundary:
        // (i) tick-0 occupied -> tick-1 empty -> tick-2 occupied records extinction=1, reappear=1, max=1.
        let mut t_t0_gap = ViralPersistenceTracker::new(1, true);
        t_t0_gap.observe_tick(1, false, 1);
        t_t0_gap.observe_tick(2, true, 2);
        let s_t0_gap = t_t0_gap.finalize();
        assert_eq!(s_t0_gap.max_continuous_ticks, 1);
        assert_eq!(s_t0_gap.extinction_transitions, 1);
        assert_eq!(s_t0_gap.reappearances, 1);
        assert_eq!(s_t0_gap.re_excisions_after_gap, 1);
        assert_eq!(s_t0_gap.episodes, vec![(2, 2, 1)]);

        // (ii) tick-0 occupied -> tick-1 occupied -> tick-2 occupied records extinction=0, reappear=0, max=2.
        let mut t_t0_cont = ViralPersistenceTracker::new(1, true);
        t_t0_cont.observe_tick(1, true, 1);
        t_t0_cont.observe_tick(2, true, 1);
        let s_t0_cont = t_t0_cont.finalize();
        assert_eq!(s_t0_cont.max_continuous_ticks, 2);
        assert_eq!(s_t0_cont.extinction_transitions, 0);
        assert_eq!(s_t0_cont.reappearances, 0);
        assert_eq!(s_t0_cont.episodes, vec![(1, 2, 2)]);
    }

    #[test]
    fn dissect_validator_rejects_zero_founder_treatment_and_skipped_probe() {
        let mk_arm = |expected: u64, seeded: u64| {
            json!({
                "ticks_completed": 4000,
                "expected_founders": expected,
                "seeded": seeded,
                "init_audit_ok": true,
                "audit_all_ok": true,
                "organic_budget_residual": 0,
                "clade_alive": seeded.min(1),
                "clade_living_founders": seeded.min(1),
                "clade_living_descendants": 0,
                "clade_viral_replication_atp_uj": 0,
                "clade_immune_atp_uj": 0,
                "clade_total_patho_atp_uj": 0,
            })
        };
        let mk_probe_dist = || {
            json!({
                "motor_off": { "n_trials": 8, "audit_all_ok": true },
                "intact": { "n_trials": 8, "audit_all_ok": true },
                "blind": { "n_trials": 8, "audit_all_ok": true },
                "reversed": { "n_trials": 8, "audit_all_ok": true },
            })
        };
        let mut exp3_modes = serde_json::Map::new();
        for m in ["endemic_remainder_salvage", "endemic_truncating_salvage", "matched_virus_free"] {
            exp3_modes.insert(
                m.to_string(),
                json!({
                    "baseline": mk_arm(0, 0),
                    "static_benthic_het": mk_arm(16, 16),
                    "motile_benthic_het_pos": mk_arm(16, 16),
                    "motile_benthic_het_neg": mk_arm(16, 16),
                }),
            );
        }
        let mk_exp4_suite = || {
            json!({
                "motor_off_uniform": mk_arm(16, 16),
                "motor_on_uniform": mk_arm(16, 16),
                "motor_on_blind_uniform": mk_arm(16, 16),
                "motor_off_patchy": mk_arm(16, 16),
                "motor_on_intact_patchy": mk_arm(16, 16),
                "motor_on_blind_patchy": mk_arm(16, 16),
                "motor_on_reversed_patchy": mk_arm(16, 16),
            })
        };
        let valid = json!({
            "exp3_dark_bed_heterotroph_invasion": Value::Object(exp3_modes),
            "exp4_within_body_crossover": mk_exp4_suite(),
            "exp4_truncating_salvage": mk_exp4_suite(),
            "exp4_virus_free_crossover": mk_exp4_suite(),
            "exp4_first_passage_probe": {
                "iso_audit_ok": true,
                "by_distance": {
                    "d_0.15": mk_probe_dist(),
                    "d_0.25": mk_probe_dist(),
                    "d_0.375": mk_probe_dist(),
                }
            }
        });
        assert!(validate_dissect_report(&valid).is_empty());

        let mut bad_zero_fnd = valid.clone();
        bad_zero_fnd["exp3_dark_bed_heterotroph_invasion"]["matched_virus_free"]["static_benthic_het"] =
            mk_arm(0, 0);
        assert!(!validate_dissect_report(&bad_zero_fnd).is_empty());

        let mut bad_skip_probe = valid.clone();
        bad_skip_probe["exp4_first_passage_probe"] = json!({ "skipped": "no_shelf_cells" });
        assert!(!validate_dissect_report(&bad_skip_probe).is_empty());

        let mut bad_probe_arm = valid.clone();
        bad_probe_arm["exp4_first_passage_probe"]["by_distance"]["d_0.15"]["intact"]["audit_all_ok"] =
            json!(false);
        assert!(!validate_dissect_report(&bad_probe_arm).is_empty());

        let mut bad_missing_dist = valid.clone();
        bad_missing_dist["exp4_first_passage_probe"]["by_distance"]
            .as_object_mut()
            .unwrap()
            .remove("d_0.375");
        assert!(!validate_dissect_report(&bad_missing_dist).is_empty());
    }

    #[test]
    fn empty_tissue_stratum_emits_null_and_zero_contributing_seeds() {
        let w = World::new(829).unwrap();
        let unanc: Vec<sim_life::Organism> = w
            .life
            .organisms
            .iter()
            .filter(|o| !o.sessile_anchored)
            .cloned()
            .collect();
        let stratified = build_d5b_tissue_stratified(&unanc);
        let anc = &stratified["nodes_ge3_anchored"];
        assert_eq!(anc["count"].as_u64(), Some(0));
        assert_eq!(anc["expr"]["muscle"]["mean"], Value::Null);
        assert_eq!(anc["expr"]["muscle"]["p90"], Value::Null);
        assert_eq!(anc["actual_gut_used_mean"], Value::Null);
        assert_eq!(anc["gut_root_fallback_frac"], Value::Null);

        let dummy_funnel = D5bFunnelTracker::new(&w).finalize(&w, 1);
        let sr0 = json!({ "d5b_funnel": dummy_funnel, "d5b_tissue_stratified": stratified });
        let agg = aggregate_d5b_across_seeds(&[sr0.clone(), sr0]);
        let g = &agg["tissue_stratified"]["nodes_ge3_anchored"];
        assert_eq!(g["count"]["contributing_seeds"].as_u64(), Some(2));
        assert_eq!(g["count"]["sum"].as_f64(), Some(0.0));
        assert_eq!(g["actual_gut_used_mean"]["contributing_seeds"].as_u64(), Some(0));
        assert_eq!(g["actual_gut_used_mean"]["n"].as_u64(), Some(0));
        assert_eq!(g["actual_gut_used_mean"]["median"], Value::Null);
        assert_eq!(g["actual_gut_used_mean"]["sum"], Value::Null);
        assert_eq!(g["expr"]["muscle"]["median"], Value::Null);
        assert_eq!(g["gut_root_fallback_frac"]["contributing_seeds"].as_u64(), Some(0));
        assert_eq!(g["gut_root_fallback_frac"]["median"], Value::Null);
    }

    #[test]
    #[ignore]
    fn m3c2a_physics_audit() {
        use sim_life::mechanics::{GroundedStepAudit, Mechanics, MediumProps, StepEnv, DT};
        use std::collections::{BTreeMap, BTreeSet};

        let ckpt_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("report/pilot_200k_step0b/pilot_20261127_200000.gnsz");
        let raw_bytes = fs::read(&ckpt_path).expect("read pilot_20261127_200000.gnsz");
        let w = unpack(&raw_bytes).expect("unpack pilot_20261127_200000.gnsz");

        let norm3 = |v: [f64; 3]| -> f64 { (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() };
        let sub3 = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
        let cross3 = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };

        let mut motile_orgs: Vec<&sim_life::Organism> = w
            .life
            .organisms
            .iter()
            .filter(|o| {
                if o.biomass <= 0 || o.sessile_anchored || o.land.is_some() || o.nodes < 2 {
                    return false;
                }
                w.geo
                    .site(o.cell, w.tick)
                    .map_or(false, |s| s.elevation_m < w.geo.sea_level_m(w.tick))
            })
            .collect();
        motile_orgs.sort_by_key(|o| o.id);

        let active_graph = |o: &sim_life::Organism| -> sim_life::development::Graph {
            let mut g = o.graph.clone();
            let n = o.nodes.min(g.nodes.len()).min(sim_life::development::MAX_NODES);
            g.nodes.truncate(n);
            g.edges.retain(|&[u, v]| usize::from(u) < n && usize::from(v) < n);
            g.webs.retain(|&[a, b, c]| usize::from(a) < n && usize::from(b) < n && usize::from(c) < n);
            g.revision = g.revision.wrapping_add(1);
            g
        };

        let build_mech = |o: &sim_life::Organism, ag: &sim_life::development::Graph, z_shift: f64| -> Mechanics {
            let mut m = if o.mechanics.pos.len() == ag.nodes.len() && o.mechanics.pos.len() >= 2 {
                o.mechanics.clone()
            } else {
                Mechanics::from_graph(ag, o.position)
            };
            if z_shift != 0.0 {
                m.translate([0.0, 0.0, z_shift]);
            }
            m.invalidate_cache();
            m
        };

        // 1. Full pilot fallback census (static classification vs runtime fallback count).
        let mut total_hinges = 0usize;
        let mut planar_hinges = 0usize;
        let mut unsigned_3d_hinges = 0usize;
        let mut signed_3d_hinges = 0usize;
        let mut hd_valid_dipole = 0usize;
        let mut hd_valid_single = 0usize;
        let mut static_hd_invalid_total = 0usize;
        let mut static_hd_invalid_n_lt_4 = 0usize;
        let mut static_hd_invalid_n_ge_4 = 0usize;
        let mut has_3d_orgs = 0usize;
        let mut n_eq_3_orgs = 0usize;
        let mut hd_single_unbranched_count = 0usize;
        let mut hd_single_unbranched_orgs = 0usize;
        let mut hd_valid_min_p2_over_lu = f64::INFINITY;
        let mut p2_lt_0_05 = 0usize;
        let mut p2_0_05_0_10 = 0usize;
        let mut p2_0_10_0_20 = 0usize;
        let mut p2_0_20_0_30 = 0usize;
        let mut p2_total_lt_0_3 = 0usize;
        let mut invalid_reasons: BTreeMap<String, usize> = BTreeMap::new();
        let mut invalid_samples: Vec<Value> = Vec::new();
        for &o in &motile_orgs {
            let ag = active_graph(o);
            let mut m = build_mech(o, &ag, 0.0);
            let (has3d, n_m, infos) = m.inspect_hd_frames(&ag);
            if n_m == 3 {
                n_eq_3_orgs += 1;
            }
            if has3d {
                has_3d_orgs += 1;
            }
            let mut deg = [0u8; sim_life::development::MAX_NODES];
            for &[u, v] in &ag.edges {
                let (ui, vi) = (usize::from(u), usize::from(v));
                if ui < n_m && vi < n_m {
                    deg[ui] = deg[ui].saturating_add(1);
                    deg[vi] = deg[vi].saturating_add(1);
                }
            }
            let is_unbranched = deg[..n_m].iter().copied().max().unwrap_or(0) <= 2;
            let mut org_has_single_unbranched = false;
            for inf in infos {
                total_hinges += 1;
                if !has3d {
                    planar_hinges += 1;
                    continue;
                }
                if inf.unsigned_3d {
                    unsigned_3d_hinges += 1;
                    continue;
                }
                signed_3d_hinges += 1;
                if inf.valid {
                    let ratio = if inf.lu_rest > 0.0 {
                        inf.p2_rest / inf.lu_rest
                    } else {
                        0.0
                    };
                    if ratio < hd_valid_min_p2_over_lu {
                        hd_valid_min_p2_over_lu = ratio;
                    }
                    if ratio < 0.3 {
                        p2_total_lt_0_3 += 1;
                        if ratio < 0.05 {
                            p2_lt_0_05 += 1;
                        } else if ratio < 0.10 {
                            p2_0_05_0_10 += 1;
                        } else if ratio < 0.20 {
                            p2_0_10_0_20 += 1;
                        } else {
                            p2_0_20_0_30 += 1;
                        }
                    }
                    if inf.is_dipole {
                        hd_valid_dipole += 1;
                    } else {
                        hd_valid_single += 1;
                        if is_unbranched {
                            hd_single_unbranched_count += 1;
                            org_has_single_unbranched = true;
                        }
                    }
                } else {
                    static_hd_invalid_total += 1;
                    if n_m < 4 {
                        static_hd_invalid_n_lt_4 += 1;
                    } else {
                        static_hd_invalid_n_ge_4 += 1;
                    }
                    let a = usize::from(inf.a);
                    let b = usize::from(inf.b);
                    let c_i = usize::from(inf.c);
                    let u = sub3(ag.nodes[a].rest, ag.nodes[b].rest);
                    let v = sub3(ag.nodes[c_i].rest, ag.nodes[b].rest);
                    let lu = norm3(u);
                    let lv = norm3(v);
                    let reason = if n_m == 3 {
                        "n_eq_3"
                    } else if n_m < 4 {
                        "n_lt_3"
                    } else if lu < 1e-12 || lv < 1e-12 {
                        "n_ge_4_short_uv"
                    } else {
                        "n_ge_4_collinear_or_small_p2"
                    };
                    *invalid_reasons.entry(reason.to_string()).or_default() += 1;
                    if invalid_samples.len() < 12 {
                        invalid_samples.push(json!({
                            "id": o.id, "n": n_m, "a": inf.a, "b": inf.b, "c": inf.c,
                            "phi_rest": inf.phi_rest, "lu_rest": inf.lu_rest, "p2_rest": inf.p2_rest,
                            "reason": reason
                        }));
                    }
                }
            }
            if org_has_single_unbranched {
                hd_single_unbranched_orgs += 1;
            }
        }
        let pilot_census = json!({
            "total_motile_multinode_orgs": motile_orgs.len(),
            "n_eq_3_orgs": n_eq_3_orgs,
            "has_3d_orgs": has_3d_orgs,
            "total_hinges": total_hinges,
            "planar_hinges": planar_hinges,
            "unsigned_3d_hinges": unsigned_3d_hinges,
            "signed_3d_hinges": signed_3d_hinges,
            "hd_valid_dipole": hd_valid_dipole,
            "hd_valid_single": hd_valid_single,
            "hd_single_unbranched_count": hd_single_unbranched_count,
            "hd_single_unbranched_orgs": hd_single_unbranched_orgs,
            "hd_valid_min_p2_over_lu": if hd_valid_min_p2_over_lu.is_finite() { json!(hd_valid_min_p2_over_lu) } else { Value::Null },
            "p2_over_lu_lt_0_3": {
                "lt_0_05": p2_lt_0_05,
                "b_0_05_0_10": p2_0_05_0_10,
                "b_0_10_0_20": p2_0_10_0_20,
                "b_0_20_0_30": p2_0_20_0_30,
                "total_lt_0_3": p2_total_lt_0_3,
            },
            "static_hd_invalid_total": static_hd_invalid_total,
            "static_hd_invalid_n_lt_4": static_hd_invalid_n_lt_4,
            "static_hd_invalid_n_ge_4": static_hd_invalid_n_ge_4,
            "static_invalid_reasons": invalid_reasons,
            "static_invalid_samples": invalid_samples,
        });

        // 2. Targeted org 955548 planar grounded angular-momentum budget closure.
        let org_955548_opt = w.life.organisms.iter().find(|o| o.id == 955548).or_else(|| {
            motile_orgs.iter().copied().find(|o| {
                let ag = active_graph(o);
                let mut mm = build_mech(o, &ag, 0.0);
                let (h3, n_m, _) = mm.inspect_hd_frames(&ag);
                !h3 && n_m >= 5
            })
        });
        let budget_955548 = if let Some(o9) = org_955548_opt {
            let ag9 = active_graph(o9);
            let mut m0 = build_mech(o9, &ag9, 0.0);
            let (has3d, n_m, infos) = m0.inspect_hd_frames(&ag9);
            let n_use = n_m.min(m0.pos.len());
            let mut z_min = f64::INFINITY;
            for i in 0..n_use {
                z_min = z_min.min(m0.pos[i][2] - m0.radii[i]);
            }
            m0.translate([0.0, 0.0, -z_min]);
            for i in 0..n_use {
                m0.pos[i][2] += 0.002 * ((i % 3) as f64);
                m0.velocity[i] = [0.0; 3];
            }

            let mut m_reb = Mechanics::default();
            m_reb.swim_pitched = m0.swim_pitched;
            for _ in 0..ag9.nodes.len() {
                m_reb.append(&ag9, [0.0; 3]);
            }
            let _ = m_reb.inspect_hd_frames(&ag9);
            let mut zr_min = f64::INFINITY;
            for i in 0..n_use {
                zr_min = zr_min.min(m_reb.pos[i][2] - m_reb.radii[i]);
            }
            m_reb.translate([0.0, 0.0, -zr_min]);
            for i in 0..n_use {
                m_reb.pos[i][2] += 0.002 * ((i % 3) as f64);
                m_reb.velocity[i] = [0.0; 3];
            }

            let mk_rot = |ax: [f64; 3], ang: f64| -> [[f64; 3]; 3] {
                let n2 = norm3(ax);
                let k = [ax[0] / n2, ax[1] / n2, ax[2] / n2];
                let (s, c) = ang.sin_cos();
                let mc = 1.0 - c;
                [
                    [c + k[0] * k[0] * mc, k[0] * k[1] * mc - k[2] * s, k[0] * k[2] * mc + k[1] * s],
                    [k[1] * k[0] * mc + k[2] * s, c + k[1] * k[1] * mc, k[1] * k[2] * mc - k[0] * s],
                    [k[2] * k[0] * mc - k[1] * s, k[2] * k[1] * mc + k[0] * s, c + k[2] * k[2] * mc],
                ]
            };
            let mut m_rot = m0.clone();
            m_rot.rotate_rigid_3d(&mk_rot([0.4, -0.7, 0.6], 0.55));
            let mut zrot_min = f64::INFINITY;
            for i in 0..n_use {
                zrot_min = zrot_min.min(m_rot.pos[i][2] - m_rot.radii[i]);
            }
            m_rot.translate([0.0, 0.0, -zrot_min]);

            let cpg_load = [0.4, -0.35, 0.3, -0.25, 0.2, -0.15, 0.1, -0.05];
            let env_vac = StepEnv {
                water: MediumProps::vacuum(),
                air: MediumProps::vacuum(),
                sea_level_m: -1.0,
                ground_z_m: 0.0,
                ground_mu: 0.0,
                gravity_ms2: 9.81,
                current: [0.0; 3],
                wind: [0.0; 3],
            };
            let env_wat = StepEnv {
                water: MediumProps::water(),
                air: MediumProps::air(0.6),
                sea_level_m: 1.0,
                ground_z_m: 0.0,
                ground_mu: 0.0,
                gravity_ms2: 9.81,
                current: [0.0; 3],
                wind: [0.0; 3],
            };
            let eval_fixture = |label: &str, m_init: Mechanics| -> Value {
                let mut m_stat = m_init.clone();
                let (_, _, inf_list) = m_stat.inspect_hd_frames(&ag9);
                let mut max_f_bal = 0.0f64;
                let mut max_t_bal = 0.0f64;
                let mut max_fd = 0.0f64;
                let mut max_roll_fd = 0.0f64;
                let eps = 1e-8;
                let eps_p = 1e-7;
                let rotate_edge_d = |mm: &mut Mechanics, ei: usize, delta_psi: f64| {
                    if let Some(cs) = mm.cosserat.as_deref_mut() {
                        let st = &mut cs.edges[ei];
                        let a_i = usize::from(st.a);
                        let b_i = usize::from(st.b);
                        let ev = [
                            mm.pos[b_i][0] - mm.pos[a_i][0],
                            mm.pos[b_i][1] - mm.pos[a_i][1],
                            mm.pos[b_i][2] - mm.pos[a_i][2],
                        ];
                        let ev_n = norm3(ev);
                        let t = if ev_n > 1e-12 {
                            [ev[0] / ev_n, ev[1] / ev_n, ev[2] / ev_n]
                        } else {
                            st.prev_t
                        };
                        let dk = st.d[0] * t[0] + st.d[1] * t[1] + st.d[2] * t[2];
                        let dp = [st.d[0] - dk * t[0], st.d[1] - dk * t[1], st.d[2] - dk * t[2]];
                        let dn = norm3(dp).max(1e-12);
                        let d0 = [dp[0] / dn, dp[1] / dn, dp[2] / dn];
                        let tx = cross3(t, d0);
                        let (s, c) = delta_psi.sin_cos();
                        st.d = [
                            c * d0[0] + s * tx[0],
                            c * d0[1] + s * tx[1],
                            c * d0[2] + s * tx[2],
                        ];
                        st.prev_t = t;
                    }
                };
                for &active_tgt in &[false, true] {
                    for inf in &inf_list {
                        let tgt = if active_tgt { 0.35 } else { inf.phi_rest };
                        let base_pos = m_stat.pos.clone();
                        let com = m_stat.center();
                        let (_, _, f_vec, f_psi) =
                            m_stat.eval_hinge_potential_and_force_with_spin(&ag9, inf.hinge_idx, tgt);
                        let mut fn_max = 0.0f64;
                        let mut f_sum = [0.0f64; 3];
                        let mut t_sum = if f_psi != 0.0 {
                            let d = sub3(base_pos[usize::from(inf.b)], base_pos[usize::from(inf.a)]);
                            let dl = norm3(d).max(1e-12);
                            [f_psi * d[0] / dl, f_psi * d[1] / dl, f_psi * d[2] / dl]
                        } else {
                            [0.0; 3]
                        };
                        for i in 0..n_use {
                            fn_max = fn_max.max(norm3(f_vec[i]));
                            let tr = cross3(sub3(base_pos[i], com), f_vec[i]);
                            for d in 0..3 {
                                f_sum[d] += f_vec[i][d];
                                t_sum[d] += tr[d];
                            }
                        }
                        if fn_max > 0.0 {
                            let inv_fn = 1.0 / fn_max;
                            max_f_bal = max_f_bal.max(norm3(f_sum) * inv_fn);
                            max_t_bal = max_t_bal.max(norm3(t_sum) * inv_fn / 0.015);
                            for i in 0..n_use {
                                for d in 0..3 {
                                    let mut mp = m_stat.clone();
                                    mp.pos = base_pos.clone();
                                    mp.pos[i][d] += eps;
                                    let (_, vp, _, _) = mp.eval_hinge_potential_and_force_with_spin(&ag9, inf.hinge_idx, tgt);
                                    let mut mm = m_stat.clone();
                                    mm.pos = base_pos.clone();
                                    mm.pos[i][d] -= eps;
                                    let (_, vm, _, _) = mm.eval_hinge_potential_and_force_with_spin(&ag9, inf.hinge_idx, tgt);
                                    let f_fd = -(vp - vm) / (2.0 * eps);
                                    max_fd = max_fd.max((f_vec[i][d] - f_fd).abs() * inv_fn);
                                }
                            }
                            if let Some(ei) = m_stat
                                .cosserat
                                .as_deref()
                                .and_then(|cs| cs.edges.iter().position(|e| e.a == inf.a && e.b == inf.b))
                            {
                                let mut mpp = m_stat.clone();
                                rotate_edge_d(&mut mpp, ei, eps_p);
                                let (_, vpp, _, _) = mpp.eval_hinge_potential_and_force_with_spin(&ag9, inf.hinge_idx, tgt);
                                let mut mpm = m_stat.clone();
                                rotate_edge_d(&mut mpm, ei, -eps_p);
                                let (_, vpm, _, _) = mpm.eval_hinge_potential_and_force_with_spin(&ag9, inf.hinge_idx, tgt);
                                let fp_fd = -(vpp - vpm) / (2.0 * eps_p);
                                let psi_scale = (inv_fn / 0.015).min(1.0);
                                let r_err = (f_psi - fp_fd).abs() * psi_scale;
                                max_roll_fd = max_roll_fd.max(r_err);
                                max_fd = max_fd.max(r_err);
                            }
                        }
                    }
                }

                let mut m_vac = m_init.clone();
                let mut aud_v = GroundedStepAudit::default();
                for _ in 0..8 {
                    let _ = m_vac.step_3d_driven_proto3_with_k(
                        &ag9, &cpg_load, 1.0, 0.3, &env_vac, 2, Some(&mut aud_v),
                    );
                }
                let mut m_wat = m_init;
                let mut aud_w = GroundedStepAudit::default();
                for _ in 0..8 {
                    let _ = m_wat.step_3d_driven_proto3_with_k(
                        &ag9, &cpg_load, 1.0, 0.3, &env_wat, 2, Some(&mut aud_w),
                    );
                }
                let resid_no_h = norm3([
                    aud_v.total_delta_l_com[0] - aud_v.total_ext_torque_com[0],
                    aud_v.total_delta_l_com[1] - aud_v.total_ext_torque_com[1],
                    aud_v.total_delta_l_com[2] - aud_v.total_ext_torque_com[2],
                ]);
                let resid_with_h = norm3([
                    aud_v.total_delta_l_com[0] - aud_v.total_ext_torque_com[0] - aud_v.total_hinge_torque_com[0],
                    aud_v.total_delta_l_com[1] - aud_v.total_ext_torque_com[1] - aud_v.total_hinge_torque_com[1],
                    aud_v.total_delta_l_com[2] - aud_v.total_ext_torque_com[2] - aud_v.total_hinge_torque_com[2],
                ]);
                json!({
                    "fixture": label,
                    "static_max_f_bal": max_f_bal,
                    "static_max_t_bal": max_t_bal,
                    "static_max_fd": max_fd,
                    "static_max_roll_fd": max_roll_fd,
                    "vac_8t": {
                        "grounded_substeps": aud_v.grounded_substeps,
                        "max_hinge_torque_nm": aud_v.max_hinge_torque_nm,
                        "max_hinge_torque_plane_n": aud_v.max_hinge_torque_plane_n,
                        "max_hinge_torque_perp": aud_v.max_hinge_torque_perp,
                        "total_hinge_torque_com": aud_v.total_hinge_torque_com,
                        "total_ext_torque_com": aud_v.total_ext_torque_com,
                        "total_ext_impulse_xyz": aud_v.total_ext_impulse_xyz,
                        "last_contact_normal_n": m_vac.last_contact_normal_n,
                        "total_delta_l_com": aud_v.total_delta_l_com,
                        "budget_residual_without_hinge_torque": resid_no_h,
                        "budget_residual_with_hinge_torque": resid_with_h,
                        "internal_hinge_torque_norm": norm3(aud_v.total_hinge_torque_com),
                    },
                    "water_8t": {
                        "grounded_substeps": aud_w.grounded_substeps,
                        "max_hinge_torque_nm": aud_w.max_hinge_torque_nm,
                        "max_hinge_torque_plane_n": aud_w.max_hinge_torque_plane_n,
                        "max_hinge_torque_perp": aud_w.max_hinge_torque_perp,
                        "total_hinge_torque_com_norm": norm3(aud_w.total_hinge_torque_com),
                        "final_com_speed_ms": norm3([
                            m_wat.velocity[0][0], m_wat.velocity[0][1], m_wat.velocity[0][2]
                        ]),
                    }
                })
            };
            let f_saved = eval_fixture("saved_pitched", m0);
            let f_rebuilt = eval_fixture("rebuilt", m_reb);
            let f_rot = eval_fixture("rotated_3d", m_rot);
            json!({
                "found_exact_955548": o9.id == 955548,
                "tested_id": o9.id,
                "n": n_m,
                "hinges": infos.len(),
                "has_3d_rest": has3d,
                "saved_pitched": f_saved,
                "rebuilt": f_rebuilt,
                "rotated_3d": f_rot,
                "vac_8t": f_saved["vac_8t"],
                "water_8t": f_saved["water_8t"],
            })
        } else {
            json!({ "found_exact_955548": false, "error": "no planar n>=5 body found" })
        };

        // 3. Runtime guard closed-loop work across BOTH H-D guard crossings at fixed motor m = 0.15.
        let loop_cross = {
            use sim_life::development::{tissue, Graph, Node, K_TF, TISSUE_COUNT};
            let mk_n = |rest: [f64; 3], ax: [f64; 3], p: Option<u8>, lv: u8| -> Node {
                let mut tis = [0.0; TISSUE_COUNT];
                tis[tissue::STRUCTURE] = 1.0;
                Node {
                    rest, axis: ax, parent: p, radius_m: 0.005, level: lv,
                    voltage: -0.7, morphogen: [0.0; 4], tf: [0.0; K_TF], tissue: tis,
                    mineral: 0.0, invagination: 0.0, light_bar: 0.0, stress_bar: 0.0,
                    module_id: 0, severed_stump: false, expected_children: 0,
                }
            };
            let g_hd = Graph {
                nodes: vec![
                    mk_n([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, 0),
                    mk_n([0.015, 0.0, 0.0], [1.0, 0.0, 0.0], Some(0), 1),
                    mk_n([0.030, 0.0, 0.0], [1.0, 0.0, 0.0], Some(1), 2),
                    mk_n([0.015, 0.0, 0.015], [0.0, 0.0, 1.0], Some(1), 2),
                ],
                edges: vec![[0, 1], [1, 2], [1, 3]],
                webs: Vec::new(),
                revision: 0,
            };
            let g_c3 = Graph {
                nodes: vec![
                    mk_n([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None, 0),
                    mk_n([0.015, 0.0, 0.0], [1.0, 0.0, 0.0], Some(0), 1),
                    mk_n([0.030, 0.0, 0.0], [1.0, 0.0, 0.0], Some(1), 2),
                ],
                edges: vec![[0, 1], [1, 2]],
                webs: Vec::new(),
                revision: 0,
            };
            let run_loop = |guard_kind: &str, rev: bool, n_steps: usize| -> Value {
                let g_use = if guard_kind == "cosserat_pos_and_roll_loop" { &g_c3 } else { &g_hd };
                let n_nod = g_use.nodes.len();
                let mut m = Mechanics::from_graph(g_use, [0.0; 3]);
                m.inspect_hd_frames(g_use);
                let eval_at = |k: usize| -> (Vec<[f64; 3]>, f64) {
                    let seg = (k * 4) / n_steps;
                    let s = ((k % (n_steps / 4)) as f64) / ((n_steps / 4) as f64);
                    if guard_kind == "p2_guard" {
                        let mut q = vec![
                            [0.0, 0.0, 0.0],
                            [0.015, 0.0, 0.0],
                            [0.030, 0.0, 0.0],
                            [0.015, 0.0, 0.015],
                        ];
                        let (phi_c, p_perp) = match seg {
                            0 => (0.25, 3.0e-6 * (1.0 - s)),
                            1 => (0.25 + 0.40 * s, 0.0),
                            2 => (0.65, 3.0e-6 * s),
                            _ => (0.65 - 0.40 * s, 3.0e-6),
                        };
                        let (sp, cp) = libm::sincos(phi_c);
                        q[2] = [0.015 + 0.015 * cp, 0.015 * sp, 0.002];
                        q[3] = [0.030, 0.0, p_perp];
                        (q, 0.0)
                    } else if guard_kind == "antipodal_guard" {
                        let mut q = vec![
                            [0.0, 0.0, 0.0],
                            [0.015, 0.0, 0.0],
                            [0.030, 0.0, 0.0],
                            [0.015, 0.0, 0.015],
                        ];
                        let (alpha, psi) = match seg {
                            0 => (0.004 * (1.0 - s), 0.0),
                            1 => (0.0, 0.40 * s),
                            2 => (0.004 * s, 0.40),
                            _ => (0.004, 0.40 * (1.0 - s)),
                        };
                        let (s_psi, c_psi) = libm::sincos(psi);
                        let (s_t, c_t) = libm::sincos(0.15);
                        let d_minus = [-c_t, s_t * s_psi, s_t * c_psi];
                        let raw_vh = [
                            d_minus[0],
                            d_minus[1] + alpha * 1.0,
                            d_minus[2] + alpha * 0.5,
                        ];
                        let vn = norm3(raw_vh);
                        q[2] = [
                            0.015 + 0.015 * raw_vh[0] / vn,
                            0.015 * raw_vh[1] / vn,
                            0.015 * raw_vh[2] / vn,
                        ];
                        q[3] = [0.015, 0.015 * s_psi, 0.015 * c_psi];
                        (q, 0.0)
                    } else {
                        let (alpha, psi_r, y_b) = match seg {
                            0 => (0.004 * (1.0 - s), 0.0, 0.003 * s),
                            1 => (0.0, 0.50 * s, 0.003),
                            2 => (0.004 * s, 0.50, 0.003 * (1.0 - s)),
                            _ => (0.004, 0.50 * (1.0 - s), 0.0),
                        };
                        let b_pt = [0.015, y_b, 0.0];
                        let bl = norm3(b_pt);
                        let e1 = [b_pt[0] / bl, b_pt[1] / bl, 0.0];
                        let d_base = [-e1[1], e1[0], 0.0];
                        let (sp, cp) = psi_r.sin_cos();
                        let d_psi = [cp * d_base[0], cp * d_base[1], sp];
                        let e3_psi = [-sp * d_base[0], -sp * d_base[1], cp];
                        let (st, ct) = 0.15f64.sin_cos();
                        let d_minus = [
                            -ct * e1[0] - st * d_psi[0],
                            -ct * e1[1] - st * d_psi[1],
                            -ct * e1[2] - st * d_psi[2],
                        ];
                        let t_in = [
                            -st * e1[0] + ct * d_psi[0],
                            -st * e1[1] + ct * d_psi[1],
                            -st * e1[2] + ct * d_psi[2],
                        ];
                        let raw_vh = [
                            d_minus[0] + alpha * (0.6 * t_in[0] + 0.8 * e3_psi[0]),
                            d_minus[1] + alpha * (0.6 * t_in[1] + 0.8 * e3_psi[1]),
                            d_minus[2] + alpha * (0.6 * t_in[2] + 0.8 * e3_psi[2]),
                        ];
                        let dn = norm3(raw_vh);
                        let q = vec![
                            [0.0, 0.0, 0.0],
                            b_pt,
                            [
                                b_pt[0] + 0.015 * raw_vh[0] / dn,
                                b_pt[1] + 0.015 * raw_vh[1] / dn,
                                0.015 * raw_vh[2] / dn,
                            ],
                        ];
                        (q, psi_r)
                    }
                };
                let idx_at = |step: usize| if rev { n_steps - step } else { step };
                let mut work = 0.0f64;
                let mut hd_cnt = 0u64;
                let mut fb_cnt = 0u64;
                let (mut prev, mut prev_psi) = eval_at(idx_at(0) % n_steps);
                for step in 1..=n_steps {
                    let k = idx_at(step);
                    let (cur, cur_psi) = eval_at(if k == n_steps { 0 } else { k });
                    for i in 0..n_nod {
                        for d in 0..3 {
                            m.pos[i][d] = 0.5 * (prev[i][d] + cur[i][d]);
                        }
                    }
                    if guard_kind == "cosserat_pos_and_roll_loop" {
                        m.set_cosserat_edge_roll(g_use, 0, 0.5 * (prev_psi + cur_psi));
                    }
                    let (used_reg, _, f, f_psi) = m.eval_hinge_potential_and_force_with_spin(g_use, 0, 0.15);
                    if used_reg { hd_cnt += 1; } else { fb_cnt += 1; }
                    for i in 0..n_nod {
                        for d in 0..3 {
                            work += f[i][d] * (cur[i][d] - prev[i][d]);
                        }
                    }
                    if guard_kind == "cosserat_pos_and_roll_loop" {
                        work += f_psi * (cur_psi - prev_psi);
                    }
                    prev = cur;
                    prev_psi = cur_psi;
                }
                assert!(hd_cnt >= 50 && fb_cnt >= 50, "{guard_kind} n={n_steps} rev={rev} expected >= 50 regular & fallback steps, got hd={hd_cnt} fb={fb_cnt}");
                json!({
                    "guard_kind": guard_kind,
                    "rev": rev,
                    "steps": n_steps,
                    "hd_eval_steps": hd_cnt,
                    "fallback_eval_steps": fb_cnt,
                    "closed_loop_work": work,
                })
            };
            let mut band_max_fd = 0.0f64;
            for &p2_z in &[5.0e-8, 1.06e-6, 3.0e-6] {
                let mut m_fd = Mechanics::from_graph(&g_hd, [0.0; 3]);
                m_fd.inspect_hd_frames(&g_hd);
                m_fd.pos[2] = [0.025, 0.008, 0.004];
                m_fd.pos[3] = [0.030, 0.0, p2_z];
                let base_p = m_fd.pos.clone();
                let (_, _, f_vec, _) = m_fd.eval_hinge_potential_and_force_with_spin(&g_hd, 0, 0.15);
                let fn_max = (0..4).map(|i| norm3(f_vec[i])).fold(0.0f64, f64::max).max(1e-12);
                let eps = 1e-10;
                for i in 0..4 {
                    for d in 0..3 {
                        m_fd.pos = base_p.clone();
                        m_fd.pos[i][d] += eps;
                        let (_, vp, _, _) = m_fd.eval_hinge_potential_and_force_with_spin(&g_hd, 0, 0.15);
                        m_fd.pos = base_p.clone();
                        m_fd.pos[i][d] -= eps;
                        let (_, vm, _, _) = m_fd.eval_hinge_potential_and_force_with_spin(&g_hd, 0, 0.15);
                        band_max_fd = band_max_fd.max((f_vec[i][d] - (-(vp - vm) / (2.0 * eps))).abs() / fn_max);
                    }
                }
            }
            let mut rows = Vec::new();
            for kind in ["p2_guard", "antipodal_guard", "cosserat_pos_and_roll_loop"] {
                for &n_st in &[4000usize, 8000] {
                    for &rev in &[false, true] {
                        rows.push(run_loop(kind, rev, n_st));
                    }
                }
            }
            json!({ "band_max_fd": band_max_fd, "loops": rows })
        };

        // 4. snap32 contact-work closure (64 ticks across ALL alive non-anchored submerged motile multi-node orgs).
        let snap32_audit = {
            let mut n_hist: BTreeMap<usize, usize> = BTreeMap::new();
            let mut n_le_8 = 0usize;
            let mut n_gt_8 = 0usize;
            let mut tick1_prelift_pen = 0usize;
            let mut post_tick1_neg_clr = 0usize;
            let mut feasible_work_j = 0.0f64;
            let mut tick1_lifted_work_j = 0.0f64;
            let mut max_pos_feasible_work = 0.0f64;
            let mut max_pen_m = 0.0f64;
            let mut rt_fb = 0u64;
            let mut tot_hd_anti = 0u64;
            let mut tot_hd_anti_rows = 0u64;
            let mut tot_hd_blend = 0u64;
            let mut tot_hd_blend_rows = 0u64;
            let mut tot_hd_z_g = 0u64;
            let mut tot_hd_z_u = 0u64;
            let mut tot_coss_anti = 0u64;
            let mut tot_coss_anti_rows = 0u64;
            let mut tot_coss_none = 0u64;
            let mut tot_dropped_zero_inv_d = 0u64;
            let mut fb_events: Vec<serde_json::Value> = Vec::new();
            let mut any_nan = false;

            let t0 = Instant::now();
            for &o in &motile_orgs {
                let Some(site) = w.geo.site(o.cell, w.tick) else { continue };
                let sl = w.geo.sea_level_m(w.tick);
                let elev = site.elevation_m;
                let ag = active_graph(o);
                let mut m = build_mech(o, &ag, 0.0);
                let n_m = ag.nodes.len();
                *n_hist.entry(n_m).or_default() += 1;
                if n_m <= 8 { n_le_8 += 1; } else { n_gt_8 += 1; }
                let cur_uv = w.geo.ocean_current_uv(o.cell);
                let env_s = StepEnv {
                    water: MediumProps::water(),
                    air: MediumProps::air(0.6),
                    sea_level_m: sl,
                    ground_z_m: elev,
                    ground_mu: 0.0,
                    gravity_ms2: 9.81,
                    current: [cur_uv[0], cur_uv[1], 0.0],
                    wind: [0.0; 3],
                };
                let cpg = o.cpg.outputs;
                let fb0 = m.hd_runtime_fallbacks;
                for tick in 0..64 {
                    let pre_pen = elev.is_finite()
                        && (0..n_m).any(|i| m.pos[i][2] < elev + m.radii[i]);
                    if tick == 0 && pre_pen {
                        tick1_prelift_pen += 1;
                    }
                    let fb_tick0 = m.hd_runtime_fallbacks;
                    let mut aud = GroundedStepAudit::default();
                    let _ = m.step_3d_driven_proto3_with_k(
                        &ag, &cpg, 1.0, o.cpg.turn, &env_s, 2, Some(&mut aud),
                    );
                    tot_hd_anti += aud.hd_antipode_chord_events;
                    tot_hd_anti_rows += aud.hd_antipode_chord_rows;
                    tot_hd_blend += aud.hd_blended_single_events;
                    tot_hd_blend_rows += aud.hd_blended_single_rows;
                    tot_hd_z_g += aud.hd_zero_guarded_events;
                    tot_hd_z_u += aud.hd_zero_unguarded_events;
                    tot_coss_anti += aud.coss_antipode_chord_events;
                    tot_coss_anti_rows += aud.coss_antipode_chord_rows;
                    tot_coss_none += aud.coss_none_events;
                    tot_dropped_zero_inv_d += aud.hd_fallback_dropped_zero_inv_d;
                    let dfb = m.hd_runtime_fallbacks - fb_tick0;
                    if dfb > 0 && fb_events.len() < 64 {
                        fb_events.push(json!({
                            "id": o.id,
                            "tick": tick,
                            "n": n_m,
                            "webs": ag.webs.len(),
                            "gnd_sub": aud.grounded_substeps,
                            "dfb": dfb,
                            "hd_antipode_chord_events": aud.hd_antipode_chord_events,
                            "hd_antipode_chord_rows": aud.hd_antipode_chord_rows,
                            "hd_blended_single_events": aud.hd_blended_single_events,
                            "hd_blended_single_rows": aud.hd_blended_single_rows,
                            "hd_zero_guarded_events": aud.hd_zero_guarded_events,
                            "hd_zero_unguarded_events": aud.hd_zero_unguarded_events,
                            "coss_antipode_chord_events": aud.coss_antipode_chord_events,
                            "coss_antipode_chord_rows": aud.coss_antipode_chord_rows,
                            "coss_none_events": aud.coss_none_events,
                            "dropped_zero_inv_d": aud.hd_fallback_dropped_zero_inv_d,
                        }));
                    }
                    if !m.pos[..n_m].iter().all(|p| p.iter().all(|x| x.is_finite())) {
                        any_nan = true;
                    }
                    let min_clr = (0..n_m)
                        .map(|i| m.pos[i][2] - (elev + m.radii[i]))
                        .fold(f64::INFINITY, f64::min);
                    if min_clr < -1e-12 {
                        post_tick1_neg_clr += 1;
                    }
                    max_pen_m = max_pen_m.max(aud.final_max_pen_m);
                    if tick == 0 && pre_pen {
                        tick1_lifted_work_j += aud.contact_work_j;
                    } else {
                        feasible_work_j += aud.contact_work_j;
                        if aud.contact_work_j > max_pos_feasible_work {
                            max_pos_feasible_work = aud.contact_work_j;
                        }
                    }
                }
                rt_fb += m.hd_runtime_fallbacks - fb0;
            }
            assert_eq!(
                tot_hd_anti + tot_hd_blend + tot_hd_z_g + tot_hd_z_u + tot_coss_anti + tot_coss_none,
                rt_fb,
                "hd_fallback_breakdown mismatch"
            );
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            json!({
                "total_motile": motile_orgs.len(),
                "n_le_8": n_le_8,
                "n_gt_8": n_gt_8,
                "n_hist": n_hist,
                "tick1_prelift_penetrating_count": tick1_prelift_pen,
                "post_tick1_negative_clearance_count": post_tick1_neg_clr,
                "feasible_start_contact_work_j": feasible_work_j,
                "tick1_lifted_contact_work_j": tick1_lifted_work_j,
                "max_pos_tick_work_feasible_j": max_pos_feasible_work,
                "max_pen_m": max_pen_m,
                "hd_runtime_fallbacks": rt_fb,
                "hd_fallback_breakdown": {
                    "hd_antipode_chord_events": tot_hd_anti,
                    "hd_antipode_chord_rows": tot_hd_anti_rows,
                    "hd_blended_single_events": tot_hd_blend,
                    "hd_blended_single_rows": tot_hd_blend_rows,
                    "hd_zero_guarded_events": tot_hd_z_g,
                    "hd_zero_unguarded_events": tot_hd_z_u,
                    "coss_antipode_chord_events": tot_coss_anti,
                    "coss_antipode_chord_rows": tot_coss_anti_rows,
                    "coss_none_events": tot_coss_none,
                    "hd_fallback_dropped_zero_inv_d": tot_dropped_zero_inv_d,
                },
                "hd_fallback_events": fb_events,
                "any_nan": any_nan,
                "wall_ms_64t": wall_ms,
            })
        };

        // Helper for grounded zero-motor & constant-motor settles on ground_z_m = 0.
        let run_grounded = |o: &sim_life::Organism, ticks: usize, motor: f64, k_sweeps: usize, dry_mu: f64, mirror_x: bool| -> Value {
            let mut g = active_graph(o);
            if mirror_x {
                for nd in &mut g.nodes {
                    nd.rest[0] = -nd.rest[0];
                    nd.axis[0] = -nd.axis[0];
                }
                g.revision = g.revision.wrapping_add(1);
            }
            let mut m = Mechanics::from_graph(&g, [0.0; 3]);
            let (has3d, n_m, _) = m.inspect_hd_frames(&g);
            let mut z_orig_min = f64::INFINITY;
            for i in 0..n_m {
                z_orig_min = z_orig_min.min(m.pos[i][2] - m.radii[i]);
            }
            m.translate([0.0, 0.0, -z_orig_min]);
            let env = StepEnv {
                water: MediumProps::water(),
                air: MediumProps::air(0.6),
                sea_level_m: if dry_mu > 0.0 { -1.0 } else { 1.0 },
                ground_z_m: 0.0,
                ground_mu: dry_mu,
                gravity_ms2: 9.81,
                current: [0.0; 3],
                wind: [0.0; 3],
            };
            let net_weight_n = m.total_mass() * 9.81
                - m.total_buoyancy_n(env.water.rho, env.air.rho, env.sea_level_m, env.gravity_ms2);
            let any_hydro = g
                .nodes
                .iter()
                .any(|nd| nd.tissue[sim_life::development::tissue::HYDRO] > 0.15);
            let cpg = [motor; 8];
            let p_start = m.center();
            let mut max_tail_v = 0.0f64;
            let mut max_tail_vh = 0.0f64;
            let mut max_tail_vv = 0.0f64;
            let mut floor_impulse_tail = 0.0f64;
            let mut grounded_ticks_tail = 0u64;
            let mut finv = 0.0f64;
            let mut yaw_final = 0.0f64;
            let mut max_pen = 0.0f64;
            let mut max_cone = 0.0f64;
            let mut tot_work = 0.0f64;
            let fb0 = m.hd_runtime_fallbacks;
            for t in 0..ticks {
                let p_prev = m.center();
                let mut aud = GroundedStepAudit::default();
                let (_, y_opt, _, _, _) =
                    m.step_3d_driven_proto3_with_k(&g, &cpg, 1.0, 0.0, &env, k_sweeps, Some(&mut aud));
                let p_cur = m.center();
                let dp_com = sub3(p_cur, p_prev);
                let v_com = norm3(dp_com) / DT;
                let v_h = (dp_com[0] * dp_com[0] + dp_com[1] * dp_com[1]).sqrt() / DT;
                let v_v = dp_com[2].abs() / DT;
                if t >= ticks.saturating_sub(256) {
                    max_tail_v = max_tail_v.max(v_com);
                    max_tail_vh = max_tail_vh.max(v_h);
                    max_tail_vv = max_tail_vv.max(v_v);
                    if aud.grounded_substeps > 0 {
                        grounded_ticks_tail += 1;
                        floor_impulse_tail += m.last_contact_normal_n * DT;
                    }
                    tot_work += aud.contact_work_j;
                }
                max_pen = max_pen.max(aud.final_max_pen_m);
                max_cone = max_cone.max(aud.final_max_cone_violation);
                if t + 1 == ticks {
                    finv = v_com;
                    yaw_final = y_opt.unwrap_or(0.0);
                }
            }
            let z_final_min = (0..n_m).map(|i| m.pos[i][2] - m.radii[i]).fold(f64::INFINITY, f64::min);
            let z_final_max = (0..n_m).map(|i| m.pos[i][2] + m.radii[i]).fold(f64::NEG_INFINITY, f64::max);
            json!({
                "id": o.id,
                "n": n_m,
                "has_3d_rest": has3d,
                "n_edges": g.edges.len(),
                "n_webs": g.webs.len(),
                "any_hydro": any_hydro,
                "net_weight_n": net_weight_n,
                "z_final_min": z_final_min,
                "z_final_max": z_final_max,
                "k": k_sweeps,
                "motor": motor,
                "mirror_x": mirror_x,
                "disp_m": norm3(sub3(m.center(), p_start)),
                "finv_ms": finv,
                "max_tail_v_ms": max_tail_v,
                "max_tail_v_horiz_ms": max_tail_vh,
                "max_tail_v_vert_ms": max_tail_vv,
                "floor_impulse_last_256t": floor_impulse_tail,
                "grounded_ticks_last_256t": grounded_ticks_tail,
                "yaw_final": yaw_final,
                "max_pen_m": max_pen,
                "max_cone_viol": max_cone,
                "tail_work_j": tot_work,
                "runtime_fallbacks": m.hd_runtime_fallbacks - fb0,
            })
        };

        // 5a. canon_32
        let (_, canon_idxs) = sim_life::select_taxis_cohort_indices(&w.life.organisms);
        let mut canon_gt_1e8 = 0usize;
        let mut canon_max_v = 0.0f64;
        let mut canon_fb = 0u64;
        for &idx in &canon_idxs {
            let r = run_grounded(&w.life.organisms[idx], 4096, 0.0, 2, 0.0, false);
            let mv = r["max_tail_v_ms"].as_f64().unwrap();
            if mv > 1e-8 { canon_gt_1e8 += 1; }
            canon_max_v = canon_max_v.max(mv);
            canon_fb += r["runtime_fallbacks"].as_u64().unwrap();
        }

        // 5b. diverse_16 at 4096t & 8192t
        let mut seen_sigs: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
        let mut diverse_orgs: Vec<&sim_life::Organism> = Vec::new();
        for &target_id in &[940878u64, 940941, 940730, 955548] {
            if let Some(o) = motile_orgs.iter().copied().find(|o| o.id == target_id) {
                let sig = (o.nodes, o.graph.edges.len(), o.graph.webs.len(), usize::from(o.expr.muscle > 0.0));
                seen_sigs.insert(sig);
                diverse_orgs.push(o);
            }
        }
        for &o in &motile_orgs {
            if diverse_orgs.len() >= 16 { break; }
            let sig = (o.nodes, o.graph.edges.len(), o.graph.webs.len(), usize::from(o.expr.muscle > 0.0));
            if seen_sigs.insert(sig) {
                diverse_orgs.push(o);
            }
        }
        let mut div_gt_4k = 0usize;
        let mut div_gt_8k = 0usize;
        let mut div_neg_buoy_gt_8k = 0usize;
        let mut div_max_4k = 0.0f64;
        let mut div_max_8k = 0.0f64;
        let mut div_neg_buoy_max_8k = 0.0f64;
        let mut div_fb = 0u64;
        let mut div_details = Vec::new();
        for &o in &diverse_orgs {
            let r4 = run_grounded(o, 4096, 0.0, 2, 0.0, false);
            let r8 = run_grounded(o, 8192, 0.0, 2, 0.0, false);
            let mv4 = r4["max_tail_v_ms"].as_f64().unwrap();
            let mv8 = r8["max_tail_v_ms"].as_f64().unwrap();
            let nw = r8["net_weight_n"].as_f64().unwrap();
            if mv4 > 1e-8 { div_gt_4k += 1; }
            if mv8 > 1e-8 {
                div_gt_8k += 1;
                if nw > 0.0 {
                    div_neg_buoy_gt_8k += 1;
                }
            }
            if nw > 0.0 {
                div_neg_buoy_max_8k = div_neg_buoy_max_8k.max(mv8);
            }
            div_max_4k = div_max_4k.max(mv4);
            div_max_8k = div_max_8k.max(mv8);
            let rf = r8["runtime_fallbacks"].as_u64().unwrap();
            div_fb += rf;
            div_details.push(json!({
                "id": o.id,
                "n": r8["n"],
                "has_3d_rest": r8["has_3d_rest"],
                "n_edges": r8["n_edges"],
                "n_webs": r8["n_webs"],
                "any_hydro": r8["any_hydro"],
                "net_weight_n": nw,
                "z_final_4096_min": r4["z_final_min"],
                "z_final_8192_max": r8["z_final_max"],
                "finv_4096": r4["finv_ms"],
                "max_tail_v_4096": mv4,
                "finv_8192": r8["finv_ms"],
                "max_tail_v_8192": mv8,
                "max_tail_v_horiz_8192": r8["max_tail_v_horiz_ms"],
                "max_tail_v_vert_8192": r8["max_tail_v_vert_ms"],
                "floor_impulse_last_256t": r8["floor_impulse_last_256t"],
                "grounded_ticks_last_256t": r8["grounded_ticks_last_256t"],
                "runtime_fallbacks": rf,
            }));
        }

        // 5c. constant_motor_4096t on 940878, 940941, 940730 + 940878 mirror check
        let mut const_motor_res = Vec::new();
        for &tid in &[940878u64, 940941, 940730] {
            if let Some(o) = motile_orgs.iter().copied().find(|o| o.id == tid) {
                for &m_val in &[0.02, -0.02] {
                    const_motor_res.push(run_grounded(o, 4096, m_val, 2, 0.0, false));
                }
                if tid == 940878 {
                    const_motor_res.push(run_grounded(o, 4096, -0.02, 2, 0.0, true));
                    const_motor_res.push(run_grounded(o, 4096, 0.02, 2, 0.0, true));
                }
            }
        }

        // 5d. dry_land K=2 vs K=4 comparison under active oscillatory crawl (mu = 0.78, g = 9.81)
        let mut dry_k_cmp = Vec::new();
        for &o in diverse_orgs.iter().take(4) {
            let ag = active_graph(o);
            let run_crawl = |k_sw: usize| -> (f64, f64, f64, f64) {
                let mut m = Mechanics::from_graph(&ag, [0.0; 3]);
                let n_m = ag.nodes.len();
                let mut z_min = f64::INFINITY;
                for i in 0..n_m { z_min = z_min.min(m.pos[i][2] - m.radii[i]); }
                m.translate([0.0, 0.0, -z_min]);
                let env_d = StepEnv {
                    water: MediumProps::water(),
                    air: MediumProps::air(0.6),
                    sea_level_m: -1.0,
                    ground_z_m: 0.0,
                    ground_mu: 0.78,
                    gravity_ms2: 9.81,
                    current: [0.0; 3],
                    wind: [0.0; 3],
                };
                let p0 = m.center();
                let mut max_pen = 0.0f64;
                let mut max_cone = 0.0f64;
                let mut aud_work = 0.0f64;
                for t in 0..128 {
                    let ph = std::f64::consts::TAU * 2.5 * (t as f64) * DT;
                    let cpg: [f64; 8] = std::array::from_fn(|k| 0.55 * (ph - 0.7 * (k as f64)).sin());
                    let mut aud = GroundedStepAudit::default();
                    let _ = m.step_3d_driven_proto3_with_k(&ag, &cpg, 1.0, 0.0, &env_d, k_sw, Some(&mut aud));
                    max_pen = max_pen.max(aud.final_max_pen_m);
                    max_cone = max_cone.max(aud.final_max_cone_violation);
                    aud_work += aud.contact_work_j;
                }
                (norm3(sub3(m.center(), p0)), max_pen, max_cone, aud_work)
            };
            let (d2, p2, c2, w2) = run_crawl(2);
            let (d4, p4, c4, w4) = run_crawl(4);
            dry_k_cmp.push(json!({
                "id": o.id, "n": ag.nodes.len(), "disp_k2": d2, "disp_k4": d4,
                "rel_diff": if d4 > 1e-12 { (d2 - d4).abs() / d4 } else { (d2 - d4).abs() },
                "max_pen_k2": p2, "max_pen_k4": p4,
                "max_cone_k2": c2, "max_cone_k4": c4,
                "work_k2": w2, "work_k4": w4,
            }));
        }

        // 5e. drop_bounce_512t (from +0.02m clearance, vel = 0, g = 9.81, mu = 0)
        let mut drop_results = Vec::new();
        for &o in diverse_orgs.iter().take(2) {
            let ag = active_graph(o);
            let mut m = Mechanics::from_graph(&ag, [0.0; 3]);
            let n_m = ag.nodes.len();
            let mut z_min = f64::INFINITY;
            for i in 0..n_m { z_min = z_min.min(m.pos[i][2] - m.radii[i]); }
            m.translate([0.0, 0.0, -z_min + 0.02]);
            let env_d = StepEnv {
                water: MediumProps::water(),
                air: MediumProps::air(0.6),
                sea_level_m: 1.0,
                ground_z_m: 0.0,
                ground_mu: 0.0,
                gravity_ms2: 9.81,
                current: [0.0; 3],
                wind: [0.0; 3],
            };
            let net_w = m.total_mass() * 9.81 - m.total_buoyancy_n(1025.0, 1.225, 1.0, 9.81);
            let mut air_fn_t1 = 0.0;
            let mut tot_work = 0.0;
            let mut max_pen = 0.0f64;
            for t in 0..512 {
                let mut aud = GroundedStepAudit::default();
                let _ = m.step_3d_driven_proto3_with_k(&ag, &[0.0; 8], 0.0, 0.0, &env_d, 2, Some(&mut aud));
                if t == 0 { air_fn_t1 = m.last_contact_normal_n; }
                tot_work += aud.contact_work_j;
                max_pen = max_pen.max(aud.final_max_pen_m);
            }
            drop_results.push(json!({
                "id": o.id,
                "n": n_m,
                "airborne_fn_tick1": air_fn_t1,
                "total_contact_work_j": tot_work,
                "max_pen_m": max_pen,
                "final_fn_rel_err_pct": if net_w.abs() > 1e-12 {
                    100.0 * (m.last_contact_normal_n - net_w).abs() / net_w.abs()
                } else { 0.0 },
            }));
        }

        // 5f. vacuum_momentum_256t (rho=0, mu=0, g=0) across n_sub = 4, 8, 16 (h, h/2, h/4) with L_spin.
        let mut vac_results = Vec::new();
        for &tid in &[940878u64, 940941, 955548] {
            if let Some(o) = motile_orgs.iter().copied().find(|o| o.id == tid) {
                let ag = active_graph(o);
                let n_m = ag.nodes.len();
                for active in [false, true] {
                    for &n_sub in &[4usize, 8, 16] {
                        let mut m = Mechanics::from_graph(&ag, [0.0; 3]);
                        m.velocity.fill([0.0; 3]);
                        let env_v = StepEnv {
                            water: MediumProps::vacuum(),
                            air: MediumProps::vacuum(),
                            sea_level_m: 1e6,
                            ground_z_m: -1e6,
                            ground_mu: 0.0,
                            gravity_ms2: 0.0,
                            current: [0.0; 3],
                            wind: [0.0; 3],
                        };
                        let com0 = m.center();
                        let (l0_spin, _) = m.total_spin_angular_momentum(&ag);
                        let mut max_dp_lin = 0.0f64;
                        let mut max_com_disp_m = 0.0f64;
                        let mut max_dl = 0.0f64;
                        let mut peak_l_mag_sum = 0.0f64;
                        let fb0 = m.hd_runtime_fallbacks;
                        for t in 0..256 {
                            let cpg: [f64; 8] = if active {
                                let ph = std::f64::consts::TAU * 2.5 * (t as f64) * DT;
                                std::array::from_fn(|k| 0.45 * (ph - 0.7 * (k as f64)).sin())
                            } else {
                                [0.0; 8]
                            };
                            let turn = if active { 0.25 } else { 0.0 };
                            let _ = m.step_3d_driven_proto3_with_opts(
                                &ag, &cpg, 1.0, turn, &env_v, 2, n_sub, None,
                            );
                            let p_lin: [f64; 3] = (0..n_m).fold([0.0; 3], |acc, i| [
                                acc[0] + m.mass[i] * m.velocity[i][0],
                                acc[1] + m.mass[i] * m.velocity[i][1],
                                acc[2] + m.mass[i] * m.velocity[i][2],
                            ]);
                            let com = m.center();
                            max_dp_lin = max_dp_lin.max(norm3(p_lin));
                            max_com_disp_m = max_com_disp_m.max(norm3(sub3(com, com0)));
                            let (l_spin, l_spin_mag) = m.total_spin_angular_momentum(&ag);
                            let mut l = [l_spin[0] - l0_spin[0], l_spin[1] - l0_spin[1], l_spin[2] - l0_spin[2]];
                            let mut l_mag_sum = l_spin_mag;
                            for i in 0..n_m {
                                let r = sub3(m.pos[i], com);
                                let mv = [m.mass[i] * m.velocity[i][0], m.mass[i] * m.velocity[i][1], m.mass[i] * m.velocity[i][2]];
                                let li = cross3(r, mv);
                                l[0] += li[0];
                                l[1] += li[1];
                                l[2] += li[2];
                                l_mag_sum += norm3(li);
                            }
                            max_dl = max_dl.max(norm3(l));
                            peak_l_mag_sum = peak_l_mag_sum.max(l_mag_sum);
                        }
                        let max_dl_rel_pct = if peak_l_mag_sum > 1e-30 {
                            100.0 * max_dl / peak_l_mag_sum
                        } else {
                            0.0
                        };
                        vac_results.push(json!({
                            "id": tid,
                            "n": n_m,
                            "mode": if active { "active" } else { "passive" },
                            "n_sub": n_sub,
                            "max_dp_lin": max_dp_lin,
                            "max_com_disp_m": max_com_disp_m,
                            "max_dl": max_dl,
                            "peak_l_mag_sum": peak_l_mag_sum,
                            "max_dl_rel_pct": max_dl_rel_pct,
                            "runtime_fallbacks": m.hd_runtime_fallbacks - fb0,
                        }));
                    }
                }
            }
        }

        // 6. Slice-1 phototaxis arched unbranched chain diagnostic (`anguilliform_swimmer_fixture` with PHOTO=16000, n=6).
        let slice1_phototaxis_diag = {
            let mut g_sw = sim_life::development::anguilliform_swimmer_fixture();
            g_sw.loci[0].weights[0] = 16000;
            g_sw.loci[0].weights[3] = 16000;
            g_sw.loci[0].weights[4] = 12000;
            g_sw.loci[2].weights = [14000, 0, 0, 0, 0, 0, 0, 0];
            g_sw.loci[3].weights = [0, 14000, 0, 0, 0, 0, 0, 0];
            g_sw.loci[4].weights = [0, 0, 24000, 12000, 0, 0, 0, 0];
            let g_full = sim_life::development::develop(&g_sw, 1.0, 0.0);
            let n_s1 = 6.min(g_full.nodes.len());
            let mut g_s1 = g_full.clone();
            g_s1.nodes.truncate(n_s1);
            g_s1.edges.retain(|&[u, v]| usize::from(u) < n_s1 && usize::from(v) < n_s1);
            g_s1.webs.retain(|&[a, b, c]| usize::from(a) < n_s1 && usize::from(b) < n_s1 && usize::from(c) < n_s1);

            let mut m0 = Mechanics::default();
            m0.swim_pitched = sim_life::mechanics::rest_body_axis(&g_s1, n_s1)[2].abs() > 0.5;
            for _ in 0..n_s1 {
                m0.append_with_yaw(&g_s1, [0.0; 3], 0.0);
            }
            let rest_fwd = m0.cached_rest_forward_angle(&g_s1);
            m0.rotate_about_center_z(std::f64::consts::FRAC_PI_2 - rest_fwd);
            let c_init = m0.center();
            m0.translate([-c_init[0], -c_init[1], -1.5 - c_init[2]]);
            let turn_sign = m0.cached_turn_sign(&g_s1);
            let (has_3d_rest, n_m, infos) = m0.inspect_hd_frames(&g_s1);
            let frames_json: Vec<Value> = infos
                .iter()
                .map(|inf| {
                    json!({
                        "a": inf.a,
                        "b": inf.b,
                        "c": inf.c,
                        "unsigned_3d": inf.unsigned_3d,
                        "valid": inf.valid,
                        "is_dipole": inf.is_dipole,
                        "d1": inf.d1,
                        "d2": inf.d2,
                        "p2_rest": inf.p2_rest,
                        "lu_rest": inf.lu_rest,
                        "p2_over_lu": if inf.lu_rest > 0.0 { inf.p2_rest / inf.lu_rest } else { 0.0 },
                        "phi_rest": inf.phi_rest,
                    })
                })
                .collect();
            let rest_pos: Vec<[f64; 3]> = g_s1.nodes.iter().map(|nd| nd.rest).collect();

            let dev_rest_z_max = g_s1
                .nodes
                .iter()
                .map(|nd| nd.rest[2].abs())
                .fold(0.0f64, f64::max);
            const ARCH_Z: [f64; 6] = [0.0, 0.00060, 0.00165, 0.00309, 0.00487, 0.00693];
            let mut g_arch = g_s1.clone();
            for i in 0..n_s1 {
                g_arch.nodes[i].rest[2] = ARCH_Z[i];
            }
            g_arch.revision = g_arch.revision.wrapping_add(1);

            let coss_status = m0.inspect_cosserat_status(&g_s1);
            let mut runs = Vec::new();
            let mut mirror_runs = Vec::new();
            let wrap_pi = |a: f64| (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
            let mut m_mir_base = Mechanics::from_graph(&g_arch, [0.0; 3]);
            let (arch_3d, _, _) = m_mir_base.inspect_hd_frames(&g_arch);
            let _ = m_mir_base.eval_hinge_potential_and_force_with_spin(&g_arch, 0, 0.0);
            let (_, arch_coss_edges, _) = m_mir_base.inspect_cosserat_status(&g_arch);
            assert!(arch_3d && arch_coss_edges > 0, "arched mirror fixture must activate 3D Cosserat");
            let c_mir = m_mir_base.center();
            m_mir_base.translate([-c_mir[0], -c_mir[1], -1.5 - c_mir[2]]);
            for &grav in &[0.0f64, 9.81] {
                let env_s1 = StepEnv {
                    water: MediumProps::water(),
                    air: MediumProps::air(0.6),
                    sea_level_m: 0.0,
                    ground_z_m: -2.0,
                    ground_mu: 0.0,
                    gravity_ms2: grav,
                    current: [0.0; 3],
                    wind: [0.0; 3],
                };
                for &turn_cmd in &[0.5f64, 0.0, -0.5] {
                    let mut m = m0.clone();
                    let mut cpg = sim_life::brain::SegmentCpg::default();
                    let fb0 = m.hd_runtime_fallbacks;
                    let cl0 = m.substep_clamp_count;
                    let ge0 = m.substep_guard_entries;
                    let mut last_yaw = None;
                    for _ in 0..64 {
                        cpg.step_intero(0.8, 0.0, 0.5, DT);
                        let (_, y, _, _, _) = m.step_3d_driven_cpg_bounds(&g_s1, &cpg.outputs, 1.0, turn_cmd, &env_s1);
                        last_yaw = y;
                    }
                    runs.push(json!({
                        "gravity_ms2": grav,
                        "turn_cmd": turn_cmd,
                        "center_end": m.center(),
                        "yaw_end": last_yaw,
                        "hd_runtime_fallbacks": m.hd_runtime_fallbacks - fb0,
                        "substep_clamp_count": m.substep_clamp_count - cl0,
                        "substep_guard_entries": m.substep_guard_entries - ge0,
                        "pos_end": m.pos,
                    }));
                }

                // True finless explicitly-arched Y-reflected mirror pair (`mirror_about_plane(1)` + negated CPG + negated turn).
                let mut mp = m_mir_base.clone();
                let mut mn = m_mir_base.clone();
                mn.mirror_about_plane(1);
                let mut cpg_p = sim_life::brain::SegmentCpg::default();
                let mut cpg_n = sim_life::brain::SegmentCpg::default();
                let yp0 = mp.planar_yaw(&g_arch).expect("initial mirror +yaw");
                let yn0 = mn.planar_yaw(&g_arch).expect("initial mirror -yaw");
                let (mut yp, mut yn) = (yp0, yn0);
                for _ in 0..64 {
                    cpg_p.step_intero(0.8, 0.0, 0.5, DT);
                    cpg_n.step_intero(0.8, 0.0, 0.5, DT);
                    let cpg_neg: [f64; 8] = std::array::from_fn(|k| -cpg_n.outputs[k]);
                    let (_, y1, _, _, _) = mp.step_3d_driven_cpg_bounds(&g_arch, &cpg_p.outputs, 1.0, 0.5, &env_s1);
                    let (_, y2, _, _, _) = mn.step_3d_driven_cpg_bounds(&g_arch, &cpg_neg, 1.0, -0.5, &env_s1);
                    yp = y1.unwrap_or(yp);
                    yn = y2.unwrap_or(yn);
                }
                let mut max_mir_err = 0.0f64;
                for i in 0..n_s1 {
                    max_mir_err = max_mir_err.max(norm3(sub3(mn.pos[i], [mp.pos[i][0], -mp.pos[i][1], mp.pos[i][2]])));
                }
                let exc_p = wrap_pi(yp - yp0);
                let exc_n = wrap_pi(yn - yn0);
                mirror_runs.push(json!({
                    "gravity_ms2": grav,
                    "yaw0_pos": yp0,
                    "yaw0_neg": yn0,
                    "yaw_exc_pos": exc_p,
                    "yaw_exc_neg": exc_n,
                    "wrapped_yaw_exc_sum": wrap_pi(exc_p + exc_n),
                    "max_pos_mirror_err": max_mir_err,
                }));
            }
            let mut arch_causation_replay = Vec::new();
            let env_zero_g = StepEnv {
                water: MediumProps::water(),
                air: MediumProps::air(0.6),
                sea_level_m: 0.0,
                ground_z_m: -2.0,
                ground_mu: 0.0,
                gravity_ms2: 0.0,
                current: [0.0; 3],
                wind: [0.0; 3],
            };
            let body_pitch = |pos: &[[f64; 3]]| -> f64 {
                let dx = pos[0][0] - pos[n_s1 - 1][0];
                let dy = pos[0][1] - pos[n_s1 - 1][1];
                let dz = pos[0][2] - pos[n_s1 - 1][2];
                dz.atan2((dx * dx + dy * dy).sqrt())
            };
            for &arch_sign in &[1.0f64, 0.0, -1.0] {
                let mut g_case = g_s1.clone();
                for i in 0..n_s1 {
                    g_case.nodes[i].rest[2] = arch_sign * ARCH_Z[i];
                }
                g_case.revision = g_case.revision.wrapping_add(1);
                for &n_sub in &[4usize, 8] {
                    let mut m_c = Mechanics::from_graph(&g_case, [0.0; 3]);
                    let _ = m_c.eval_hinge_potential_and_force_with_spin(&g_case, 0, 0.0);
                    let cc = m_c.center();
                    m_c.translate([-cc[0], -cc[1], -1.5 - cc[2]]);
                    let c0 = m_c.center();
                    let p_init = body_pitch(&m_c.pos);
                    let mut cpg_r = sim_life::brain::SegmentCpg::default();
                    for _ in 0..64 {
                        cpg_r.step_intero(0.8, 0.0, 0.5, DT);
                        let _ = m_c.step_3d_driven_proto3_with_opts(
                            &g_case, &cpg_r.outputs, 1.0, 0.0, &env_zero_g, 2, n_sub, None,
                        );
                    }
                    let disp_m = norm3(sub3(m_c.center(), c0));
                    let p_end = body_pitch(&m_c.pos);
                    let dp = p_end - p_init;
                    arch_causation_replay.push(json!({
                        "arch_sign": arch_sign,
                        "n_sub": n_sub,
                        "disp_m": disp_m,
                        "head_pitch_deg": p_end.to_degrees(),
                        "delta_pitch_rad": dp,
                        "pitch_per_dist_rad_m": if disp_m > 1e-12 { dp / disp_m } else { 0.0 },
                    }));
                }
            }
            json!({
                "full_graph_nodes": g_full.nodes.len(),
                "active_nodes": n_m,
                "dev_rest_z_max": dev_rest_z_max,
                "swim_pitched": m0.swim_pitched,
                "has_3d_rest": has_3d_rest,
                "rest_fwd": rest_fwd,
                "turn_sign": turn_sign,
                "cosserat_active": {
                    "has_geom": coss_status.0,
                    "edges": coss_status.1,
                    "twists": coss_status.2,
                },
                "rest_pos": rest_pos,
                "edges": g_s1.edges,
                "hd_frames": frames_json,
                "traj_64t": runs,
                "mirror_pair_64t": mirror_runs,
                "arch_causation_replay": arch_causation_replay,
            })
        };

        let audit_out = json!({
            "pilot_fallback_census": pilot_census,
            "org_955548_planar_budget": budget_955548,
            "runtime_guard_closed_loop_work": loop_cross,
            "snap32_contact_work_64t": snap32_audit,
            "slice1_phototaxis_diag": slice1_phototaxis_diag,
            "grounded_cohorts": {
                "canon_32": {
                    "count": canon_idxs.len(),
                    "gt_1e8_count": canon_gt_1e8,
                    "max_tail_v_ms": canon_max_v,
                    "runtime_fallbacks": canon_fb,
                },
                "diverse_16": {
                    "count": diverse_orgs.len(),
                    "gt_1e8_4096": div_gt_4k,
                    "gt_1e8_8192": div_gt_8k,
                    "neg_buoyant_gt_1e8_8192": div_neg_buoy_gt_8k,
                    "max_tail_v_4096": div_max_4k,
                    "max_tail_v_8192": div_max_8k,
                    "neg_buoyant_max_tail_v_8192": div_neg_buoy_max_8k,
                    "runtime_fallbacks": div_fb,
                    "details": div_details,
                },
                "constant_motor_4096t": const_motor_res,
                "dry_land_k2_vs_k4": dry_k_cmp,
                "drop_bounce_512t": drop_results,
                "vacuum_momentum_256t": vac_results,
            }
        });
        let out_path = Path::new(r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch\m3c2a_audit.json");
        fs::write(out_path, serde_json::to_string_pretty(&audit_out).unwrap()).expect("write m3c2a_audit.json");
        println!("M3C2A_AUDIT_SUMMARY {}", serde_json::to_string_pretty(&audit_out).unwrap());
    }

    #[test]
    fn continue_pilot_cli_option_bool_flags_preserve_and_override() {
        let parse_cp = |extra: &[&str]| {
            let mut argv = vec!["verification", "continue-pilot", "--ckpt", "dummy.gnsz"];
            argv.extend_from_slice(extra);
            Args::try_parse_from(argv).expect("clap parse continue-pilot")
        };

        assert!(Args::try_parse_from([
            "verification",
            "continue-pilot",
            "--ckpt",
            "dummy.gnsz",
            "--disable-p1",
            "true",
        ])
        .is_err());

        let c_omit = parse_cp(&[]);
        match c_omit.mode {
            Mode::ContinuePilot {
                enable_intralocus_recomb,
                disable_p1,
                p2_eps,
                disable_p3,
                disable_optical_relief,
                use_projected_area_optical,
                enable_f2_same_layer_par,
                use_swept_contact_predation,
                use_non_interpenetrating_birth,
                use_age_expenditure_senescence,
                use_stock_dependent_sediment,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(enable_intralocus_recomb, None);
                assert_eq!(disable_p1, None);
                assert_eq!(p2_eps, None);
                assert_eq!(disable_p3, None);
                assert_eq!(disable_optical_relief, None);
                assert_eq!(use_projected_area_optical, None);
                assert_eq!(enable_f2_same_layer_par, None);
                assert_eq!(use_swept_contact_predation, None);
                assert_eq!(use_non_interpenetrating_birth, None);
                assert_eq!(use_age_expenditure_senescence, None);
                assert_eq!(use_stock_dependent_sediment, None);
                assert_eq!(use_settled_interoception, None);
                assert_eq!(disable_sh_linear_slip, None);
                assert_eq!(use_physical_modal_admission, None);
                assert_eq!(disable_fixed_rollout_candidates, None);
                assert_eq!(use_funded_target_slew, None);
            }
            _ => panic!("expected ContinuePilot"),
        }

        let c_bare = parse_cp(&[
            "--enable-intralocus-recomb",
            "--disable-p1",
            "--disable-p3",
            "--disable-optical-relief",
            "--use-projected-area-optical",
            "--enable-f2-same-layer-par",
            "--use-swept-contact-predation",
            "--use-non-interpenetrating-birth",
            "--use-age-expenditure-senescence",
            "--use-stock-dependent-sediment",
            "--use-settled-interoception",
            "--disable-sh-linear-slip",
            "--use-physical-modal-admission",
            "--disable-fixed-rollout-candidates",
            "--use-funded-target-slew",
        ]);
        match c_bare.mode {
            Mode::ContinuePilot {
                enable_intralocus_recomb,
                disable_p1,
                disable_p3,
                disable_optical_relief,
                use_projected_area_optical,
                enable_f2_same_layer_par,
                use_swept_contact_predation,
                use_non_interpenetrating_birth,
                use_age_expenditure_senescence,
                use_stock_dependent_sediment,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(enable_intralocus_recomb, Some(true));
                assert_eq!(disable_p1, Some(true));
                assert_eq!(disable_p3, Some(true));
                assert_eq!(disable_optical_relief, Some(true));
                assert_eq!(use_projected_area_optical, Some(true));
                assert_eq!(enable_f2_same_layer_par, Some(true));
                assert_eq!(use_swept_contact_predation, Some(true));
                assert_eq!(use_non_interpenetrating_birth, Some(true));
                assert_eq!(use_age_expenditure_senescence, Some(true));
                assert_eq!(use_stock_dependent_sediment, Some(true));
                assert_eq!(use_settled_interoception, Some(true));
                assert_eq!(disable_sh_linear_slip, Some(true));
                assert_eq!(use_physical_modal_admission, Some(true));
                assert_eq!(disable_fixed_rollout_candidates, Some(true));
                assert_eq!(use_funded_target_slew, Some(true));
            }
            _ => panic!("expected ContinuePilot"),
        }

        let c_true = parse_cp(&[
            "--enable-intralocus-recomb=true",
            "--disable-p1=true",
            "--disable-p3=true",
            "--disable-optical-relief=true",
            "--use-projected-area-optical=true",
            "--enable-f2-same-layer-par=true",
            "--use-swept-contact-predation=true",
            "--use-non-interpenetrating-birth=true",
            "--use-age-expenditure-senescence=true",
            "--use-stock-dependent-sediment=true",
            "--use-settled-interoception=true",
            "--disable-sh-linear-slip=true",
            "--use-physical-modal-admission=true",
            "--disable-fixed-rollout-candidates=true",
            "--use-funded-target-slew=true",
        ]);
        match c_true.mode {
            Mode::ContinuePilot {
                enable_intralocus_recomb,
                disable_p1,
                disable_p3,
                disable_optical_relief,
                use_projected_area_optical,
                enable_f2_same_layer_par,
                use_swept_contact_predation,
                use_non_interpenetrating_birth,
                use_age_expenditure_senescence,
                use_stock_dependent_sediment,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(enable_intralocus_recomb, Some(true));
                assert_eq!(disable_p1, Some(true));
                assert_eq!(disable_p3, Some(true));
                assert_eq!(disable_optical_relief, Some(true));
                assert_eq!(use_projected_area_optical, Some(true));
                assert_eq!(enable_f2_same_layer_par, Some(true));
                assert_eq!(use_swept_contact_predation, Some(true));
                assert_eq!(use_non_interpenetrating_birth, Some(true));
                assert_eq!(use_age_expenditure_senescence, Some(true));
                assert_eq!(use_stock_dependent_sediment, Some(true));
                assert_eq!(use_settled_interoception, Some(true));
                assert_eq!(disable_sh_linear_slip, Some(true));
                assert_eq!(use_physical_modal_admission, Some(true));
                assert_eq!(disable_fixed_rollout_candidates, Some(true));
                assert_eq!(use_funded_target_slew, Some(true));
            }
            _ => panic!("expected ContinuePilot"),
        }

        let c_false = parse_cp(&[
            "--enable-intralocus-recomb=false",
            "--disable-p1=false",
            "--disable-p3=false",
            "--disable-optical-relief=false",
            "--use-projected-area-optical=false",
            "--enable-f2-same-layer-par=false",
            "--use-swept-contact-predation=false",
            "--use-non-interpenetrating-birth=false",
            "--use-age-expenditure-senescence=false",
            "--use-stock-dependent-sediment=false",
            "--use-settled-interoception=false",
            "--disable-sh-linear-slip=false",
            "--use-physical-modal-admission=false",
            "--disable-fixed-rollout-candidates=false",
            "--use-funded-target-slew=false",
        ]);
        match c_false.mode {
            Mode::ContinuePilot {
                enable_intralocus_recomb,
                disable_p1,
                disable_p3,
                disable_optical_relief,
                use_projected_area_optical,
                enable_f2_same_layer_par,
                use_swept_contact_predation,
                use_non_interpenetrating_birth,
                use_age_expenditure_senescence,
                use_stock_dependent_sediment,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(enable_intralocus_recomb, Some(false));
                assert_eq!(disable_p1, Some(false));
                assert_eq!(disable_p3, Some(false));
                assert_eq!(disable_optical_relief, Some(false));
                assert_eq!(use_projected_area_optical, Some(false));
                assert_eq!(enable_f2_same_layer_par, Some(false));
                assert_eq!(use_swept_contact_predation, Some(false));
                assert_eq!(use_non_interpenetrating_birth, Some(false));
                assert_eq!(use_age_expenditure_senescence, Some(false));
                assert_eq!(use_stock_dependent_sediment, Some(false));
                assert_eq!(use_settled_interoception, Some(false));
                assert_eq!(disable_sh_linear_slip, Some(false));
                assert_eq!(use_physical_modal_admission, Some(false));
                assert_eq!(disable_fixed_rollout_candidates, Some(false));
                assert_eq!(use_funded_target_slew, Some(false));
            }
            _ => panic!("expected ContinuePilot"),
        }

        let pt = Args::try_parse_from(["verification", "pilot-taxis"])
            .expect("clap parse default pilot-taxis flags");
        match pt.mode {
            Mode::PilotTaxis {
                enable_intralocus_recomb,
                disable_p1,
                disable_p3,
                disable_optical_relief,
                use_projected_area_optical,
                enable_f2_same_layer_par,
                use_swept_contact_predation,
                use_non_interpenetrating_birth,
                use_age_expenditure_senescence,
                use_stock_dependent_sediment,
                use_unified_feeding_kernel,
                use_energetic_germination,
                use_prepaid_stroke_escrow,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(enable_intralocus_recomb, None);
                assert_eq!(disable_p1, None);
                assert_eq!(disable_p3, None);
                assert_eq!(disable_optical_relief, None);
                assert_eq!(use_projected_area_optical, None);
                assert_eq!(enable_f2_same_layer_par, None);
                assert_eq!(use_swept_contact_predation, None);
                assert_eq!(use_non_interpenetrating_birth, None);
                assert_eq!(use_age_expenditure_senescence, None);
                assert_eq!(use_stock_dependent_sediment, None);
                assert_eq!(use_unified_feeding_kernel, None);
                assert_eq!(use_energetic_germination, None);
                assert_eq!(use_prepaid_stroke_escrow, None);
                assert_eq!(use_settled_interoception, None);
                assert_eq!(disable_sh_linear_slip, None);
                assert_eq!(use_physical_modal_admission, None);
                assert_eq!(disable_fixed_rollout_candidates, None);
                assert_eq!(use_funded_target_slew, None);
            }
            _ => panic!("expected PilotTaxis"),
        }
        let pt_on = Args::try_parse_from([
            "verification",
            "pilot-taxis",
            "--use-age-expenditure-senescence",
            "--use-stock-dependent-sediment",
            "--use-unified-feeding-kernel",
            "--use-energetic-germination",
            "--use-prepaid-stroke-escrow",
            "--use-settled-interoception",
            "--disable-sh-linear-slip",
            "--use-physical-modal-admission",
            "--disable-fixed-rollout-candidates",
            "--use-funded-target-slew",
        ])
        .expect("clap parse pilot-taxis true flags");
        match pt_on.mode {
            Mode::PilotTaxis {
                use_age_expenditure_senescence,
                use_stock_dependent_sediment,
                use_unified_feeding_kernel,
                use_energetic_germination,
                use_prepaid_stroke_escrow,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(use_age_expenditure_senescence, Some(true));
                assert_eq!(use_stock_dependent_sediment, Some(true));
                assert_eq!(use_unified_feeding_kernel, Some(true));
                assert_eq!(use_energetic_germination, Some(true));
                assert_eq!(use_prepaid_stroke_escrow, Some(true));
                assert_eq!(use_settled_interoception, Some(true));
                assert_eq!(disable_sh_linear_slip, Some(true));
                assert_eq!(use_physical_modal_admission, Some(true));
                assert_eq!(disable_fixed_rollout_candidates, Some(true));
                assert_eq!(use_funded_target_slew, Some(true));
            }
            _ => panic!("expected PilotTaxis"),
        }
        let pt_off = Args::try_parse_from([
            "verification",
            "pilot-taxis",
            "--enable-intralocus-recomb=false",
            "--use-unified-feeding-kernel=false",
            "--use-energetic-germination=false",
            "--use-prepaid-stroke-escrow=false",
            "--use-settled-interoception=false",
            "--disable-sh-linear-slip=false",
            "--use-physical-modal-admission=false",
            "--disable-fixed-rollout-candidates=false",
            "--use-funded-target-slew=false",
        ])
        .expect("clap parse pilot-taxis false flags");
        match pt_off.mode {
            Mode::PilotTaxis {
                enable_intralocus_recomb,
                use_unified_feeding_kernel,
                use_energetic_germination,
                use_prepaid_stroke_escrow,
                use_settled_interoception,
                disable_sh_linear_slip,
                use_physical_modal_admission,
                disable_fixed_rollout_candidates,
                use_funded_target_slew,
                ..
            } => {
                assert_eq!(enable_intralocus_recomb, Some(false));
                assert_eq!(use_unified_feeding_kernel, Some(false));
                assert_eq!(use_energetic_germination, Some(false));
                assert_eq!(use_prepaid_stroke_escrow, Some(false));
                assert_eq!(use_settled_interoception, Some(false));
                assert_eq!(disable_sh_linear_slip, Some(false));
                assert_eq!(use_physical_modal_admission, Some(false));
                assert_eq!(disable_fixed_rollout_candidates, Some(false));
                assert_eq!(use_funded_target_slew, Some(false));
            }
            _ => panic!("expected PilotTaxis"),
        }
    }

    #[test]
    fn lineage_tracker_classifies_kinship_sexual_hybrids_spores_and_unknown() {
        let mut w0 = World::new(825).unwrap();
        let template = w0.life.organisms[0].clone();
        w0.life.organisms.clear();
        w0.life.spores.clear();

        let mk_org = |id: u64, parent: u64, second_parent: u64| {
            let mut o = template.clone();
            o.id = id;
            o.parent = parent;
            o.second_parent = second_parent;
            o
        };
        w0.life.organisms = vec![
            mk_org(10, 0, 0),   // Cohort Founder A
            mk_org(20, 0, 0),   // Cohort Founder B
            mk_org(21, 20, 0),  // Pre-t0 child of B (alive at w0, not in cohort_ids)
            mk_org(31, 900, 0), // Sibling 1 with dead pre-t0 parent 900
            mk_org(32, 900, 0), // Sibling 2 with dead pre-t0 parent 900
            mk_org(40, 0, 0),   // Non-cohort Founder C
        ];
        let mut sp = sim_life::DormantSpore {
            id: 50,
            parent: 10,
            orig_birth_tick: 10,
            generation: 1,
            cell: template.cell,
            position: template.position,
            genome: (*template.genome).clone(),
            biomass: 8,
            autotrophic_stock: 0.0,
            encyst_tick: 20,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 0,
            dismantled_struct_c: 0,
        };
        sp.id = 50;
        sp.parent = 10;
        sp.second_parent = 0;
        w0.life.spores.push(sp.clone());

        // Cousins 701 & 702 descended via dead intermediate parents 70 & 71 recorded in `lineage_log` only.
        w0.life.organisms.push(mk_org(701, 70, 0));
        w0.life.organisms.push(mk_org(702, 71, 0));
        w0.life.lineage_log.push_back(sim_life::LineageRecord {
            child_id: 70,
            parent_a: 600,
            parent_b: 0,
            birth_tick: 5,
            generation: 1,
            genome_hash: 1,
        });
        w0.life.lineage_log.push_back(sim_life::LineageRecord {
            child_id: 71,
            parent_a: 600,
            parent_b: 0,
            birth_tick: 6,
            generation: 1,
            genome_hash: 1,
        });

        // Legacy partial second_parent=0 records (living organism 801 and dormant spore 802)
        // must merge their known second_parent (820) from `lineage_log` rather than keeping (810, 0).
        w0.life.organisms.push(mk_org(810, 0, 0));
        w0.life.organisms.push(mk_org(820, 0, 0));
        w0.life.organisms.push(mk_org(821, 820, 0));
        w0.life.organisms.push(mk_org(801, 810, 0));
        w0.life.lineage_log.push_back(sim_life::LineageRecord {
            child_id: 801,
            parent_a: 810,
            parent_b: 820,
            birth_tick: 8,
            generation: 2,
            genome_hash: 2,
        });
        let mut sp802 = sp.clone();
        sp802.id = 802;
        sp802.parent = 810;
        sp802.second_parent = 0;
        w0.life.spores.push(sp802);
        w0.life.lineage_log.push_back(sim_life::LineageRecord {
            child_id: 802,
            parent_a: 810,
            parent_b: 820,
            birth_tick: 9,
            generation: 2,
            genome_hash: 3,
        });

        let cohort_ids: std::collections::BTreeSet<u64> = [10, 20].into_iter().collect();
        let mut tracker = LineageTracker::new(&w0, &cohort_ids);
        assert_eq!(
            tracker.cohort_roots,
            [10u64, 20u64].into_iter().collect()
        );

        assert!(tracker.on_birth(22, 20, 0));   // Child of cohort B
        assert!(tracker.on_birth(23, 22, 0));   // Grandchild of cohort B
        assert!(tracker.on_birth(12, 10, 20));  // Sexual hybrid {10, 20}
        assert!(!tracker.on_birth(41, 40, 0));  // Child of non-cohort C
        assert!(!tracker.on_birth(51, 50, 0));  // Child of spore 50 (parent 10, not cohort 10 directly)
        assert!(!tracker.on_birth(803, 802, 0)); // Child of legacy-merged dormant spore 802

        assert!(tracker.is_cohort_descendant(22));
        assert!(tracker.is_cohort_descendant(23));
        assert!(tracker.is_cohort_descendant(12));
        assert!(!tracker.is_cohort_descendant(10));
        assert!(!tracker.is_cohort_descendant(20));
        assert!(!tracker.is_cohort_descendant(21));
        assert!(!tracker.is_cohort_descendant(41));
        assert!(!tracker.is_cohort_descendant(51));

        // Founder A biting Founder B's child/descendant is External (previously misclassified!)
        assert_eq!(tracker.classify_bite(10, 21), BiteKinship::External);
        assert_eq!(tracker.classify_bite(10, 22), BiteKinship::External);
        // Direct biological parent (asexual, sexual, and legacy-merged second parent 820 -> 801)
        assert_eq!(tracker.classify_bite(20, 22), BiteKinship::BiologicalParent);
        assert_eq!(tracker.classify_bite(10, 12), BiteKinship::BiologicalParent);
        assert_eq!(tracker.classify_bite(20, 12), BiteKinship::BiologicalParent);
        assert_eq!(tracker.classify_bite(820, 801), BiteKinship::BiologicalParent);
        // Same lineage non-parent: spore child, hybrid intersection, uncle/nephew, dead-parent sibs, lineage_log cousins, merged spore child
        assert_eq!(tracker.classify_bite(10, 51), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(51, 12), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(21, 23), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(31, 32), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(12, 22), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(701, 702), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(801, 821), BiteKinship::SameLineageNonParent);
        assert_eq!(tracker.classify_bite(820, 803), BiteKinship::SameLineageNonParent);
        // Sexual hybrid vs unrelated lineage is External
        assert_eq!(tracker.classify_bite(12, 41), BiteKinship::External);
        // Unknown attacker or prey IDs
        assert_eq!(tracker.classify_bite(999_999, 22), BiteKinship::UnknownAncestry);
        assert_eq!(tracker.classify_bite(10, 999_999), BiteKinship::UnknownAncestry);
    }

    #[test]
    fn d5b_funnel_stage4_and_any_paid_outcome_isolation() {
        let mut w0 = World::new(825).unwrap();
        let template = w0.life.organisms[0].clone();
        w0.life.organisms.clear();
        w0.life.spores.clear();
        let mut tracker = D5bFunnelTracker::new(&w0);
        let cell = 10usize;

        // Tick 1: post-t0 Stage-1 organism 201 enters as `nodes = 2` (Stage 1 only, not yet S3).
        let mut w = w0.clone();
        let mut o201 = make_stage1_swimmer(&template, 201, 1, 1, cell);
        o201.nodes = 2;
        w.life.organisms = vec![o201.clone()];
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 201,
            parent_a: 1,
            parent_b: 0,
            mass_a: 32,
            mass_b: 0,
            child_stage1: true,
            ..Default::default()
        });
        tracker.observe_tick(&w, 1);

        // Tick 2: executes a non-Stage-3 paid stroke (nodes = 2, paid_uj = 300), suffers cap-denial, THEN reproduces child 202.
        w.life.last_step_births.clear();
        w.life.last_step_paid_strokes.clear();
        w.life.last_step_cap_denied.clear();
        w.life.last_step_lifecycle_stages.clear();
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 201,
            paid_uj: 300,
            nodes: 2,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: true,
            l_turn: false,
        });
        w.life.last_step_cap_denied.push(201);
        let child202 = make_stage1_swimmer(&template, 202, 201, 2, cell);
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 202,
            parent_a: 201,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            ..Default::default()
        });
        o201.nodes = 3;
        w.life.organisms = vec![o201.clone(), child202.clone()];
        tracker.observe_tick(&w, 2);

        // Tick 3: matures and executes a valid Stage-4 paid stroke (nodes = 3, paid_uj = 120), no later birth/cap denial.
        w.life.last_step_births.clear();
        w.life.last_step_paid_strokes.clear();
        w.life.last_step_cap_denied.clear();
        w.life.last_step_lifecycle_stages.clear();
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 201,
            paid_uj: 120,
            nodes: 3,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: true,
            l_turn: false,
        });
        tracker.observe_tick(&w, 3);

        let out = tracker.finalize(&w, 3);
        assert_eq!(out["stage4_outcomes"]["paid_strokes_sum"].as_u64(), Some(1));
        assert_eq!(out["stage4_outcomes"]["paid_stroke_uj_sum"].as_i64(), Some(120));
        assert_eq!(
            out["stage4_outcomes"]["reproduced_after_stroke_count"].as_u64(),
            Some(0)
        );
        assert_eq!(
            out["stage4_outcomes"]["saw_cap_denied_stroke_count"].as_u64(),
            Some(0)
        );
        assert_eq!(out["any_paid_outcomes"]["paid_strokes_sum"].as_u64(), Some(2));
        assert_eq!(out["any_paid_outcomes"]["paid_stroke_uj_sum"].as_i64(), Some(420));
        assert_eq!(
            out["any_paid_outcomes"]["reproduced_after_stroke_count"].as_u64(),
            Some(1)
        );
        assert_eq!(out["any_paid_outcomes"]["saw_cap_denied_stroke_count"].as_u64(), Some(1));
    }

    #[test]
    fn stage_c1b_observers_attribute_hazards_and_disclosure() {
        let args_c1c = Args::try_parse_from([
            "verification",
            "continue-pilot",
            "--ckpt",
            "dummy.gnsz",
            "--actuator-mode",
            "focal-off",
            "--focal-cohort",
            "assay",
            "--causal-fork",
            "--save-mid-ckpt",
            "mid.gnsz",
        ])
        .expect("parse stage-c1c continue-pilot flags");
        match args_c1c.mode {
            Mode::ContinuePilot {
                actuator_mode,
                focal_cohort,
                causal_fork,
                save_mid_ckpt,
                ..
            } => {
                assert_eq!(actuator_mode.as_deref(), Some("focal-off"));
                assert_eq!(focal_cohort.as_deref(), Some("assay"));
                assert!(causal_fork);
                assert_eq!(save_mid_ckpt.as_deref(), Some(Path::new("mid.gnsz")));
            }
            _ => panic!("expected ContinuePilot"),
        }
        assert_eq!(
            FocalActuatorMode::parse("background-off").ok(),
            Some(FocalActuatorMode::BackgroundOff)
        );
        assert!(FocalActuatorMode::parse("invalid").is_err());

        let args_omit = Args::try_parse_from(["verification", "continue-pilot", "--ckpt", "dummy.gnsz"])
            .expect("omit disable-actuators");
        match args_omit.mode {
            Mode::ContinuePilot {
                disable_actuators,
                causal_fork,
                ..
            } => {
                assert_eq!(disable_actuators, None);
                assert!(!causal_fork);
            }
            _ => panic!("expected ContinuePilot"),
        }
        for (argv, exp_da, exp_cf) in [
            (
                vec!["verification", "continue-pilot", "--ckpt", "dummy.gnsz", "--disable-actuators"],
                Some(true),
                false,
            ),
            (
                vec![
                    "verification",
                    "continue-pilot",
                    "--ckpt",
                    "dummy.gnsz",
                    "--disable-actuators=true",
                    "--causal-fork",
                ],
                Some(true),
                true,
            ),
            (
                vec![
                    "verification",
                    "continue-pilot",
                    "--ckpt",
                    "dummy.gnsz",
                    "--disable-actuators=false",
                ],
                Some(false),
                false,
            ),
        ] {
            let parsed = Args::try_parse_from(argv).expect("parse continue-pilot actuator flags");
            match parsed.mode {
                Mode::ContinuePilot {
                    disable_actuators,
                    causal_fork,
                    ..
                } => {
                    assert_eq!(disable_actuators, exp_da);
                    assert_eq!(causal_fork, exp_cf);
                }
                _ => panic!("expected ContinuePilot"),
            }
        }

        let mut w = World::new(CANONICAL_SEED).expect("world");
        let template = w.life.organisms[0].clone();
        let cell = template.cell;
        let mut org_6p = template.clone();
        org_6p.id = 9001;
        org_6p.nodes = 6;
        org_6p.birth_tick = 10;
        org_6p.biomass = 200;
        w.life.organisms = vec![org_6p];
        w.life.spores.push(sim_life::DormantSpore {
            id: 9002,
            parent: 9001,
            orig_birth_tick: 5,
            generation: 2,
            cell,
            position: template.position,
            genome: (*template.genome).clone(),
            biomass: 40,
            autotrophic_stock: 0.0,
            encyst_tick: 15,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 15,
            dismantled_struct_c: 0,
        });

        let mut haz = NodeBucketHazardObserver::default();
        haz.observe_pre_step(&w);
        w.last_step_deaths.clear();
        w.life.last_step_births.clear();
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 9003,
            parent_a: 9001,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            ..Default::default()
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 110,
            id: 9001,
            cell,
            cause: protocol::DeathCause::Senescence,
            biomass: 200,
            mineral_fraction: 0.0,
            fossil: template.fossil_summary(110, false),
            fixed: 10,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 110,
            id: 9002,
            cell,
            cause: protocol::DeathCause::Senescence,
            biomass: 40,
            mineral_fraction: 0.0,
            fossil: template.fossil_summary(110, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 110,
            id: 9003,
            cell,
            cause: protocol::DeathCause::AtpStarvation,
            biomass: 16,
            mineral_fraction: 0.0,
            fossil: template.fossil_summary(110, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 110,
            id: 99999,
            cell,
            cause: protocol::DeathCause::Thermal,
            biomass: 10,
            mineral_fraction: 0.0,
            fossil: template.fossil_summary(110, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });
        haz.observe_post_step(&w);
        let hj = haz.to_json();
        assert_eq!(hj["buckets"]["6+"]["org_ticks"].as_u64(), Some(1));
        assert_eq!(hj["buckets"]["6+"]["senescence_deaths"].as_u64(), Some(1));
        assert_eq!(
            hj["buckets"]["6+"]["mean_age_at_senescence_ticks"].as_f64(),
            Some(100.0)
        );
        assert!(hj["buckets"]["2"]["hazard_per_10k_org_ticks"].is_null());
        assert!(hj["buckets"]["3..5"]["hazard_per_10k_org_ticks"].is_null());
        assert_eq!(hj["buckets"]["1"]["total_deaths"].as_u64(), Some(1));
        assert_eq!(
            hj["buckets"]["1"]["deaths_by_cause"]["AtpStarvation"].as_u64(),
            Some(1)
        );
        assert!(hj["buckets"]["1"]["hazard_per_10k_org_ticks"].is_null());
        assert_eq!(hj["dormant_spores"]["spore_ticks"].as_u64(), Some(1));
        assert_eq!(hj["dormant_spores"]["total_deaths"].as_u64(), Some(1));
        assert_eq!(hj["dormant_spores"]["senescence_deaths"].as_u64(), Some(1));
        assert_eq!(hj["unattributed_deaths"].as_u64(), Some(1));

        // Turn-weight-only paid stroke still increments paid_without_drive_weight_orgs while
        // leaving rollout_only_paid_stroke_orgs at 0, and truncation flags are disclosed.
        let mut w_trk = World::new(CANONICAL_SEED).expect("world");
        w_trk.life.organisms.truncate(1);
        w_trk.life.organisms[0].id = 501;
        let t_org = w_trk.life.organisms[0].clone();
        let mut trk = D5bFunnelTracker::new(&w_trk);
        w_trk.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 502,
            parent_a: 501,
            parent_b: 0,
            mass_a: 16,
            mass_b: 0,
            child_stage1: true,
            ..Default::default()
        });
        let mut c502 = t_org.clone();
        c502.id = 502;
        c502.parent = 501;
        c502.nodes = 3;
        w_trk.life.organisms.push(c502);
        trk.observe_tick(&w_trk, 1);
        w_trk.life.last_step_births.clear();
        w_trk.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 502,
            paid_uj: 50,
            nodes: 3,
            anchored: false,
            muscle_ge_008: true,
            neural_gt_002: true,
            l_drive: false,
            l_turn: true,
        });
        trk.observe_tick(&w_trk, 2);
        let f_out = trk.finalize(&w_trk, 2);
        assert_eq!(f_out["rollout_only_paid_stroke_orgs"].as_u64(), Some(0));
        assert_eq!(f_out["paid_without_drive_weight_orgs"].as_u64(), Some(1));
        assert_eq!(f_out["strict_stage4_records_cap"].as_u64(), Some(256));
        assert_eq!(f_out["strict_stage4_records_truncated"].as_bool(), Some(false));
        assert_eq!(f_out["strict_stage4_records_omitted"].as_u64(), Some(0));
        assert_eq!(f_out["any_paid_records_cap"].as_u64(), Some(256));
        assert_eq!(f_out["any_paid_records_truncated"].as_bool(), Some(false));
        assert_eq!(f_out["any_paid_records_omitted"].as_u64(), Some(0));
    }

    #[test]
    fn stage_c1c_observers_fractional_ancestry_and_1step_probe() {
        let mut w = World::new(CANONICAL_SEED).expect("world");
        let cell = w.life.organisms[0].cell;
        let g = sim_life::development::anguilliform_swimmer_fixture();
        let tmpl = w.life.organisms[0].clone();
        w.life.organisms.clear();
        let mut o_f = tmpl.clone();
        let graph = sim_life::development::develop(&g, 0.25, 0.0);
        o_f.id = 1001;
        o_f.nodes = 5.min(graph.nodes.len());
        o_f.graph = graph;
        o_f.genome = Box::new(g);
        o_f.expr.muscle = 0.7;
        o_f.expr.neural = 0.7;
        o_f.action_vec = [0.95, 0.1, 0.0, 0.0];
        o_f.cpg.amplitude = 0.9;
        o_f.biomass = 200;
        o_f.atp_uj = 2_000_000;
        o_f.position = [0.0, 0.0, -3.0];
        o_f.mechanics = sim_life::mechanics::Mechanics::default();
        o_f.refresh_biomech_cache();

        let mut o_bg = tmpl.clone();
        o_bg.id = 1002;
        o_bg.biomass = 100;
        o_bg.position = [1.5, 0.0, -3.0];

        w.life.organisms = vec![o_f, o_bg];

        let mut founders = BTreeSet::new();
        founders.insert(1001);
        let mut ca = CausalCohortAccum::new(&w, founders);
        let mut wd = WorldDiagObserver::default();

        // Matched 1-step probe shows nonzero mechanical displacement for stroking focal swimmer.
        let p = run_1step_matched_probe(&w, 0, &ca).expect("1step probe");
        assert_eq!(p["zero_drift_on"].as_bool(), Some(true));
        assert_eq!(p["zero_drift_off"].as_bool(), Some(true));
        assert!(
            p["mean_horiz_mech_disp_m"].as_f64().unwrap_or(0.0) > 0.0
                || p["focal_stroking_n"].as_u64() == Some(0),
            "unexpected probe output: {p}"
        );

        // Step-by-step ancestry, cap denial, anchor transition, and post-t0 active/dormant hazard test.
        let mut haz = NodeBucketHazardObserver::default();
        haz.observe_pre_step(&w);
        wd.observe_pre_step(&w);
        ca.observe_pre_step(&w);

        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 1003,
            parent_a: 1001,
            parent_b: 1002,
            mass_a: 16,
            mass_b: 16,
            child_stage1: true,
            ..Default::default()
        });
        let mut o_child = tmpl.clone();
        o_child.id = 1003;
        o_child.parent = 1001;
        o_child.second_parent = 1002;
        o_child.nodes = 3;
        o_child.biomass = 32;
        w.life.organisms.push(o_child);
        w.life.organisms[0].sessile_anchored = true; // 1001 formed anchor
        w.life.last_step_cap_denied.push(1001);
        w.life.last_step_cap_denied.push(1001);

        haz.observe_post_step(&w);
        wd.observe_post_step(&w, Some(&ca));
        ca.observe_post_step(&w);

        let sorted_ids = ca.take_clean_sorted_ids_if_dirty().expect("dirty after 1003 birth");
        assert_eq!(sorted_ids, vec![1001, 1003]);
        let snap1 = ca.snapshot_json(&w, None);
        assert_eq!(snap1["mixed_parent_descendants_born"].as_u64(), Some(1));
        assert_eq!(snap1["living_descendants"].as_u64(), Some(1));
        assert_eq!(snap1["living_desc_ancestry_sum"].as_f64(), Some(0.5));
        assert_eq!(snap1["unique_reproductive_parents"].as_u64(), Some(1));
        assert_eq!(snap1["unique_cap_denied_candidates"].as_u64(), Some(1));
        assert_eq!(snap1["total_cap_denied_events"].as_u64(), Some(2));
        let wdj1 = wd.to_json(&w);
        assert_eq!(wdj1["anchors_formed"].as_u64(), Some(1));

        // Put child 1003 into a dormant spore for 1 tick, then record senescence death.
        w.life.last_step_births.clear();
        w.life.last_step_cap_denied.clear();
        let c_sp = w.life.organisms.pop().unwrap();
        w.life.spores.push(sim_life::DormantSpore {
            id: c_sp.id,
            parent: c_sp.parent,
            orig_birth_tick: 1,
            generation: 2,
            cell,
            position: c_sp.position,
            genome: (*c_sp.genome).clone(),
            biomass: c_sp.biomass,
            autotrophic_stock: 0.0,
            encyst_tick: 1,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
            second_parent: c_sp.second_parent,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 1,
            dismantled_struct_c: 0,
        });
        haz.observe_pre_step(&w);
        w.life.organisms.push(c_sp);
        w.life.spores.clear();
        haz.observe_pre_step(&w);
        w.last_step_deaths.push(sim_life::DeathRecord {
            tick: 10,
            id: 1003,
            cell,
            cause: protocol::DeathCause::Senescence,
            biomass: 32,
            mineral_fraction: 0.0,
            fossil: tmpl.fossil_summary(10, false),
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });
        haz.observe_post_step(&w);
        let hj = haz.to_json();
        assert_eq!(hj["buckets"]["3..5"]["post_t0_born_senescence_count"].as_u64(), Some(1));
        assert_eq!(hj["buckets"]["3..5"]["mean_lifetime_active_ticks_post_t0_born"].as_f64(), Some(1.0));
        assert_eq!(hj["buckets"]["3..5"]["mean_lifetime_dormant_ticks_post_t0_born"].as_f64(), Some(1.0));
    }

    #[test]
    fn stage_c1c_persistence_observers_wake_ledger_and_fixed_ids() {
        let parsed = Args::try_parse_from([
            "verification",
            "continue-pilot",
            "--ckpt",
            "dummy.gnsz",
            "--extra-ticks",
            "16384",
            "--save-ckpt-at",
            "12288=C:\\tmp\\ckpt_52288.gnsz",
            "--save-ckpt-at",
            "16384=C:\\tmp\\ckpt_56384.gnsz",
            "--observe-ids",
            "78372,84733,84799",
        ])
        .expect("parse stage-c1c persistence CLI flags");
        match parsed.mode {
            Mode::ContinuePilot {
                extra_ticks,
                save_ckpt_at,
                observe_ids,
                ..
            } => {
                let m = parse_save_ckpt_at(&save_ckpt_at, extra_ticks).expect("save_ckpt_at map");
                assert_eq!(m.get(&12288).map(|p| p.as_path()), Some(Path::new("C:\\tmp\\ckpt_52288.gnsz")));
                assert_eq!(m.get(&16384).map(|p| p.as_path()), Some(Path::new("C:\\tmp\\ckpt_56384.gnsz")));
                let ids = parse_observe_ids(observe_ids.as_deref()).expect("observe_ids set");
                assert_eq!(ids, BTreeSet::from([78372u64, 84733, 84799]));
            }
            _ => panic!("expected ContinuePilot"),
        }
        assert!(parse_save_ckpt_at(&["0=bad.gnsz".to_string()], 16384).is_err());
        assert!(parse_save_ckpt_at(&["missing_eq.gnsz".to_string()], 16384).is_err());
        assert!(parse_save_ckpt_at(&["12288=a.gnsz".to_string(), "12288=b.gnsz".to_string()], 16384).is_err());
        assert!(parse_observe_ids(Some("78372,abc")).is_err());
        assert!(parse_observe_ids(Some("")).is_err());

        let mut w = World::new(CANONICAL_SEED).expect("world");
        let cell = w.life.organisms[0].cell % CELLS;
        let g = sim_life::development::anguilliform_swimmer_fixture();
        let tmpl = w.life.organisms[0].clone();
        w.life.organisms.clear();
        w.life.spores.clear();

        // Active founder 2001 (tier-1 eligible) + dormant founder 2002 (pre-existing fixed=10, ingested=5).
        let graph = sim_life::development::develop(&g, 0.25, 0.0);
        let mut o_f1 = tmpl.clone();
        o_f1.id = 2001;
        o_f1.cell = cell;
        o_f1.nodes = 5.min(graph.nodes.len());
        o_f1.graph = graph.clone();
        o_f1.genome = Box::new(g.clone());
        o_f1.expr.muscle = 0.65;
        o_f1.expr.neural = 0.55;
        o_f1.expr.photo = 0.40;
        o_f1.action_vec = [0.8, 0.0, 0.0, 0.0];
        o_f1.biomass = 80;
        o_f1.fixed = 40;
        o_f1.ingested = 12;
        assert!(is_tier1_eligible(&o_f1));

        let mut o_f2_proto = o_f1.clone();
        o_f2_proto.id = 2002;
        o_f2_proto.nodes = 4.min(graph.nodes.len());
        o_f2_proto.biomass = 56;
        o_f2_proto.fixed = 10;
        o_f2_proto.ingested = 5;
        o_f2_proto.expr.photo = 0.0;
        o_f2_proto.expr.gut = 0.25;
        o_f2_proto.expr.muscle = 0.05; // not tier-1 after wake
        assert!(!is_tier1_eligible(&o_f2_proto));

        w.life.organisms.push(o_f1.clone());
        w.life.spores.push(sim_life::DormantSpore {
            id: 2002,
            parent: 0,
            orig_birth_tick: 5,
            generation: 1,
            cell,
            position: o_f2_proto.position,
            genome: (*o_f2_proto.genome).clone(),
            biomass: 56,
            autotrophic_stock: 0.0,
            encyst_tick: 100,
            fixed: 10,
            ingested: 5,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 100,
            dismantled_struct_c: 0,
        });

        let hash_before_assay = w.hash().expect("hash before assay");
        let founders = BTreeSet::from([2001u64, 2002]);
        let mut acc = CausalCohortAccum::new(&w, founders);
        assert_eq!(acc.last_assim.get(&2002).copied(), Some(15));
        let fixed_a0 = assay_fixed_family(&w, &acc);
        assert_eq!(fixed_a0["assayed"].as_bool(), Some(true));
        assert_eq!(fixed_a0["active_count"].as_u64(), Some(1));
        assert_eq!(fixed_a0["tier1_eligible_count"].as_u64(), Some(1));
        assert_eq!(w.hash().expect("hash after assay"), hash_before_assay);

        // Set high labile detritus so trigger_labile_ready & trophic_matched_at_wake (gut=0.25) hold on wake.
        w.life.cell_detritus_mut()[cell] = 100;
        w.life.cell_labile_mut()[cell] = 45;

        // Tick 200: 2002 wakes from spore bank.
        w.tick = 200;
        acc.observe_pre_step(&w);
        w.life.spores.clear();
        w.life.organisms.push(o_f2_proto.clone());
        acc.observe_post_step(&w);
        assert_eq!(acc.wake_ledger.episodes.len(), 1);
        assert_eq!(acc.wake_ledger.episodes[0].wake_tick, 200);
        assert_eq!(acc.wake_ledger.episodes[0].encyst_tick_before_wake, 100);
        assert!(acc.wake_ledger.episodes[0].trigger_labile_ready);
        assert!(acc.wake_ledger.episodes[0].trophic_matched_at_wake);
        assert!(acc.wake_ledger.episodes[0].reached_repro_mass);
        assert_eq!(acc.wake_ledger.episodes[0].active_ticks, 0);

        // Tick 201: 2002 pays a stroke, gains biomass & ingested, and produces mixed child 2003 with 2001.
        w.tick = 201;
        acc.observe_pre_step(&w);
        w.life.organisms[1].biomass = 64;
        w.life.organisms[1].ingested = 14;
        w.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
            org_id: 2002,
            paid_uj: 500,
            nodes: o_f2_proto.nodes as u8,
            anchored: false,
            muscle_ge_008: false,
            neural_gt_002: true,
            l_drive: true,
            l_turn: false,
        });
        w.life.last_step_births.push(sim_life::BirthLedgerEvent {
            child_id: 2003,
            parent_a: 2001,
            parent_b: 2002,
            mass_a: 12,
            mass_b: 12,
            child_stage1: true,
            ..Default::default()
        });
        let mut o_child = o_f1.clone();
        o_child.id = 2003;
        o_child.parent = 2001;
        o_child.second_parent = 2002;
        o_child.birth_tick = 201;
        w.life.organisms.push(o_child);
        acc.observe_post_step(&w);
        w.life.last_step_paid_strokes.clear();
        w.life.last_step_births.clear();

        let snap = acc.snapshot_json(&w, None);
        assert_eq!(snap["living_founders_tier1_eligible"].as_u64(), Some(1));
        assert_eq!(snap["living_descendants_tier1_eligible"].as_u64(), Some(1));
        assert_eq!(snap["living_desc_founder_counts"]["2001"].as_u64(), Some(1));
        assert_eq!(snap["living_desc_founder_counts"]["2002"].as_u64(), Some(1));
        assert_eq!(snap["living_desc_founder_ancestry"]["2001"].as_f64(), Some(0.5));
        assert_eq!(snap["living_desc_founder_ancestry"]["2002"].as_f64(), Some(0.5));

        let wl_mid = acc.wake_ledger.to_json();
        assert_eq!(wl_mid["summary"]["total_episodes"].as_u64(), Some(1));
        assert_eq!(wl_mid["summary"]["total_post_wake_active_ticks"].as_u64(), Some(1));
        assert_eq!(wl_mid["summary"]["total_post_wake_paid_strokes"].as_u64(), Some(1));
        assert_eq!(wl_mid["summary"]["total_post_wake_births"].as_u64(), Some(1));
        assert_eq!(wl_mid["episodes"][0]["post_wake_ingested_delta"].as_u64(), Some(9));
        assert_eq!(wl_mid["episodes"][0]["end_fate"].as_str(), Some("Active"));

        // Tick 202: 2002 re-encysts -> closes episode with ReEncysted.
        w.tick = 202;
        acc.observe_pre_step(&w);
        w.life.organisms.retain(|o| o.id != 2002);
        w.life.spores.push(sim_life::DormantSpore {
            id: 2002,
            parent: 0,
            orig_birth_tick: 5,
            generation: 1,
            cell,
            position: o_f2_proto.position,
            genome: (*o_f2_proto.genome).clone(),
            biomass: 64,
            autotrophic_stock: 0.0,
            encyst_tick: 202,
            fixed: 10,
            ingested: 14,
            oxidized: 0,
            fermented: 0,
            second_parent: 0,
            damage: 0.0,
            senescence_load_ppm: 0,
            senescence_rem: 0,
            last_senescence_tick: 202,
            dismantled_struct_c: 0,
        });
        acc.observe_post_step(&w);
        let wl_end = acc.wake_ledger.to_json();
        assert_eq!(wl_end["episodes"][0]["end_fate"].as_str(), Some("ReEncysted"));
        assert_eq!(wl_end["episodes"][0]["end_tick"].as_u64(), Some(202));
        let fixed_a1 = assay_fixed_family(&w, &acc);
        assert_eq!(fixed_a1["active_count"].as_u64(), Some(2));
        assert_eq!(fixed_a1["tier1_eligible_count"].as_u64(), Some(2));

        // Verify freshly unpacked World (with empty #[serde(skip)] env_buf) never panics on snapshot_json.
        let w_clean = World::new(CANONICAL_SEED).expect("clean world");
        let (_h_pk, pk_bytes) = pack(&w_clean).expect("pack");
        let mut w_unpacked = unpack_with_provenance(&pk_bytes).expect("unpack").world;
        assert!(w_unpacked.env_buf().is_empty());
        w_unpacked.life.spores.push(w.life.spores[0].clone());
        let snap_unpacked = acc.snapshot_json(&w_unpacked, None);
        assert_eq!(snap_unpacked["dormant_founders"].as_u64(), Some(1));
        assert_eq!(snap_unpacked["dormant_members_detail"].as_array().map(|v| v.len()), Some(1));
    }

    #[test]
    fn p04_p07_r2_audit_null_semantics_and_d5b_four_bin_histogram() {
        let mut w = World::new(20261224).expect("world");
        let audit = r2_world_audit_json(&w);
        assert_eq!(audit["stroke_counters"]["work_audit_available"], json!(false));
        for key in [
            "work_audited_ticks",
            "work_funded_audited_ticks",
            "work_peel_only_ticks",
            "work_unaudited_ticks",
            "work_nonfinite_ticks",
            "work_zero_budget_ticks",
            "work_debited_j_sum",
            "work_pos_j_sum",
            "work_max_excess_j",
            "work_closure_violations",
        ] {
            assert!(
                audit["stroke_counters"][key].is_null(),
                "stroke_counters.{key} must be null when work_audit_available == false"
            );
        }
        assert_eq!(audit["strict_tier1_cohort"]["available"], json!(false));
        for key in ["v_ratio", "taxis_gain", "telemetry"] {
            assert!(
                audit["strict_tier1_cohort"][key].is_null(),
                "strict_tier1_cohort.{key} must be null when unavailable"
            );
        }

        w.life.organisms.clear();
        let audit_empty = r2_world_audit_json(&w);
        assert_eq!(audit_empty["physical_causal_assay"]["available"], json!(false));
        assert!(audit_empty["physical_causal_assay"]["report"].is_null());
        assert_eq!(audit_empty["physical_causal_flat_null"]["available"], json!(false));
        assert!(audit_empty["physical_causal_flat_null"]["report"].is_null());
        let ab_empty = cohort_ablation_audit(&[], w.seed, false, false, false, false);
        assert_eq!(ab_empty["available"], json!(false));

        // P0.7: 4-bin stroke histogram and Stage3-earlier vs never-Stage3 distinction.
        let mut w0 = World::new(825).expect("world");
        let template = w0.life.organisms[0].clone();
        w0.life.organisms.clear();
        w0.life.spores.clear();
        let mut tracker = D5bFunnelTracker::new(&w0);
        let cell = 10usize;

        let mut wf = w0.clone();
        let oa = make_stage1_swimmer(&template, 301, 1, 1, cell);
        let mut ob = make_stage1_swimmer(&template, 302, 1, 1, cell);
        ob.nodes = 2;
        wf.life.organisms = vec![oa.clone(), ob.clone()];
        for cid in [301u64, 302u64] {
            wf.life.last_step_births.push(sim_life::BirthLedgerEvent {
                child_id: cid,
                parent_a: 1,
                parent_b: 0,
                mass_a: 32,
                mass_b: 0,
                child_stage1: true,
                ..Default::default()
            });
        }
        tracker.observe_tick(&wf, 1);

        wf.life.last_step_births.clear();
        wf.life.last_step_paid_strokes.clear();
        for &(org_id, paid_uj, anchored, nodes) in &[
            (301u64, 1i64, true, 3u8),
            (301u64, 2i64, true, 3u8),
            (302u64, 3i64, false, 2u8),
            (302u64, 5i64, false, 2u8),
            (302u64, 6i64, false, 2u8),
        ] {
            wf.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
                org_id,
                paid_uj,
                nodes,
                anchored,
                muscle_ge_008: true,
                neural_gt_002: true,
                l_drive: true,
                l_turn: false,
            });
        }
        wf.life.stroke_escrow_only_ticks = 7;
        tracker.observe_tick(&wf, 2);
        let out = tracker.finalize(&wf, 2);
        assert_eq!(out["paid_stroke_events_total"].as_u64(), Some(5));
        assert_eq!(out["eq_1uj_stroke_events"].as_u64(), Some(1));
        assert_eq!(out["eq_2uj_stroke_events"].as_u64(), Some(1));
        assert_eq!(out["3_to_5uj_stroke_events"].as_u64(), Some(2));
        assert_eq!(out["gt5uj_stroke_events"].as_u64(), Some(1));
        assert_eq!(out["nonpositive_fresh_payment_rejected"].as_u64(), Some(0));
        assert_eq!(out["escrow_only_stroke_ticks"].as_u64(), Some(7));
        assert_eq!(out["any_paid_stroke_non_stage4_count"].as_u64(), Some(2));
        assert_eq!(out["any_paid_stroke_never_stage3_count"].as_u64(), Some(1));

        // Dedicated non-positive fresh-payment rejection sub-check: paid_uj <= 0 is rejected
        // cleanly without incrementing paid_stroke_events_total or any histogram bin.
        let mut tracker_neg = D5bFunnelTracker::new(&wf);
        wf.life.last_step_births.clear();
        wf.life.last_step_paid_strokes.clear();
        tracker_neg.observe_tick(&wf, 1);
        for &(org_id, paid_uj) in &[(301u64, 0i64), (301u64, -1i64), (301u64, 2i64)] {
            wf.life.last_step_paid_strokes.push(sim_life::PaidStrokeEvent {
                org_id,
                paid_uj,
                nodes: 3,
                anchored: false,
                muscle_ge_008: true,
                neural_gt_002: true,
                l_drive: true,
                l_turn: false,
            });
        }
        tracker_neg.observe_tick(&wf, 2);
        let out_neg = tracker_neg.finalize(&wf, 2);
        assert_eq!(out_neg["nonpositive_fresh_payment_rejected"].as_u64(), Some(2));
        assert_eq!(out_neg["paid_stroke_events_total"].as_u64(), Some(1));
        assert_eq!(out_neg["eq_1uj_stroke_events"].as_u64(), Some(0));
        assert_eq!(out_neg["eq_2uj_stroke_events"].as_u64(), Some(1));
        assert_eq!(out_neg["3_to_5uj_stroke_events"].as_u64(), Some(0));
        assert_eq!(out_neg["gt5uj_stroke_events"].as_u64(), Some(0));
        assert_eq!(out_neg["escrow_only_stroke_ticks"].as_u64(), Some(7));

        // Step 3 parity: evaluate_world_taxis_suite matches bit-for-bit across repeated/shared calls.
        let mut w_par = World::new(826).expect("world");
        w_par.life.apply_candidate_v21_defaults();
        w_par.life.set_prepaid_stroke_escrow(true);
        w_par.life.set_r2_modes(true, true, true, true, true);
        let mut org_p = sim_life::canonical_anguilliform_swimmer(5);
        org_p.id = 901;
        org_p.biomass = 160;
        org_p.atp_uj = 300_000;
        org_p.brain.w_reflex[1][2] = 0.7;
        org_p.brain.w_reflex[1][3] = -0.7;
        w_par.life.organisms.push(org_p);
        let s1 = evaluate_world_taxis_suite(&w_par);
        let s2 = evaluate_world_taxis_suite(&w_par);
        assert_eq!(s1.cohort_ids, s2.cohort_ids);
        assert_eq!(s1.to_inspect_json(), s2.to_inspect_json());
        assert_eq!(
            s1.to_inspect_json()["cadence4"]["v_ratio"]
                .as_f64()
                .map(f64::to_bits),
            Some(s1.cadence4.v_ratio.to_bits())
        );
        assert_eq!(
            s1.to_inspect_json()["top32"]["taxis_gain"]
                .as_f64()
                .map(f64::to_bits),
            Some(s1.top32.taxis_gain.to_bits())
        );
        assert_eq!(
            s1.to_inspect_json()["ablations"]["flags"]["use_settled_interoception"],
            json!(w_par.life.use_settled_interoception)
        );
    }

    const W_CKPT: &str = "scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.gnsz";
    const W_REPORT: &str = "scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.json";

    fn repo_file(path: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(path)
    }

    /// `v21-r2` is the physics recorded in the newest pilot report, flag by flag.
    #[test]
    fn v21_r2_profile_matches_the_recorded_pilot_flags() {
        let report: Value =
            serde_json::from_slice(&fs::read(repo_file(W_REPORT)).unwrap()).unwrap();
        let flags = report["taxis_suite"]["effective_flags"].as_object().unwrap();
        assert_eq!(flags.len(), 18);
        let switches = json!(PhysicsProfile::V21R2.switches());
        for (name, recorded) in flags {
            assert_eq!(&switches[name], recorded, "{name}");
        }
        assert_eq!(report["p1_interface_mix"], json!(true));
        assert_eq!(switches["disable_p1_interface_mix"], json!(false));
        assert_eq!(report["p3_mass_action_bed"], json!(true));
        assert_eq!(switches["disable_p3_mass_action_bed"], json!(false));
        let arena = &report["arena_capacity_audit"];
        let (cap, threshold) = PhysicsProfile::V21R2.strain_arena_overrides();
        assert_eq!(json!(cap), arena["strain_cap"]);
        assert_eq!(json!(threshold), arena["phase2_prune_threshold"]);
    }

    /// The gate scorer reproduces the numbers the pilot recorded for the same world with its own
    /// settings, and those differ from the old call that fixes the settings to off.
    #[test]
    fn world_scorer_reproduces_the_recorded_pilot_score() {
        let bytes = fs::read(repo_file(W_CKPT)).unwrap();
        let w = unpack(&bytes).unwrap();
        assert_eq!(w.matching_physics_profile(), Some(PhysicsProfile::V21R2));
        let report: Value =
            serde_json::from_slice(&fs::read(repo_file(W_REPORT)).unwrap()).unwrap();
        let recorded = &report["taxis_suite"]["cadence4"];
        let score = w.life.taxis_assay_world(w.seed);
        assert_eq!(json!(score.diagnostics.v_ratio), recorded["v_ratio"]);
        assert_eq!(json!(score.diagnostics.taxis_gain), recorded["taxis_gain"]);
        let (v, gain) = sim_life::taxis_assay(&w.life.organisms, w.seed);
        assert_ne!(v, score.diagnostics.v_ratio);
        assert_ne!(gain, score.diagnostics.taxis_gain);
    }

    #[test]
    fn profile_option_parses_and_defaults_to_production() {
        let parse = |argv: &[&str]| {
            Args::try_parse_from([&["verification"], argv].concat()).map(|a| a.mode)
        };
        for (argv, want) in [
            (vec!["evolution"], PRODUCTION_PROFILE),
            (vec!["evolution", "--profile", "v21-r2"], PhysicsProfile::V21R2),
        ] {
            let Mode::Evolution(a) = parse(&argv).unwrap() else {
                panic!("evolution did not parse");
            };
            assert_eq!(a.profile, want);
        }
        for mode in ["calibrate-ecology", "replicates", "saturation-bench", "pilot-taxis"] {
            assert!(parse(&[mode, "--profile", "v21-base-16k"]).is_ok(), "{mode}");
            assert!(parse(&[mode, "--profile", "v21"]).is_err(), "{mode}");
        }
        let run = ["run-world", "--until-tick", "10"];
        assert!(parse(&run).is_err(), "a run needs a seed or a file");
        assert!(parse(&[&run[..], &["--seed", "1", "--from", "x"]].concat()).is_err());
        assert!(parse(&[&run[..], &["--seed", "1", "--profile", "v21-r2"]].concat()).is_ok());
    }

    /// After a kill the database may be ahead of the newest world checkpoint. The repeated ticks
    /// are compared with it; a world that is not the stored one is refused.
    #[test]
    fn history_ahead_of_the_checkpoint_is_replayed_not_rewritten() {
        let dir = store::tests::TempDir::new("history_recorder");
        const END: u64 = 2_000;
        let record = |db: &str, mut w: World, until: u64| -> Result<World> {
            let mut h = HistoryRecorder::open(&dir.0.join(db), &w, END)?;
            while w.tick < until {
                sim(w.step())?;
                h.record(&w)?;
            }
            Ok(w)
        };
        let content = |db: &str| {
            History::reader(&dir.0.join(db)).unwrap().content_blake3().unwrap()
        };
        let start = World::new(811).unwrap();
        record("one", start.clone(), END).unwrap();
        // Killed at 1,100 with the database at 1,024 and the checkpoint at 512, then at 1,600.
        let at_512 = record("two", start.clone(), 512).unwrap();
        record("two", at_512.clone(), 1_100).unwrap();
        record("two", at_512.clone(), 1_600).unwrap();
        // A world with another history, or one the database has not reached, does not fit.
        let mut other = World::new(812).unwrap();
        other.advance(512).unwrap();
        let err = record("two", other, END).err().unwrap().to_string();
        assert!(err.contains("differs from the resumed world at tick 512"), "{err}");
        let mut changed = at_512.clone();
        changed.life.photon_ratio = 9.0;
        let err = record("two", changed, END).err().unwrap().to_string();
        assert!(err.contains("differs from the resumed world"), "{err}");
        let mut late = at_512.clone();
        late.advance(1_700).unwrap();
        assert!(record("two", late.clone(), END).is_err());
        assert!(record("three", late, END).err().unwrap().to_string().contains("is empty"));
        record("two", at_512, END).unwrap();
        assert_eq!(content("one"), content("two"));
    }
}
