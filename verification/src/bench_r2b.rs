//! Explicit R2B enabled Gate 1 AC benchmark (`saturation-bench-r2b`) and saturated
//! viral arena refusal micro-benchmark (`viral-refusal-bench`).
//! Keeps frozen `verification/src/bench.rs` byte-for-byte untouched.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use sim_life::PhysicsProfile;
use sim_patho::{MobileStrain, PruneSession, StrainArena};
use sim_world::{World, CANONICAL_SEED, PATHO_FIELD_CADENCE_TICKS, PATHO_HOST_CADENCE_TICKS};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};
use tracing::{
    span::{Attributes, Id, Record},
    Event, Metadata, Subscriber,
};

const TRACKED_SPAN_NAMES: [&str; 16] = [
    "xpbd",
    "brains",
    "vision",
    "acoustics",
    "metabolism",
    "patho_excise",
    "patho_hosts",
    "patho_field",
    "l1_flux",
    "l2_weather",
    "l2_somatic_dev",
    "l2_newborn_dev",
    "l2_modal_dev",
    "bookkeeping",
    "planet",
    "planet_weathering",
];

struct PhaseSpec {
    name: &'static str,
    spans: &'static [&'static str],
}

const MASTER_PHASES: [PhaseSpec; 9] = [
    PhaseSpec { name: "xpbd", spans: &["xpbd"] },
    PhaseSpec { name: "brains", spans: &["brains"] },
    PhaseSpec { name: "vision", spans: &["vision"] },
    PhaseSpec { name: "acoustics", spans: &["acoustics"] },
    PhaseSpec {
        name: "metabolism_viral",
        spans: &[
            "metabolism",
            "meta_holling",
            "meta_eco_prep",
            "meta_org_slice",
            "meta_repro",
            "patho_excise",
            "patho_hosts",
            "patho_field",
        ],
    },
    PhaseSpec {
        name: "l1_flux",
        spans: &["l1_flux", "l1_visser", "l1_canopy", "l1_ocean_fvm"],
    },
    PhaseSpec {
        name: "l2_dev_weather",
        spans: &["l2_weather", "l2_somatic_dev", "l2_newborn_dev", "l2_modal_dev"],
    },
    PhaseSpec {
        name: "bookkeeping",
        spans: &[
            "bookkeeping",
            "bk_refresh_env",
            "bk_sort_orgs",
            "bk_phase1_par",
            "bk_phase1_merge",
        ],
    },
    PhaseSpec { name: "planet", spans: &["planet", "planet_weathering"] },
];

#[derive(Default)]
struct TimerInner {
    span_names: BTreeMap<u64, &'static str>,
    stack: Vec<(u64, &'static str)>,
    last_ts: Option<Instant>,
    exclusive_ns: BTreeMap<&'static str, u64>,
    enter_counts: BTreeMap<&'static str, u64>,
}

#[derive(Clone, Default)]
struct SpanStats {
    exclusive_ns: BTreeMap<&'static str, u64>,
    enter_counts: BTreeMap<&'static str, u64>,
}

struct SpanTimer {
    next_id: AtomicU64,
    tracked: &'static [&'static str],
    inner: Arc<Mutex<TimerInner>>,
}

impl SpanTimer {
    fn new() -> (Self, Arc<Mutex<TimerInner>>) {
        let inner = Arc::new(Mutex::new(TimerInner::default()));
        (
            Self {
                next_id: AtomicU64::new(1),
                tracked: &TRACKED_SPAN_NAMES,
                inner: inner.clone(),
            },
            inner,
        )
    }

    fn snapshot(inner: &Arc<Mutex<TimerInner>>) -> SpanStats {
        let g = inner.lock().unwrap();
        SpanStats {
            exclusive_ns: g.exclusive_ns.clone(),
            enter_counts: g.enter_counts.clone(),
        }
    }
}

impl Subscriber for SpanTimer {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.tracked.contains(&metadata.name())
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let name = span.metadata().name();
        if let Some(&known) = self.tracked.iter().find(|&&p| p == name) {
            if let Ok(mut guard) = self.inner.lock() {
                guard.span_names.insert(id, known);
            }
        }
        Id::from_u64(id)
    }
    fn record(&self, _span: &Id, _values: &Record<'_>) {}
    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
    fn event(&self, _event: &Event<'_>) {}
    fn enter(&self, span: &Id) {
        let id = span.into_u64();
        if let Ok(mut g) = self.inner.lock() {
            if let Some(&name) = g.span_names.get(&id) {
                let now = Instant::now();
                if let (Some(&(_, top_name)), Some(t0)) = (g.stack.last(), g.last_ts) {
                    *g.exclusive_ns.entry(top_name).or_insert(0) +=
                        now.saturating_duration_since(t0).as_nanos() as u64;
                }
                g.stack.push((id, name));
                g.last_ts = Some(now);
                *g.enter_counts.entry(name).or_insert(0) += 1;
            }
        }
    }
    fn exit(&self, span: &Id) {
        let id = span.into_u64();
        if let Ok(mut g) = self.inner.lock() {
            if let Some(pos) = g.stack.iter().rposition(|&(sid, _)| sid == id) {
                let now = Instant::now();
                if let (Some(&(_, top_name)), Some(t0)) = (g.stack.last(), g.last_ts) {
                    *g.exclusive_ns.entry(top_name).or_insert(0) +=
                        now.saturating_duration_since(t0).as_nanos() as u64;
                }
                g.stack.truncate(pos);
                g.last_ts = if g.stack.is_empty() { None } else { Some(now) };
            }
        }
    }
    fn try_close(&self, id: Id) -> bool {
        if let Ok(mut g) = self.inner.lock() {
            g.span_names.remove(&id.into_u64());
        }
        true
    }
}

fn advance_world_ticks_tracking_min(w: &mut World, sample_ticks: u64) -> Result<(usize, usize)> {
    let mut min_free = w.life.organisms.len();
    let mut min_sessile = w.life.sessile_flora.len();
    for _ in 0..sample_ticks {
        w.step().map_err(anyhow::Error::msg)?;
        min_free = min_free.min(w.life.organisms.len());
        min_sessile = min_sessile.min(w.life.sessile_flora.len());
    }
    Ok((min_free, min_sessile))
}

fn advance_world_ticks(w: &mut World, sample_ticks: u64) -> Result<()> {
    for _ in 0..sample_ticks {
        w.step().map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// Fixture under `v21-base`, whatever the production profile is, so the pinned `ab-slew`
/// hashes keep their meaning.
fn r2b_fixture(free: usize, sessile: usize) -> Result<World, &'static str> {
    World::new_saturated_benchmark_with_profile(
        CANONICAL_SEED,
        free,
        sessile,
        PhysicsProfile::V21Base,
    )
}

fn enable_r2b_production_flags(w: &mut World) {
    w.life.enable_intralocus_recomb = true;
    w.life.disable_p1_interface_mix = false;
    w.life.set_p2_spatial_eps(0.15);
    w.life.disable_p3_mass_action_bed = false;
    w.life.set_optical_modes(true, true, true);
    w.life.set_predation_birth_modes(true, true);
    w.life.set_stage_c_modes(true, true);
    w.life.set_v21_biophysical_modes(true, true);
    w.life.set_prepaid_stroke_escrow(true);
    w.life.set_r2_modes(true, true, true, true, true);
}

fn r2b_flags_json(w: &World) -> Value {
    json!({
        "enable_intralocus_recomb": w.life.enable_intralocus_recomb,
        "p1_interface_mix": !w.life.disable_p1_interface_mix,
        "p2_spatial_eps": w.life.effective_p2_spatial_eps(),
        "p3_mass_action_bed": !w.life.disable_p3_mass_action_bed,
        "use_swept_contact_predation": w.life.use_swept_contact_predation,
        "use_non_interpenetrating_birth": w.life.use_non_interpenetrating_birth,
        "use_age_expenditure_senescence": w.life.use_age_expenditure_senescence,
        "use_stock_dependent_sediment": w.life.use_stock_dependent_sediment,
        "use_unified_feeding_kernel": w.life.use_unified_feeding_kernel,
        "use_energetic_germination": w.life.use_energetic_germination,
        "disable_optical_relief": w.life.disable_optical_relief,
        "use_projected_area_optical": w.life.use_projected_area_optical,
        "enable_f2_same_layer_par": w.life.enable_f2_same_layer_par,
        "use_prepaid_stroke_escrow": w.life.use_prepaid_stroke_escrow,
        "use_settled_interoception": w.life.use_settled_interoception,
        "disable_sh_linear_slip": w.life.disable_sh_linear_slip(),
        "use_physical_modal_admission": w.life.use_physical_modal_admission,
        "disable_fixed_rollout_candidates": w.life.disable_fixed_rollout_candidates,
        "use_funded_target_slew": w.life.use_funded_target_slew,
    })
}

pub fn run_saturation_bench_r2b() -> Result<Value> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let free_target = contract.get_u64("gate1.cpu", "free").map_err(anyhow::Error::msg)? as usize;
    let sessile_target =
        contract.get_u64("gate1.cpu", "sessile").map_err(anyhow::Error::msg)? as usize;
    let overrun_max = contract
        .get_f64("gate1.cpu", "overrun_factor_max")
        .map_err(anyhow::Error::msg)?;
    let ref_cores = contract
        .get_f64("gate1.cpu", "reference_cores")
        .map_err(anyhow::Error::msg)?;
    let tps_min = contract
        .get_f64("gate1.cpu", "ticks_per_second_min")
        .map_err(anyhow::Error::msg)?;
    let budgets = contract
        .get_f64_vec("gate1.cpu", "phase_core_ms")
        .map_err(anyhow::Error::msg)?;
    ensure!(budgets.len() == 9, "expected 9 phase CPU budgets in gates.toml");
    let total_budget_core_ms: f64 = budgets.iter().sum();

    let mut w = r2b_fixture(free_target, sessile_target)
        .map_err(anyhow::Error::msg)?;
    enable_r2b_production_flags(&mut w);
    let effective_flags = r2b_flags_json(&w);

    let seeded_strains = w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
    ensure!(
        seeded_strains.len() == 2 && seeded_strains[0] != seeded_strains[1],
        "expected 2 distinct seeded viral strains, got {:?}",
        seeded_strains
    );
    let check_viral_persistence = |world: &World, sids: &[u32]| -> (bool, Vec<i64>, Vec<i64>) {
        let sea = world.geo.sea_level_m(world.tick);
        let all_field_marine = (0..sim_geo::mesh::CELLS).all(|c| {
            world.patho.field.cell_mass(c) <= 0 || world.geo.elevation_m(c, world.tick) < sea
        });
        let mut loads = Vec::with_capacity(sids.len());
        let mut fields = Vec::with_capacity(sids.len());
        let mut all_ok = all_field_marine;
        for &sid in sids {
            let mut active_single_host = false;
            let mut active_load = 0i64;
            for h in world.patho.hosts.values() {
                for inf in h.infections.iter().flatten() {
                    if inf.strain_id == sid && !inf.latent {
                        active_load += inf.load_umol;
                        if inf.load_umol >= 4 {
                            active_single_host = true;
                        }
                    }
                }
            }
            let mut marine_field_mass = 0i64;
            let mut strain_marine_only = true;
            for c in 0..sim_geo::mesh::CELLS {
                let sm = world.patho.field.strain_mass_in_cell(c, sid);
                if sm > 0 {
                    if !(world.geo.elevation_m(c, world.tick) < sea) {
                        strain_marine_only = false;
                    }
                    marine_field_mass += sm;
                }
            }
            if !active_single_host || !strain_marine_only || marine_field_mass <= 0 {
                all_ok = false;
            }
            loads.push(active_load);
            fields.push(marine_field_mass);
        }
        (all_ok, loads, fields)
    };
    let (seeded_viral_strains_init_active, _, _) =
        check_viral_persistence(&w, &seeded_strains);
    ensure!(
        seeded_viral_strains_init_active,
        "each seeded viral strain {:?} must maintain active intracellular + marine field mass",
        seeded_strains
    );
    w.audit().map_err(anyhow::Error::msg)?;
    let init_free = w.life.organisms.len();
    let init_sessile = w.life.sessile_flora.len();

    advance_world_ticks(&mut w, 8)?;
    w.audit().map_err(anyhow::Error::msg)?;
    let (seeded_viral_strains_post_warmup_active, _, _) =
        check_viral_persistence(&w, &seeded_strains);
    let post_warmup_free = w.life.organisms.len();
    let post_warmup_sessile = w.life.sessile_flora.len();

    // Exclude warm-up ticks from timed and sample SIMD dispatch counters.
    w.life.stroke_audited_quad_hits = 0;
    w.life.stroke_audited_quad_budget_fallbacks = 0;
    w.life.stroke_audited_quad_other_fallbacks = 0;
    w.life.stroke_audited_leg_oct_hits = 0;
    w.life.stroke_audited_leg_oct_budget_fallbacks = 0;
    w.life.stroke_audited_leg_oct_other_fallbacks = 0;

    let mut w_1 = w.clone();
    let mut w_8 = w.clone();
    let mut w_diag = w.clone();
    let mut w_par = w;

    let sample_ticks = 64u64;

    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let (subscriber, timer_inner) = SpanTimer::new();
    let (wall_1core_s, min_sample_free, min_sample_sessile) = pool_1.install(|| -> Result<(f64, usize, usize)> {
        let st = Instant::now();
        let (mf, ms) = tracing::subscriber::with_default(subscriber, || {
            advance_world_ticks_tracking_min(&mut w_1, sample_ticks)
        })?;
        Ok((st.elapsed().as_secs_f64(), mf, ms))
    })?;

    let pool_8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let wall_8thread_s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_8, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;

    let wall_par_start = Instant::now();
    advance_world_ticks(&mut w_par, sample_ticks)?;
    let wall_sat_s = wall_par_start.elapsed().as_secs_f64();

    let world_audit_passed =
        w_1.audit().is_ok() && w_8.audit().is_ok() && w_par.audit().is_ok();
    ensure!(world_audit_passed, "world conservation audit failed after R2B saturation sample");
    let h1 = w_1.hash().map_err(anyhow::Error::msg)?;
    let h8 = w_8.hash().map_err(anyhow::Error::msg)?;
    let hp = w_par.hash().map_err(anyhow::Error::msg)?;
    let workload_hashes_match = h1 == h8 && h1 == hp;
    let post_sample_free = w_1.life.organisms.len();
    let post_sample_sessile = w_1.life.sessile_flora.len();
    let (
        seeded_viral_strains_post_sample_active,
        seeded_viral_strains_post_sample_active_load_umol,
        seeded_viral_strains_post_sample_field_umol,
    ) = check_viral_persistence(&w_1, &seeded_strains);
    let seeded_strains_active = seeded_viral_strains_init_active
        && seeded_viral_strains_post_warmup_active
        && seeded_viral_strains_post_sample_active;
    let geo_l2_weather_phase = w_1.geo.l2_phase();
    let geo_l2_weather_refreshed = w_1.geo.weather_enabled && geo_l2_weather_phase == 64;

    const WEATHERING_REPS: u64 = 16;
    let (
        planet_weathering_call_ms,
        planet_weathering_amortized_ms,
        planet_weathering_root_idx,
        planet_window_ticks,
        planet_l3_l6_wall_ms,
        planet_l3_l6_amortized_ms,
        planet_l3_l6_conservation_ok,
        planet_l3_l6_geo_years,
        planet_l3_l6_orb_years,
        planet_l3_l6_pending_jobs,
    ) = pool_1.install(
        || -> Result<(f64, f64, f64, u64, f64, f64, bool, u64, u64, usize)> {
            let mut root_idx = 0.0f64;
            let t0_w = Instant::now();
            for _ in 0..WEATHERING_REPS {
                root_idx = std::hint::black_box(w_1.update_biotic_weathering_root_index());
            }
            let w_call_ms = (t0_w.elapsed().as_secs_f64() * 1000.0) / (WEATHERING_REPS as f64);
            let w_amortized_ms = w_call_ms / 1024.0;
            ensure!(w_1.audit().is_ok(), "world conservation audit failed after weathering scan");

            let mut geo_p = sim_geo::Geo::new(CANONICAL_SEED);
            let stock_p = sim_geo::recommended_initial_stocks(&geo_p);
            let mut ledger_p =
                protocol::chemistry::Ledger::from_stock(stock_p).map_err(anyhow::Error::msg)?;
            let init_p = ledger_p.totals();
            let planet_window_end = protocol::YEAR + sim_geo::PLATE_DELAY;
            let t0_p = Instant::now();
            geo_p
                .planet_only(&mut ledger_p, 0, planet_window_end)
                .map_err(anyhow::Error::msg)?;
            let p_wall_ms = t0_p.elapsed().as_secs_f64() * 1000.0;
            let p_amortized_ms = p_wall_ms / (protocol::YEAR as f64);
            let p_cons_ok = ledger_p.totals() == init_p;
            let p_geo_years = geo_p.geological_years;
            let p_orb_years = geo_p.orbital_years;
            let p_pending = geo_p.pending_jobs_len();
            Ok((
                w_call_ms,
                w_amortized_ms,
                root_idx,
                planet_window_end,
                p_wall_ms,
                p_amortized_ms,
                p_cons_ok,
                p_geo_years,
                p_orb_years,
                p_pending,
            ))
        },
    )?;

    // Outside timed runs: run diagnostic telemetry clone over the identical 64 ticks with
    // `track_stroke_telemetry = true` and verify full realized work & quad dispatch metrics.
    let timed_audited_quad_hits = w_1.life.stroke_audited_quad_hits;
    let timed_audited_quad_budget_fallbacks = w_1.life.stroke_audited_quad_budget_fallbacks;
    let timed_audited_quad_other_fallbacks = w_1.life.stroke_audited_quad_other_fallbacks;
    let timed_audited_leg_oct_hits = w_1.life.stroke_audited_leg_oct_hits;
    let timed_audited_leg_oct_budget_fallbacks = w_1.life.stroke_audited_leg_oct_budget_fallbacks;
    let timed_audited_leg_oct_other_fallbacks = w_1.life.stroke_audited_leg_oct_other_fallbacks;
    w_diag.life.track_stroke_telemetry = true;
    advance_world_ticks(&mut w_diag, sample_ticks)?;
    ensure!(w_diag.audit().is_ok(), "diagnostic telemetry clone failed audit");
    let h_diag = w_diag.hash().map_err(anyhow::Error::msg)?;
    let diag_hash_matches_timed = h_diag == h1;

    let active_threads = rayon::current_num_threads().max(1) as f64;
    let measured_8thread_tps = sample_ticks as f64 / wall_8thread_s.max(1e-6);
    let stats = SpanTimer::snapshot(&timer_inner);
    let span_count = |span: &str| -> u64 { *stats.enter_counts.get(span).unwrap_or(&0) };
    let span_ms = |span: &str| -> f64 {
        (*stats.exclusive_ns.get(span).unwrap_or(&0) as f64) / 1.0e6 / sample_ticks as f64
    };

    let mut phases = Vec::with_capacity(9);
    let mut sum_core_ms = 0.0;
    let mut max_overrun = 0.0f64;
    let mut observed_all_phases = true;
    let mut xpbd_core_ms = 0.0f64;
    for (idx, spec) in MASTER_PHASES.iter().enumerate() {
        let mut enter_count = 0u64;
        let mut core_ms = 0.0f64;
        let mut sub_spans = Vec::with_capacity(spec.spans.len());
        for &sp in spec.spans {
            let cnt = span_count(sp);
            let ms = span_ms(sp);
            enter_count += cnt;
            core_ms += ms;
            sub_spans.push(json!({
                "span": sp,
                "enter_count": cnt,
                "measured_core_ms_per_tick": ms,
            }));
        }
        if spec.name == "xpbd" {
            xpbd_core_ms = core_ms;
        }
        if spec.name == "planet" {
            enter_count += 1 + WEATHERING_REPS;
            core_ms += planet_l3_l6_amortized_ms + planet_weathering_amortized_ms;
            sub_spans.push(json!({
                "span": "planet_l3_l6_amortized",
                "enter_count": 1u64,
                "measured_core_ms_per_tick": planet_l3_l6_amortized_ms,
            }));
            sub_spans.push(json!({
                "span": "planet_weathering_amortized",
                "enter_count": WEATHERING_REPS,
                "measured_core_ms_per_tick": planet_weathering_amortized_ms,
            }));
        }
        let coverage_ok = match spec.name {
            "xpbd" | "brains" | "vision" | "acoustics" => enter_count == sample_ticks,
            "metabolism_viral" => {
                sample_ticks % PATHO_HOST_CADENCE_TICKS == 0
                    && sample_ticks % PATHO_FIELD_CADENCE_TICKS == 0
                    && span_count("metabolism") == sample_ticks
                    && span_count("patho_excise") == sample_ticks / 8
                    && span_count("patho_hosts") == sample_ticks / PATHO_HOST_CADENCE_TICKS
                    && span_count("patho_field") == sample_ticks / PATHO_FIELD_CADENCE_TICKS
            }
            "l1_flux" => enter_count == sample_ticks * 2 + (sample_ticks / 8) * 6,
            "l2_dev_weather" => {
                span_count("l2_weather") == 1
                    && geo_l2_weather_refreshed
                    && span_count("l2_somatic_dev") >= 1
            }
            "bookkeeping" => enter_count == sample_ticks * 5 + (sample_ticks / 8) * 4,
            "planet" => {
                span_count("planet") == sample_ticks
                    && span_count("planet_weathering") == 0
                    && planet_weathering_root_idx.is_finite()
                    && planet_weathering_root_idx > 0.0
                    && planet_weathering_call_ms >= 0.0
                    && planet_l3_l6_geo_years > 0
                    && planet_l3_l6_orb_years > 0
                    && planet_l3_l6_conservation_ok
                    && planet_l3_l6_pending_jobs == 0
            }
            _ => false,
        };
        if !coverage_ok {
            observed_all_phases = false;
        }
        let budget = budgets[idx];
        let overrun = core_ms / budget;
        sum_core_ms += core_ms;
        if overrun > max_overrun {
            max_overrun = overrun;
        }
        phases.push(json!({
            "phase": spec.name,
            "budget_core_ms": budget,
            "measured_core_ms_per_tick": core_ms,
            "overrun_factor": overrun,
            "enter_count": enter_count,
            "coverage_ok": coverage_ok,
            "sub_spans": sub_spans,
            "passed": coverage_ok && overrun <= overrun_max
        }));
    }

    let mut live_w = World::new_with_profile(CANONICAL_SEED, PhysicsProfile::V21Base)
        .map_err(anyhow::Error::msg)?;
    enable_r2b_production_flags(&mut live_w);
    live_w.advance(4096).map_err(anyhow::Error::msg)?;
    let live_ticks = 8192u64;
    let live_start = Instant::now();
    live_w.advance(4096 + live_ticks).map_err(anyhow::Error::msg)?;
    let live_wall = live_start.elapsed().as_secs_f64().max(1e-6);
    let live_tps = live_ticks as f64 / live_wall;

    let saturated_ref_tps = (1000.0 * ref_cores) / sum_core_ms.max(1e-6);
    let wall_core_ms_per_tick = wall_1core_s * 1000.0 / (sample_ticks.max(1) as f64);
    let unaccounted_wall_core_ms_per_tick = wall_core_ms_per_tick
        - (sum_core_ms - planet_l3_l6_amortized_ms - planet_weathering_amortized_ms);
    let metabolism_enter_count = span_count("metabolism");
    let metabolism_core_ms_per_tick = span_ms("metabolism");
    let patho_excise_enter_count = span_count("patho_excise");
    let patho_excise_core_ms_per_tick = span_ms("patho_excise");
    let patho_hosts_enter_count = span_count("patho_hosts");
    let patho_hosts_core_ms_per_tick = span_ms("patho_hosts");
    let patho_field_enter_count = span_count("patho_field");
    let patho_field_core_ms_per_tick = span_ms("patho_field");
    let metabolism_viral_core_ms_per_tick = metabolism_core_ms_per_tick
        + patho_excise_core_ms_per_tick
        + patho_hosts_core_ms_per_tick
        + patho_field_core_ms_per_tick;
    let metabolism_viral_overrun_factor = metabolism_viral_core_ms_per_tick / budgets[4];
    let l2_weather_enter_count = span_count("l2_weather");
    let l2_weather_core_ms_per_tick = span_ms("l2_weather");
    let l2_somatic_dev_enter_count = span_count("l2_somatic_dev");
    let l2_somatic_dev_core_ms_per_tick = span_ms("l2_somatic_dev");
    let l2_newborn_dev_enter_count = span_count("l2_newborn_dev");
    let l2_newborn_dev_core_ms_per_tick = span_ms("l2_newborn_dev");
    let l2_modal_dev_enter_count = span_count("l2_modal_dev");
    let l2_modal_dev_core_ms_per_tick = span_ms("l2_modal_dev");
    let l2_dev_enter_count =
        l2_somatic_dev_enter_count + l2_newborn_dev_enter_count + l2_modal_dev_enter_count;
    let l2_dev_core_ms_per_tick = l2_somatic_dev_core_ms_per_tick
        + l2_newborn_dev_core_ms_per_tick
        + l2_modal_dev_core_ms_per_tick;
    let host_par_tps = sample_ticks as f64 / wall_sat_s.max(1e-6);
    let phase_pass = phases.iter().all(|p| p["passed"].as_bool().unwrap_or(false));
    let total_pass = sum_core_ms <= total_budget_core_ms
        && wall_core_ms_per_tick + planet_l3_l6_amortized_ms + planet_weathering_amortized_ms
            <= total_budget_core_ms;
    let measured_8thread_tps_pass = measured_8thread_tps >= tps_min;
    let tps_pass =
        live_tps >= tps_min && saturated_ref_tps >= tps_min && measured_8thread_tps_pass;
    let cpu_budget_pass = init_free == free_target
        && init_sessile == sessile_target
        && post_warmup_free >= free_target
        && min_sample_free >= free_target
        && post_sample_free >= free_target
        && post_warmup_sessile == sessile_target
        && min_sample_sessile == sessile_target
        && post_sample_sessile == sessile_target
        && seeded_strains_active
        && geo_l2_weather_refreshed
        && world_audit_passed
        && workload_hashes_match
        && observed_all_phases
        && phase_pass
        && total_pass
        && live_tps >= tps_min
        && saturated_ref_tps >= tps_min;
    let work_closure_ok = r2b_work_closure_ok(&R2bWorkClosureInput {
        diag_hash_matches_timed,
        use_funded_target_slew: w_1.life.use_funded_target_slew,
        post_warmup_free_organisms: post_warmup_free as u64,
        audited_ticks: w_diag.life.stroke_work_audited_ticks,
        funded_ticks: w_diag.life.stroke_funded_ticks,
        fresh_paid_ticks: w_diag.life.stroke_fresh_paid_ticks,
        fresh_paid_uj: w_diag.life.stroke_fresh_paid_uj,
        escrow_only_ticks: w_diag.life.stroke_escrow_only_ticks,
        funded_audited_ticks: w_diag.life.stroke_work_funded_audited_ticks,
        peel_only_ticks: w_diag.life.stroke_work_peel_only_ticks,
        closure_violations: w_diag.life.stroke_work_closure_violations,
        unaudited_ticks: w_diag.life.stroke_work_unaudited_ticks,
        nonfinite_ticks: w_diag.life.stroke_work_nonfinite_ticks,
        zero_budget_ticks: w_diag.life.stroke_work_zero_budget_ticks,
        max_excess_j: w_diag.life.stroke_work_max_excess_j,
        work_pos_j_sum: w_diag.life.stroke_work_pos_j_sum,
        work_debited_j_sum: w_diag.life.stroke_work_debited_j_sum,
        timed_audited_quad_hits,
        timed_audited_quad_budget_fallbacks,
        timed_audited_quad_other_fallbacks,
        timed_audited_leg_oct_hits,
        timed_audited_leg_oct_budget_fallbacks,
        timed_audited_leg_oct_other_fallbacks,
        audited_quad_hits: w_diag.life.stroke_audited_quad_hits,
        audited_quad_budget_fallbacks: w_diag.life.stroke_audited_quad_budget_fallbacks,
        audited_quad_other_fallbacks: w_diag.life.stroke_audited_quad_other_fallbacks,
        audited_leg_oct_hits: w_diag.life.stroke_audited_leg_oct_hits,
        audited_leg_oct_budget_fallbacks: w_diag.life.stroke_audited_leg_oct_budget_fallbacks,
        audited_leg_oct_other_fallbacks: w_diag.life.stroke_audited_leg_oct_other_fallbacks,
    });
    let xpbd_r2b_pass = cpu_budget_pass
        && tps_pass
        && measured_8thread_tps >= 400.0
        && xpbd_core_ms <= 10.12
        && sum_core_ms <= total_budget_core_ms
        && work_closure_ok
        && (!w_1.life.use_funded_target_slew
            || (timed_audited_quad_hits > 0 && timed_audited_leg_oct_hits > 0));

    let mut out = serde_json::Map::new();
    out.insert("r2b_enabled_mode".into(), json!(true));
    out.insert("effective_flags".into(), effective_flags);
    out.insert("saturation_fixture".into(), json!(true));
    out.insert("free_organisms".into(), json!(init_free));
    out.insert("sessile_flora".into(), json!(init_sessile));
    out.insert("seeded_viral_strains_ok".into(), json!(seeded_strains_active));
    out.insert("seeded_viral_strain_ids".into(), json!(seeded_strains));
    out.insert("seeded_viral_strains_init_active".into(), json!(seeded_viral_strains_init_active));
    out.insert(
        "seeded_viral_strains_post_warmup_active".into(),
        json!(seeded_viral_strains_post_warmup_active),
    );
    out.insert(
        "seeded_viral_strains_post_sample_active".into(),
        json!(seeded_viral_strains_post_sample_active),
    );
    out.insert(
        "seeded_viral_strains_post_sample_active_load_umol".into(),
        json!(seeded_viral_strains_post_sample_active_load_umol),
    );
    out.insert(
        "seeded_viral_strains_post_sample_field_umol".into(),
        json!(seeded_viral_strains_post_sample_field_umol),
    );
    out.insert("seeded_viral_strains_active_individually".into(), json!(seeded_strains_active));
    out.insert("min_free_organisms_required".into(), json!(free_target));
    out.insert("min_sample_free_organisms".into(), json!(min_sample_free));
    out.insert("min_sample_sessile_flora".into(), json!(min_sample_sessile));
    out.insert("post_warmup_free_organisms".into(), json!(post_warmup_free));
    out.insert("post_warmup_sessile_flora".into(), json!(post_warmup_sessile));
    out.insert("post_sample_free_organisms".into(), json!(post_sample_free));
    out.insert("post_sample_sessile_flora".into(), json!(post_sample_sessile));
    out.insert("geo_l2_weather_phase".into(), json!(geo_l2_weather_phase));
    out.insert("geo_l2_weather_refreshed".into(), json!(geo_l2_weather_refreshed));
    out.insert("planet_weathering_reps".into(), json!(WEATHERING_REPS));
    out.insert("planet_weathering_call_ms".into(), json!(planet_weathering_call_ms));
    out.insert(
        "planet_weathering_amortized_core_ms_per_tick".into(),
        json!(planet_weathering_amortized_ms),
    );
    out.insert("planet_weathering_root_index".into(), json!(planet_weathering_root_idx));
    out.insert("planet_l3_l6_window_ticks".into(), json!(planet_window_ticks));
    out.insert("planet_l3_l6_wall_ms".into(), json!(planet_l3_l6_wall_ms));
    out.insert(
        "planet_l3_l6_amortized_core_ms_per_tick".into(),
        json!(planet_l3_l6_amortized_ms),
    );
    out.insert("planet_l3_l6_geological_years".into(), json!(planet_l3_l6_geo_years));
    out.insert("planet_l3_l6_orbital_years".into(), json!(planet_l3_l6_orb_years));
    out.insert("planet_l3_l6_pending_jobs_after".into(), json!(planet_l3_l6_pending_jobs));
    out.insert("planet_l3_l6_conservation_ok".into(), json!(planet_l3_l6_conservation_ok));
    out.insert("world_audit_passed".into(), json!(world_audit_passed));
    out.insert("workload_hashes_match".into(), json!(workload_hashes_match));
    out.insert("observed_all_phases".into(), json!(observed_all_phases));
    out.insert("sample_ticks".into(), json!(sample_ticks));
    out.insert("wall_seconds_1core".into(), json!(wall_1core_s));
    out.insert("wall_core_ms_per_tick".into(), json!(wall_core_ms_per_tick));
    out.insert(
        "unaccounted_wall_core_ms_per_tick".into(),
        json!(unaccounted_wall_core_ms_per_tick),
    );
    out.insert("metabolism_core_ms_per_tick".into(), json!(metabolism_core_ms_per_tick));
    out.insert("metabolism_enter_count".into(), json!(metabolism_enter_count));
    out.insert("patho_excise_core_ms_per_tick".into(), json!(patho_excise_core_ms_per_tick));
    out.insert("patho_excise_enter_count".into(), json!(patho_excise_enter_count));
    out.insert("patho_hosts_core_ms_per_tick".into(), json!(patho_hosts_core_ms_per_tick));
    out.insert("patho_hosts_enter_count".into(), json!(patho_hosts_enter_count));
    out.insert("patho_field_core_ms_per_tick".into(), json!(patho_field_core_ms_per_tick));
    out.insert("patho_field_enter_count".into(), json!(patho_field_enter_count));
    out.insert("patho_host_cadence_ticks".into(), json!(PATHO_HOST_CADENCE_TICKS));
    out.insert("patho_field_cadence_ticks".into(), json!(PATHO_FIELD_CADENCE_TICKS));
    out.insert(
        "metabolism_viral_core_ms_per_tick".into(),
        json!(metabolism_viral_core_ms_per_tick),
    );
    out.insert("metabolism_viral_overrun_factor".into(), json!(metabolism_viral_overrun_factor));
    out.insert("l2_weather_core_ms_per_tick".into(), json!(l2_weather_core_ms_per_tick));
    out.insert("l2_weather_enter_count".into(), json!(l2_weather_enter_count));
    out.insert(
        "l2_somatic_dev_core_ms_per_tick".into(),
        json!(l2_somatic_dev_core_ms_per_tick),
    );
    out.insert("l2_somatic_dev_enter_count".into(), json!(l2_somatic_dev_enter_count));
    out.insert(
        "l2_newborn_dev_core_ms_per_tick".into(),
        json!(l2_newborn_dev_core_ms_per_tick),
    );
    out.insert("l2_newborn_dev_enter_count".into(), json!(l2_newborn_dev_enter_count));
    out.insert(
        "l2_modal_dev_core_ms_per_tick".into(),
        json!(l2_modal_dev_core_ms_per_tick),
    );
    out.insert("l2_modal_dev_enter_count".into(), json!(l2_modal_dev_enter_count));
    out.insert("l2_dev_core_ms_per_tick".into(), json!(l2_dev_core_ms_per_tick));
    out.insert("l2_dev_enter_count".into(), json!(l2_dev_enter_count));
    out.insert("wall_seconds_8threads".into(), json!(wall_8thread_s));
    out.insert("measured_8thread_saturated_tps".into(), json!(measured_8thread_tps));
    out.insert("wall_seconds_parallel".into(), json!(wall_sat_s));
    out.insert("host_rayon_threads".into(), json!(active_threads as usize));
    out.insert("host_parallel_saturated_tps".into(), json!(host_par_tps));
    out.insert("reference_cores".into(), json!(ref_cores as usize));
    out.insert("total_budget_core_ms".into(), json!(total_budget_core_ms));
    out.insert("measured_total_core_ms_per_tick".into(), json!(sum_core_ms));
    out.insert("max_phase_overrun_factor".into(), json!(max_overrun));
    out.insert("overrun_factor_max".into(), json!(overrun_max));
    out.insert("saturated_ref_8core_tps".into(), json!(saturated_ref_tps));
    out.insert("live_evolved_ticks_per_second".into(), json!(live_tps));
    out.insert("ticks_per_second_min".into(), json!(tps_min));
    out.insert("cpu_budget_pass".into(), json!(cpu_budget_pass));
    out.insert("measured_8thread_tps_pass".into(), json!(measured_8thread_tps_pass));
    out.insert("xpbd_core_ms".into(), json!(xpbd_core_ms));
    out.insert("xpbd_r2b_pass".into(), json!(xpbd_r2b_pass));
    out.insert(
        "r2b_work_diagnostics".into(),
        json!({
            "diag_hash_matches_timed": diag_hash_matches_timed,
            "work_closure_ok": work_closure_ok,
            "timed_audited_quad_hits": timed_audited_quad_hits,
            "timed_audited_quad_budget_fallbacks": timed_audited_quad_budget_fallbacks,
            "timed_audited_quad_other_fallbacks": timed_audited_quad_other_fallbacks,
            "timed_audited_leg_oct_hits": timed_audited_leg_oct_hits,
            "timed_audited_leg_oct_budget_fallbacks": timed_audited_leg_oct_budget_fallbacks,
            "timed_audited_leg_oct_other_fallbacks": timed_audited_leg_oct_other_fallbacks,
            "work_audit_active": w_diag.life.stroke_work_audit_active,
            "work_audited_ticks": w_diag.life.stroke_work_audited_ticks,
            "work_funded_ticks": w_diag.life.stroke_funded_ticks,
            "work_fresh_paid_ticks": w_diag.life.stroke_fresh_paid_ticks,
            "work_fresh_paid_uj": w_diag.life.stroke_fresh_paid_uj,
            "work_escrow_only_ticks": w_diag.life.stroke_escrow_only_ticks,
            "work_funded_audited_ticks": w_diag.life.stroke_work_funded_audited_ticks,
            "work_peel_only_ticks": w_diag.life.stroke_work_peel_only_ticks,
            "work_unaudited_ticks": w_diag.life.stroke_work_unaudited_ticks,
            "work_closure_violations": w_diag.life.stroke_work_closure_violations,
            "work_nonfinite_ticks": w_diag.life.stroke_work_nonfinite_ticks,
            "work_zero_budget_ticks": w_diag.life.stroke_work_zero_budget_ticks,
            "work_max_excess_j": w_diag.life.stroke_work_max_excess_j,
            "work_pos_j_sum": w_diag.life.stroke_work_pos_j_sum,
            "work_debited_j_sum": w_diag.life.stroke_work_debited_j_sum,
            "audited_quad_hits": w_diag.life.stroke_audited_quad_hits,
            "audited_quad_budget_fallbacks": w_diag.life.stroke_audited_quad_budget_fallbacks,
            "audited_quad_other_fallbacks": w_diag.life.stroke_audited_quad_other_fallbacks,
            "audited_leg_oct_hits": w_diag.life.stroke_audited_leg_oct_hits,
            "audited_leg_oct_budget_fallbacks": w_diag.life.stroke_audited_leg_oct_budget_fallbacks,
            "audited_leg_oct_other_fallbacks": w_diag.life.stroke_audited_leg_oct_other_fallbacks,
            "size_of_organism_bytes": std::mem::size_of::<sim_life::Organism>(),
        }),
    );
    out.insert("phases".into(), json!(phases));
    out.insert("passed".into(), json!(cpu_budget_pass && tps_pass && work_closure_ok));
    Ok(Value::Object(out))
}

pub fn run_viral_refusal_bench() -> Result<Value> {
    let mut arena = StrainArena::new();
    arena.reset_refusal_telemetry_at(1_000);
    let mut s0 = MobileStrain::new_excised(0, 1_000, 0xAAAA_BBBB_CCCC_DDDD, 1, [None, None]);
    s0.mut_rate = 1.20;
    let parent_id = arena.insert_custom(s0).map_err(anyhow::Error::msg)?;
    {
        let mut sess = PruneSession::new(&mut arena);
        sess.inc_active_hosts(parent_id);
        for k in 1..protocol::STRAIN_CAP {
            let sid = sess
                .try_insert_excised(
                    1_000,
                    0x1000_0000_0000_0000u64 ^ ((k as u64) * 0x9E37_79B9_7F4A_7C15),
                    k as u64 + 10,
                    [None, None],
                )
                .map_err(anyhow::Error::msg)?
                .ok_or_else(|| anyhow::anyhow!("expected free capacity at k={k}"))?;
            if k < 2_337 {
                sess.inc_active_hosts(sid);
            } else if k < 2_337 + 868 {
                sess.add_field_mass(sid, 1);
            } else {
                sess.inc_active_hosts(sid);
                sess.add_field_mass(sid, 1);
            }
        }
        sess.finish();
    }
    ensure!(
        arena.active_count() == protocol::STRAIN_CAP && arena.extant_count() == protocol::STRAIN_CAP,
        "arena must be saturated with 4096 extant strains"
    );
    // Warm the clean-at-cap snapshot once outside the timed loop? Test BOTH cold clean-at-cap
    // first refusal and amortized clean-at-cap refusals across 10,000 changed-daughter proposals.
    arena.reset_refusal_telemetry_at(1_000);
    let g = sim_life::development::basal(false);
    let mut draws_total = 0u64;
    let t0 = Instant::now();
    {
        let mut sess = PruneSession::new(&mut arena);
        while sess.arena_ref().mutation_capacity_refusals < 10_000 && draws_total < 200_000 {
            let ret = sess
                .try_mutate_daughter(
                    CANONICAL_SEED,
                    1_001 + (draws_total >> 6),
                    77,
                    parent_id,
                    &g,
                    false,
                    0.0,
                    draws_total,
                )
                .map_err(anyhow::Error::msg)?;
            std::hint::black_box(ret);
            draws_total += 1;
        }
        sess.finish();
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let refusals = arena.mutation_capacity_refusals;
    ensure!(
        refusals == 10_000,
        "expected 10000 refusals in viral refusal micro-bench, got {refusals} over {draws_total} draws"
    );
    ensure!(arena.last_refusal_resident == protocol::STRAIN_CAP);
    ensure!(arena.last_refusal_extant == protocol::STRAIN_CAP);
    ensure!(arena.last_refusal_removable_extinct == 0);
    let total_ms = elapsed_s * 1000.0;
    Ok(json!({
        "strain_cap": arena.effective_cap(),
        "draws_total": draws_total,
        "refusals": refusals,
        "unchanged_draws": arena.unchanged_mutation_draws,
        "total_ms": total_ms,
        "us_per_call": (elapsed_s * 1.0e6) / (draws_total.max(1) as f64),
        "us_per_refusal": (elapsed_s * 1.0e6) / (refusals.max(1) as f64),
        "last_refusal_resident": arena.last_refusal_resident,
        "last_refusal_extant": arena.last_refusal_extant,
        "last_refusal_extant_host_only": arena.last_refusal_extant_host_only,
        "last_refusal_extant_field_only": arena.last_refusal_extant_field_only,
        "last_refusal_extant_both": arena.last_refusal_extant_both,
        "last_refusal_removable_extinct": arena.last_refusal_removable_extinct,
    }))
}

fn profile_r2b_one<F>(label: &str, apply_flags: F) -> Result<Value>
where
    F: FnOnce(&mut World),
{
    let mut w = r2b_fixture(4096, 16384)
        .map_err(anyhow::Error::msg)?;
    apply_flags(&mut w);
    let _ = w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
    advance_world_ticks(&mut w, 8)?;
    w.audit().map_err(anyhow::Error::msg)?;

    let sample_ticks = 64u64;
    let need_no_prof = matches!(label, "cand" | "full_r2b");
    let mut w_1_no_prof = if need_no_prof { Some(w.clone()) } else { None };
    let mut w_1 = w.clone();
    let mut w_8 = w.clone();
    let mut w_8_diag = w.clone();
    let mut w_8_prof = w;

    w_1.life.profile_xpbd_enabled = true;
    w_1.life.profile_xpbd = sim_life::XpbdBreakdown::default();
    w_1.life.fused_stage_diag = Some(Box::default());
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let wall_1core_s = pool_1.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_1, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;
    w_1.audit().map_err(anyhow::Error::msg)?;

    let pool_8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let wall_8s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_8, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;
    w_8.audit().map_err(anyhow::Error::msg)?;

    w_8_prof.life.fused_stage_diag = Some(Box::default());
    let wall_8_prof_s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_8_prof, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;

    let xpbd_core_ms_no_prof = if let Some(ref mut w_np) = w_1_no_prof {
        w_np.life.profile_xpbd_enabled = false;
        w_np.life.fused_stage_diag = None;
        let (subscriber, timer_inner) = SpanTimer::new();
        pool_1.install(|| -> Result<()> {
            tracing::subscriber::with_default(subscriber, || {
                advance_world_ticks(w_np, sample_ticks)
            })
        })?;
        let stats = SpanTimer::snapshot(&timer_inner);
        let xpbd_ns = *stats.exclusive_ns.get("xpbd").unwrap_or(&0);
        Some((xpbd_ns as f64) / 1.0e6 / (sample_ticks as f64))
    } else {
        None
    };

    w_8_diag.life.profile_xpbd_enabled = false;
    w_8_diag.life.profile_p1_diag_enabled = true;
    w_8_diag.life.profile_p1_diag = sim_life::Pass1Diag::default();
    w_8_diag.life.fused_stage_diag = None;
    pool_8.install(|| -> Result<()> { advance_world_ticks(&mut w_8_diag, sample_ticks) })?;
    let p1d = &w_8_diag.life.profile_p1_diag;
    let d_ticks = p1d.ticks.max(1) as f64;
    let ms_div = d_ticks * 1.0e6;
    let p1_active: Vec<u64> = p1d.p1_worker_ns.iter().copied().filter(|&v| v > 0).collect();
    let p2_active: Vec<u64> = p1d.p2_worker_ns.iter().copied().filter(|&v| v > 0).collect();
    let p1_diag_8t = json!({
        "ticks": p1d.ticks,
        "fuse_vab_xpbd_ticks": p1d.fuse_vab_xpbd_ticks,
        "p1_worker_min_ms": p1_active.iter().copied().min().unwrap_or(0) as f64 / ms_div,
        "p1_worker_max_ms": p1_active.iter().copied().max().unwrap_or(0) as f64 / ms_div,
        "b1_wait_ms": p1d.p1_b1_wait_ns as f64 / ms_div,
        "b2_wait_ms": p1d.p1_b2_wait_ns as f64 / ms_div,
        "p2_worker_min_ms": p2_active.iter().copied().min().unwrap_or(0) as f64 / ms_div,
        "p2_worker_max_ms": p2_active.iter().copied().max().unwrap_or(0) as f64 / ms_div,
        "last_chunk_max_ms": p1d.p1_chunk_ns_samples.iter().copied().max().unwrap_or(0) as f64 / 1.0e6,
        "finisher_last_chunk_ms": p1d.p1_finisher_last_chunk_ns as f64 / ms_div,
        "p1_last_finish_ms": p1d.p1_last_finish_ns as f64 / ms_div,
        "p1_mean_finish_ms": p1d.p1_mean_finish_ns as f64 / ms_div,
        "p1_imbalance_ms": p1d.p1_per_tick_imbalance_ns as f64 / ms_div,
        "p2_last_finish_ms": p1d.p2_last_finish_ns as f64 / ms_div,
    });
    let fs_json = |d: Option<&sim_life::FusedStageDiag>, div: f64| -> Value {
        if let Some(d) = d {
            let ms = |ns: u64| ns as f64 / 1.0e6 / div;
            let mut m = serde_json::Map::new();
            let mut put = |k: &str, v: Value| {
                m.insert(k.to_string(), v);
            };
            put("total_life_ms", json!(ms(d.total_life_ns)));
            put("pre_broadcast_ms", json!(ms(d.pre_broadcast_ns)));
            put("stage0_wall_ms", json!(ms(d.stage0_wall_ns)));
            put("stage0_w0_merge_ms", json!(ms(d.stage0_w0_merge_ns)));
            put("stage0_cache_hits", json!(d.stage0_cache_hits));
            put("stage0_cache_misses", json!(d.stage0_cache_misses));
            put("stage_a_p1_wall_ms", json!(ms(d.stage_a_p1_wall_ns)));
            put("stage_b_wall_ms", json!(ms(d.stage_b_wall_ns)));
            put("stage_b_merge_ms", json!(ms(d.stage_b_merge_ns)));
            put("stage_c_p2_wall_ms", json!(ms(d.stage_c_p2_wall_ns)));
            put("post_p2_flora_drain_ms", json!(ms(d.post_p2_flora_drain_ns)));
            put("post_p5b_scatter_ms", json!(ms(d.post_p5b_scatter_ns)));
            put("post_p5b_crossed_ms", json!(ms(d.post_p5b_crossed_ns)));
            put("post_p5b_merge_ms", json!(ms(d.post_p5b_merge_ns)));
            put("p5b_crossed_orgs", json!(d.p5b_crossed_orgs));
            put("post_bc_overhead_ms", json!(ms(d.post_bc_overhead_ns)));
            put("swept_pred_ms", json!(ms(d.swept_pred_capture_ns)));
            put("swept_fast_skip_ticks", json!(d.swept_fast_skip_ticks));
            put("swept_sparse_ticks", json!(d.swept_sparse_ticks));
            put("swept_par_ticks", json!(d.swept_par_ticks));
            put("phase6_l1_visser_ms", json!(ms(d.phase6_l1_visser_ns)));
            put("phase6_l1_canopy_ms", json!(ms(d.phase6_l1_canopy_ns)));
            put("phase6_meta_holling_ms", json!(ms(d.phase6_meta_holling_ns)));
            put("phase6_meta_eco_prep_ms", json!(ms(d.phase6_meta_eco_prep_ns)));
            put("phase6_meta_org_slice_ms", json!(ms(d.phase6_meta_org_slice_ns)));
            put("phase6_l2_dev_ms", json!(ms(d.phase6_l2_dev_ns)));
            put("phase6_meta_repro_ms", json!(ms(d.phase6_meta_repro_ns)));
            put("phase6_other_ms", json!(ms(d.phase6_other_ns)));
            put("phase6_flora_csr_ms", json!(ms(d.phase6_flora_csr_ns)));
            put("phase6_resident_reval_ms", json!(ms(d.phase6_resident_reval_ns)));
            put("phase6_solvency_ms", json!(ms(d.phase6_solvency_ns)));
            put("phase6_land_ms", json!(ms(d.phase6_land_ns)));
            put("resident_tick_proj_hits", json!(d.resident_tick_proj_hits));
            put("resident_tick_proj_misses", json!(d.resident_tick_proj_misses));
            put("phase6_uv_total_ms", json!(ms(d.phase6_uv_total_ns)));
            put("phase6_uv_atten_rebuild_ms", json!(ms(d.phase6_uv_atten_rebuild_ns)));
            put("phase6_uv_cache_hits", json!(d.phase6_uv_cache_hits));
            put("phase6_uv_cache_misses", json!(d.phase6_uv_cache_misses));
            put("phase6_uv_need_cells_sum", json!(d.phase6_uv_need_cells_sum));
            put("l2_somatic_grown", json!(d.l2_somatic_grown));
            put("l2_somatic_need_cache_true", json!(d.l2_somatic_need_cache_true));
            put("l2_sync_mechanics_ms", json!(ms(d.l2_sync_mechanics_ns)));
            put("l2_refresh_biomech_ms", json!(ms(d.l2_refresh_biomech_ns)));
            put("l2_reconcile_act_energy_ms", json!(ms(d.l2_reconcile_act_energy_ns)));
            put("l2_somatic_modal_rebuilt", json!(d.l2_somatic_modal_rebuilt));
            put("l2_somatic_modal_ms", json!(ms(d.l2_somatic_modal_ns)));
            put("l2_modal_existing_rebuilt", json!(d.l2_modal_existing_rebuilt));
            put("l2_modal_existing_ms", json!(ms(d.l2_modal_existing_ns)));
            put("l2_modal_new_built", json!(d.l2_modal_new_built));
            put("l2_modal_new_failed", json!(d.l2_modal_new_failed));
            put("l2_modal_new_ms", json!(ms(d.l2_modal_new_ns)));
            put("audited_quad_internal_replays", json!(d.audited_quad_internal_replays));
            put("canopy_tick_proj_hits", json!(d.canopy_tick_proj_hits));
            put("canopy_tick_proj_misses", json!(d.canopy_tick_proj_misses));
            Value::Object(m)
        } else {
            Value::Null
        }
    };

    let pb = &w_1.life.profile_xpbd;
    let denom = pb.ticks.max(sample_ticks).max(1) as f64;
    let ns_to_ms = |ns: u64| ns as f64 / 1.0e6 / denom;
    let cnt_per_tick = |c: u64| c as f64 / denom;
    let mut xpbd_ms_json = serde_json::Map::new();
    for (k, v) in [
        ("pass1_total", ns_to_ms(pb.pass1_total_ns)),
        ("stage2_merge_sort", ns_to_ms(pb.stage2_merge_sort_ns)),
        ("run_flora", ns_to_ms(pb.run_flora_ns)),
        ("pass2_total", ns_to_ms(pb.pass2_total_ns)),
        ("p1_prep_cpg", ns_to_ms(pb.p1_prep_cpg_ns)),
        ("p1_prep_sync_floor", ns_to_ms(pb.p1_prep_sync_floor_ns)),
        ("p1_prep_dispatch", ns_to_ms(pb.p1_prep_dispatch_ns)),
        ("p1_prep_bucket", ns_to_ms(pb.p1_prep_bucket_ns)),
        ("p1_scalar_nonleg", ns_to_ms(pb.p1_scalar_nonleg_ns)),
        ("p1_scalar_leg", ns_to_ms(pb.p1_scalar_leg_ns)),
        ("p1_pel_web_solve", ns_to_ms(pb.p1_pel_web_solve_ns)),
        ("p1_pel_noweb_solve", ns_to_ms(pb.p1_pel_noweb_solve_ns)),
        ("p1_leg_oct_solve", ns_to_ms(pb.p1_leg_oct_solve_ns)),
        ("p1_leg_batch_solve", ns_to_ms(pb.p1_leg_batch_solve_ns)),
        ("p1_passive", ns_to_ms(pb.p1_passive_ns)),
        ("p1_rooted", ns_to_ms(pb.p1_rooted_ns)),
        ("p2_solve", ns_to_ms(pb.p2_solve_ns)),
        ("p2_leg_oct_solve", ns_to_ms(pb.p2_leg_oct_solve_ns)),
        ("p2_pel_web_solve", ns_to_ms(pb.p2_pel_web_solve_ns)),
        ("p2_pel_noweb_solve", ns_to_ms(pb.p2_pel_noweb_solve_ns)),
        ("p2_other_solve", ns_to_ms(pb.p2_other_solve_ns)),
        ("p2_post", ns_to_ms(pb.p2_post_ns)),
        ("p1_leg_oct_post", ns_to_ms(pb.p1_leg_oct_post_ns)),
        ("p1_pel_web_post", ns_to_ms(pb.p1_pel_web_post_ns)),
        ("p1_pel_noweb_post", ns_to_ms(pb.p1_pel_noweb_post_ns)),
        ("p1_leg_batch_post", ns_to_ms(pb.p1_leg_batch_post_ns)),
        ("capture_lane", ns_to_ms(pb.capture_lane_ns)),
        ("leg_oct_prep_ik", ns_to_ms(pb.leg_oct_prep_ik_ns)),
        ("leg_oct_jac", ns_to_ms(pb.leg_oct_jac_ns)),
        ("leg_oct_sweeps", ns_to_ms(pb.leg_oct_sweeps_ns)),
        ("leg_oct_finish", ns_to_ms(pb.leg_oct_finish_ns)),
    ] {
        xpbd_ms_json.insert(k.to_string(), json!(v));
    }

    Ok(json!({
        "config": label,
        "sample_ticks": sample_ticks,
        "wall_1core_ms_per_tick": wall_1core_s * 1000.0 / (sample_ticks as f64),
        "wall_8thread_tps": (sample_ticks as f64) / wall_8s.max(1e-9),
        "wall_8thread_ms_per_tick": wall_8s * 1000.0 / (sample_ticks as f64),
        "wall_8thread_prof_ms_per_tick": wall_8_prof_s * 1000.0 / (sample_ticks as f64),
        "xpbd_core_ms_no_prof": xpbd_core_ms_no_prof,
        "p1_diag_8t": p1_diag_8t,
        "leg_budget_rej_popcount_1t": w_1.life.fused_stage_diag.as_ref().map(|d| d.leg_budget_rej_popcount),
        "leg_scalar_fb_ms_per_tick_1t": w_1.life.fused_stage_diag.as_ref().map(|d| d.leg_scalar_fb_ns as f64 / (sample_ticks as f64 * 1.0e6)),
        "leg_budget_rej_popcount": w_8_prof.life.fused_stage_diag.as_ref().map(|d| d.leg_budget_rej_popcount),
        "leg_scalar_fb_ms_per_tick": w_8_prof.life.fused_stage_diag.as_ref().map(|d| d.leg_scalar_fb_ns as f64 / (sample_ticks as f64 * 1.0e6)),
        "effective_flags": r2b_flags_json(&w_1),
        "fused_stage_1t": fs_json(w_1.life.fused_stage_diag.as_deref(), sample_ticks as f64),
        "fused_stage_8t": fs_json(w_8_prof.life.fused_stage_diag.as_deref(), sample_ticks as f64),
        "xpbd_ms_per_tick": Value::Object(xpbd_ms_json),
        "counts_per_tick": {
            "p1_scalar_nonleg": cnt_per_tick(pb.p1_scalar_nonleg),
            "p1_scalar_leg": cnt_per_tick(pb.p1_scalar_leg),
            "p1_pel_web_quads": cnt_per_tick(pb.p1_pel_web_quads),
            "p1_pel_noweb_quads": cnt_per_tick(pb.p1_pel_noweb_quads),
            "p1_leg_octs": cnt_per_tick(pb.p1_leg_octs),
            "p1_leg_batch_orgs": cnt_per_tick(pb.p1_leg_batch_orgs),
            "p1_passive_orgs": cnt_per_tick(pb.p1_passive_orgs),
            "p1_rooted_orgs": cnt_per_tick(pb.p1_rooted_orgs),
            "p2_leg_octs": cnt_per_tick(pb.p2_leg_octs),
            "p2_pel_web_quads": cnt_per_tick(pb.p2_pel_web_quads),
            "p2_pel_noweb_quads": cnt_per_tick(pb.p2_pel_noweb_quads),
            "p2_pel_pairs": cnt_per_tick(pb.p2_pel_pairs),
            "p2_leg_scalars": cnt_per_tick(pb.p2_leg_scalars),
            "p2_pel_scalars": cnt_per_tick(pb.p2_pel_scalars),
            "breach_fallback_lanes": cnt_per_tick(pb.breach_fallback_lanes),
            "general_fallback_lanes": cnt_per_tick(pb.general_fallback_lanes),
        },
        "timed_audited_quad_hits": w_1.life.stroke_audited_quad_hits,
        "timed_audited_quad_budget_fallbacks": w_1.life.stroke_audited_quad_budget_fallbacks,
        "timed_audited_quad_other_fallbacks": w_1.life.stroke_audited_quad_other_fallbacks,
        "timed_audited_leg_oct_hits": w_1.life.stroke_audited_leg_oct_hits,
        "timed_audited_leg_oct_budget_fallbacks": w_1.life.stroke_audited_leg_oct_budget_fallbacks,
        "timed_audited_leg_oct_other_fallbacks": w_1.life.stroke_audited_leg_oct_other_fallbacks,
    }))
}

#[cfg(test)]
mod tests {
    use super::{R2bWorkClosureInput, r2b_work_closure_ok};

    #[test]
    fn r2b_work_closure_rejects_any_aggregate_excess_or_unfunded_work() {
        let deb = 40.13389576579293f64;
        let fresh_uj = 40_134_000u64;
        let base = || R2bWorkClosureInput {
            diag_hash_matches_timed: true,
            use_funded_target_slew: true,
            post_warmup_free_organisms: 4096,
            audited_ticks: 215_405,
            funded_ticks: 42_109,
            fresh_paid_ticks: 41_934,
            fresh_paid_uj: fresh_uj,
            escrow_only_ticks: 175,
            funded_audited_ticks: 42_109,
            peel_only_ticks: 0,
            closure_violations: 0,
            unaudited_ticks: 0,
            nonfinite_ticks: 0,
            zero_budget_ticks: 0,
            max_excess_j: 0.0,
            work_pos_j_sum: 2.1077456847735783,
            work_debited_j_sum: deb,
            timed_audited_quad_hits: 21_137,
            timed_audited_quad_budget_fallbacks: 0,
            timed_audited_quad_other_fallbacks: 1,
            timed_audited_leg_oct_hits: 16_320,
            timed_audited_leg_oct_budget_fallbacks: 2_551,
            timed_audited_leg_oct_other_fallbacks: 0,
            audited_quad_hits: 21_137,
            audited_quad_budget_fallbacks: 0,
            audited_quad_other_fallbacks: 1,
            audited_leg_oct_hits: 16_320,
            audited_leg_oct_budget_fallbacks: 2_551,
            audited_leg_oct_other_fallbacks: 0,
        };
        assert!(r2b_work_closure_ok(&base()));

        let mut eq = base();
        eq.work_pos_j_sum = deb;
        assert!(r2b_work_closure_ok(&eq));

        // Exact Astra R3 20 nJ excess counterexample must be rejected.
        let mut ex_20nj = base();
        ex_20nj.work_pos_j_sum = 40.13389578579293;
        assert!(!r2b_work_closure_ok(&ex_20nj));

        // 1-ULP excess must be rejected.
        let mut ex_1ulp = base();
        ex_1ulp.work_pos_j_sum = f64::from_bits(deb.to_bits() + 1);
        assert!(!r2b_work_closure_ok(&ex_1ulp));

        // 2e-7 J excess must be rejected.
        let mut ex_2e7 = base();
        ex_2e7.work_pos_j_sum = deb + 2.0e-7;
        assert!(!r2b_work_closure_ok(&ex_2e7));

        // Case P: zero funded audited ticks, zero debit, 2e-7 J positive work must be rejected.
        let mut zero_f = base();
        zero_f.funded_ticks = 0;
        zero_f.fresh_paid_ticks = 0;
        zero_f.fresh_paid_uj = 0;
        zero_f.escrow_only_ticks = 0;
        zero_f.funded_audited_ticks = 0;
        zero_f.work_pos_j_sum = 2.0e-7;
        zero_f.work_debited_j_sum = 0.0;
        assert!(!r2b_work_closure_ok(&zero_f));

        // Funded-event identity mismatch must be rejected.
        let mut id_bad = base();
        id_bad.funded_ticks = 42_110;
        id_bad.fresh_paid_ticks = 41_935;
        assert!(!r2b_work_closure_ok(&id_bad));

        // 1. Astra R4 Counterexample A: escrow-only without fresh payments cannot fund 40.134 J debit.
        let mut escrow_no_pay = base();
        escrow_no_pay.fresh_paid_ticks = 0;
        escrow_no_pay.fresh_paid_uj = 0;
        escrow_no_pay.escrow_only_ticks = 42_109;
        assert!(!r2b_work_closure_ok(&escrow_no_pay));

        // 2. Single escrow-only tick must obey exact < 1 uJ cap.
        let single_escrow_base = |deb_j: f64| R2bWorkClosureInput {
            diag_hash_matches_timed: true,
            use_funded_target_slew: true,
            post_warmup_free_organisms: 100,
            audited_ticks: 1,
            funded_ticks: 1,
            fresh_paid_ticks: 0,
            fresh_paid_uj: 0,
            escrow_only_ticks: 1,
            funded_audited_ticks: 1,
            peel_only_ticks: 0,
            closure_violations: 0,
            unaudited_ticks: 0,
            nonfinite_ticks: 0,
            zero_budget_ticks: 0,
            max_excess_j: 0.0,
            work_pos_j_sum: deb_j * 0.5,
            work_debited_j_sum: deb_j,
            timed_audited_quad_hits: 0,
            timed_audited_quad_budget_fallbacks: 0,
            timed_audited_quad_other_fallbacks: 0,
            timed_audited_leg_oct_hits: 0,
            timed_audited_leg_oct_budget_fallbacks: 0,
            timed_audited_leg_oct_other_fallbacks: 0,
            audited_quad_hits: 0,
            audited_quad_budget_fallbacks: 0,
            audited_quad_other_fallbacks: 0,
            audited_leg_oct_hits: 0,
            audited_leg_oct_budget_fallbacks: 0,
            audited_leg_oct_other_fallbacks: 0,
        };
        assert!(!r2b_work_closure_ok(&single_escrow_base(1.0e-6)));
        assert!(r2b_work_closure_ok(&single_escrow_base(
            sim_life::PREPAID_ESCROW_MAX_UJ * 1.0e-6
        )));

        // 3. fresh_paid_ticks vs fresh_paid_uj consistency.
        let mut stale_uj = base();
        stale_uj.fresh_paid_ticks = 0;
        stale_uj.escrow_only_ticks = 42_109;
        assert!(!r2b_work_closure_ok(&stale_uj));
        let mut under_uj = base();
        under_uj.fresh_paid_uj = under_uj.fresh_paid_ticks - 1;
        assert!(!r2b_work_closure_ok(&under_uj));

        // 4. Astra R4 Counterexample B: audited_ticks < min_simd_lanes (215_112) must be rejected.
        // 4 * (21137 + 0 + 1) + max(8 * 16320, 2551 + 0) = 84552 + 130560 = 215112.
        let mut miss_215107 = base();
        miss_215107.audited_ticks = 215_107;
        assert!(!r2b_work_closure_ok(&miss_215107));
        let mut miss_215111 = base();
        miss_215111.audited_ticks = 215_111;
        assert!(!r2b_work_closure_ok(&miss_215111));
        let mut exact_215112 = base();
        exact_215112.audited_ticks = 215_112;
        assert!(r2b_work_closure_ok(&exact_215112));

        // 5. funded_audited_ticks > audited_ticks must be rejected.
        let mut overcount = base();
        overcount.audited_ticks = 42_108;
        assert!(!r2b_work_closure_ok(&overcount));

        // 6. Legitimate peel_only: treated separately from audited_ticks.
        let mut peel = base();
        peel.funded_audited_ticks = 215_405;
        peel.peel_only_ticks = 1;
        peel.funded_ticks = 215_406;
        peel.fresh_paid_ticks = 215_406;
        peel.fresh_paid_uj = fresh_uj.max(215_406);
        peel.escrow_only_ticks = 0;
        assert!(r2b_work_closure_ok(&peel));

        let mut pure_peel = R2bWorkClosureInput {
            diag_hash_matches_timed: true,
            use_funded_target_slew: false,
            post_warmup_free_organisms: 10,
            audited_ticks: 0,
            funded_ticks: 1,
            fresh_paid_ticks: 1,
            fresh_paid_uj: 200_000,
            escrow_only_ticks: 0,
            funded_audited_ticks: 0,
            peel_only_ticks: 1,
            closure_violations: 0,
            unaudited_ticks: 0,
            nonfinite_ticks: 0,
            zero_budget_ticks: 0,
            max_excess_j: 0.0,
            work_pos_j_sum: 0.0,
            work_debited_j_sum: 0.0,
            timed_audited_quad_hits: 0,
            timed_audited_quad_budget_fallbacks: 0,
            timed_audited_quad_other_fallbacks: 0,
            timed_audited_leg_oct_hits: 0,
            timed_audited_leg_oct_budget_fallbacks: 0,
            timed_audited_leg_oct_other_fallbacks: 0,
            audited_quad_hits: 0,
            audited_quad_budget_fallbacks: 0,
            audited_quad_other_fallbacks: 0,
            audited_leg_oct_hits: 0,
            audited_leg_oct_budget_fallbacks: 0,
            audited_leg_oct_other_fallbacks: 0,
        };
        assert!(r2b_work_closure_ok(&pure_peel));
        pure_peel.use_funded_target_slew = true;
        assert!(!r2b_work_closure_ok(&pure_peel));

        // 7. Timed vs diagnostic SIMD counter mismatch when diag_hash_matches_timed=true must be rejected.
        let mut simd_mismatch = base();
        simd_mismatch.timed_audited_quad_hits -= 1;
        assert!(!r2b_work_closure_ok(&simd_mismatch));

        // 8. Astra R5 Counterexample A: oct hit+fallback coverage 8 * max(H, ceil((H + F) / 8)).
        // For H=16320, F=2551 + 111983 = 114534 => H+F = 130854 => ceil = 16357 => 8*16357 = 130856;
        // + 84552 quad lanes = 215408 > 215405.
        let mut oct_short = base();
        oct_short.timed_audited_leg_oct_other_fallbacks = 111_983;
        oct_short.audited_leg_oct_other_fallbacks = 111_983;
        assert!(!r2b_work_closure_ok(&oct_short));
        oct_short.audited_ticks = 215_408;
        assert!(r2b_work_closure_ok(&oct_short));

        let mut oct_short_simple = base();
        oct_short_simple.audited_ticks = 215_112;
        oct_short_simple.timed_audited_leg_oct_other_fallbacks = 111_690;
        oct_short_simple.audited_leg_oct_other_fallbacks = 111_690;
        assert!(!r2b_work_closure_ok(&oct_short_simple));

        let mut single_oct = base();
        single_oct.audited_ticks = 84_560;
        single_oct.timed_audited_leg_oct_hits = 1;
        single_oct.audited_leg_oct_hits = 1;
        single_oct.timed_audited_leg_oct_budget_fallbacks = 8;
        single_oct.audited_leg_oct_budget_fallbacks = 8;
        assert!(!r2b_work_closure_ok(&single_oct));
        single_oct.audited_ticks = 84_568;
        assert!(r2b_work_closure_ok(&single_oct));

        let mut zero_hits_bad_fb = base();
        zero_hits_bad_fb.timed_audited_leg_oct_hits = 0;
        zero_hits_bad_fb.audited_leg_oct_hits = 0;
        zero_hits_bad_fb.timed_audited_leg_oct_budget_fallbacks = 0;
        zero_hits_bad_fb.audited_leg_oct_budget_fallbacks = 0;
        zero_hits_bad_fb.timed_audited_leg_oct_other_fallbacks = 1;
        zero_hits_bad_fb.audited_leg_oct_other_fallbacks = 1;
        assert!(!r2b_work_closure_ok(&zero_hits_bad_fb));
        zero_hits_bad_fb.timed_audited_leg_oct_other_fallbacks = 8;
        zero_hits_bad_fb.audited_leg_oct_other_fallbacks = 8;
        assert!(r2b_work_closure_ok(&zero_hits_bad_fb));

        // 9. Astra R5 Counterexample B: legged budget rejections must not exceed funded_audited_ticks.
        let mut budget_fb_over = base();
        budget_fb_over.timed_audited_leg_oct_budget_fallbacks = 42_110;
        budget_fb_over.audited_leg_oct_budget_fallbacks = 42_110;
        assert!(!r2b_work_closure_ok(&budget_fb_over));
        budget_fb_over.timed_audited_leg_oct_budget_fallbacks = 42_109;
        budget_fb_over.audited_leg_oct_budget_fallbacks = 42_109;
        assert!(r2b_work_closure_ok(&budget_fb_over));

        let mut zero_fund_peel = base();
        zero_fund_peel.funded_audited_ticks = 0;
        zero_fund_peel.peel_only_ticks = 42_109;
        zero_fund_peel.work_pos_j_sum = 0.0;
        zero_fund_peel.work_debited_j_sum = 0.0;
        assert!(!r2b_work_closure_ok(&zero_fund_peel));
    }
}

#[derive(Clone, Debug)]
pub struct R2bWorkClosureInput {
    pub diag_hash_matches_timed: bool,
    pub use_funded_target_slew: bool,
    pub post_warmup_free_organisms: u64,
    pub audited_ticks: u64,
    pub funded_ticks: u64,
    pub fresh_paid_ticks: u64,
    pub fresh_paid_uj: u64,
    pub escrow_only_ticks: u64,
    pub funded_audited_ticks: u64,
    pub peel_only_ticks: u64,
    pub closure_violations: u64,
    pub unaudited_ticks: u64,
    pub nonfinite_ticks: u64,
    pub zero_budget_ticks: u64,
    pub max_excess_j: f64,
    pub work_pos_j_sum: f64,
    pub work_debited_j_sum: f64,
    pub timed_audited_quad_hits: u64,
    pub timed_audited_quad_budget_fallbacks: u64,
    pub timed_audited_quad_other_fallbacks: u64,
    pub timed_audited_leg_oct_hits: u64,
    pub timed_audited_leg_oct_budget_fallbacks: u64,
    pub timed_audited_leg_oct_other_fallbacks: u64,
    pub audited_quad_hits: u64,
    pub audited_quad_budget_fallbacks: u64,
    pub audited_quad_other_fallbacks: u64,
    pub audited_leg_oct_hits: u64,
    pub audited_leg_oct_budget_fallbacks: u64,
    pub audited_leg_oct_other_fallbacks: u64,
}

pub fn r2b_work_closure_ok(inp: &R2bWorkClosureInput) -> bool {
    let simd_match_ok = inp.timed_audited_quad_hits == inp.audited_quad_hits
        && inp.timed_audited_quad_budget_fallbacks == inp.audited_quad_budget_fallbacks
        && inp.timed_audited_quad_other_fallbacks == inp.audited_quad_other_fallbacks
        && inp.timed_audited_leg_oct_hits == inp.audited_leg_oct_hits
        && inp.timed_audited_leg_oct_budget_fallbacks == inp.audited_leg_oct_budget_fallbacks
        && inp.timed_audited_leg_oct_other_fallbacks == inp.audited_leg_oct_other_fallbacks;
    let quad_dispatches = inp
        .audited_quad_hits
        .checked_add(inp.audited_quad_budget_fallbacks)
        .and_then(|s| s.checked_add(inp.audited_quad_other_fallbacks));
    let leg_fallbacks = inp
        .audited_leg_oct_budget_fallbacks
        .checked_add(inp.audited_leg_oct_other_fallbacks);
    let oct_parity_ok = inp.audited_leg_oct_hits > 0
        || leg_fallbacks.is_some_and(|f| f % 8 == 0);
    let min_oct_batches = leg_fallbacks
        .and_then(|f| inp.audited_leg_oct_hits.checked_add(f))
        .map(|hf| {
            let ceil_octs = (hf / 8) + u64::from(hf % 8 != 0);
            inp.audited_leg_oct_hits.max(ceil_octs)
        });
    let min_simd_lanes = quad_dispatches
        .and_then(|qd| qd.checked_mul(4))
        .zip(min_oct_batches.and_then(|b| b.checked_mul(8)))
        .and_then(|(q_lanes, leg_lanes)| q_lanes.checked_add(leg_lanes));
    let simd_lane_coverage_ok =
        oct_parity_ok && min_simd_lanes.is_some_and(|min_l| inp.audited_ticks >= min_l);
    let budget_fallback_funded_ok =
        inp.audited_leg_oct_budget_fallbacks <= inp.funded_audited_ticks;

    let fresh_uj_ok = (inp.fresh_paid_ticks == 0 && inp.fresh_paid_uj == 0)
        || (inp.fresh_paid_ticks > 0 && inp.fresh_paid_uj >= inp.fresh_paid_ticks);
    let max_escrow_holders = inp.funded_audited_ticks.min(inp.post_warmup_free_organisms);
    let avail_uj = (inp.fresh_paid_uj as f64)
        + (max_escrow_holders as f64) * sim_life::PREPAID_ESCROW_MAX_UJ;
    let fp_guard = 1.0 + ((inp.funded_audited_ticks as f64) + 1.0) * (f64::EPSILON * 0.5);
    let max_debited_j = avail_uj * 1.0e-6 * fp_guard;

    let work_agg_ok = inp.work_pos_j_sum.is_finite()
        && inp.work_debited_j_sum.is_finite()
        && inp.max_excess_j.is_finite()
        && max_debited_j.is_finite()
        && inp.work_pos_j_sum >= 0.0
        && inp.work_debited_j_sum >= 0.0
        && inp.max_excess_j >= 0.0
        && inp.work_pos_j_sum <= inp.work_debited_j_sum
        && inp.work_debited_j_sum <= max_debited_j
        && (inp.funded_audited_ticks > 0
            || (inp.work_debited_j_sum == 0.0 && inp.work_pos_j_sum == 0.0));
    inp.diag_hash_matches_timed
        && simd_match_ok
        && simd_lane_coverage_ok
        && budget_fallback_funded_ok
        && fresh_uj_ok
        && inp.closure_violations == 0
        && inp.unaudited_ticks == 0
        && inp.nonfinite_ticks == 0
        && inp.zero_budget_ticks == 0
        && inp.max_excess_j == 0.0
        && inp.fresh_paid_ticks.checked_add(inp.escrow_only_ticks) == Some(inp.funded_ticks)
        && inp.funded_audited_ticks.checked_add(inp.peel_only_ticks) == Some(inp.funded_ticks)
        && inp.funded_audited_ticks <= inp.audited_ticks
        && work_agg_ok
        && (!inp.use_funded_target_slew || inp.audited_ticks > 0)
}

pub fn run_profile_r2b() -> Result<Value> {
    let cand = profile_r2b_one("cand", |_| {})?;
    let cand_plus_f1a = profile_r2b_one("cand_plus_f1a", |w| {
        w.life.set_p2_spatial_eps(0.15);
        w.life.set_optical_modes(true, false, false);
    })?;
    let cand_plus_f1b = profile_r2b_one("cand_plus_f1b", |w| {
        w.life.set_p2_spatial_eps(0.15);
        w.life.set_optical_modes(false, true, false);
    })?;
    let cand_plus_f2 = profile_r2b_one("cand_plus_f2", |w| {
        w.life.set_p2_spatial_eps(0.15);
        w.life.set_optical_modes(false, false, true);
    })?;
    let cand_plus_optical = profile_r2b_one("cand_plus_optical", |w| {
        w.life.set_p2_spatial_eps(0.15);
        w.life.set_optical_modes(true, true, true);
    })?;
    let cand_plus_r2_no_slew = profile_r2b_one("cand_plus_r2_no_slew", |w| {
        w.life.set_r2_modes(true, true, true, true, false);
    })?;
    let cand_plus_slew_only = profile_r2b_one("cand_plus_slew_only", |w| {
        w.life.set_r2_modes(false, false, false, false, true);
    })?;
    let full_r2b = profile_r2b_one("full_r2b", |w| {
        enable_r2b_production_flags(w);
    })?;
    Ok(json!({
        "configs": [
            cand,
            cand_plus_f1a,
            cand_plus_f1b,
            cand_plus_f2,
            cand_plus_optical,
            cand_plus_r2_no_slew,
            cand_plus_slew_only,
            full_r2b,
        ]
    }))
}

pub fn run_ab_slew() -> Result<Value> {
    let sample_ticks = 64u64;
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let pool_8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;

    let measure_ab_clean = |label: &str, slew_on: bool| -> Result<Value> {
        let mut w = r2b_fixture(4096, 16384)
            .map_err(anyhow::Error::msg)?;
        enable_r2b_production_flags(&mut w);
        if !slew_on {
            w.life.set_r2_modes(true, true, true, true, false);
        }
        let _ = w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
        advance_world_ticks(&mut w, 8)?;
        w.audit().map_err(anyhow::Error::msg)?;

        w.life.stroke_audited_quad_hits = 0;
        w.life.stroke_audited_quad_budget_fallbacks = 0;
        w.life.stroke_audited_quad_other_fallbacks = 0;
        w.life.stroke_audited_leg_oct_hits = 0;
        w.life.stroke_audited_leg_oct_budget_fallbacks = 0;
        w.life.stroke_audited_leg_oct_other_fallbacks = 0;
        w.life.profile_xpbd_enabled = false;
        w.life.profile_p1_diag_enabled = false;
        w.life.fused_stage_diag = None;
        w.life.track_stroke_telemetry = false;

        let mut w_1 = w.clone();
        let mut w_8 = w;

        let (subscriber, timer_inner) = SpanTimer::new();
        let wall_1core_s = pool_1.install(|| -> Result<f64> {
            let st = Instant::now();
            tracing::subscriber::with_default(subscriber, || {
                advance_world_ticks(&mut w_1, sample_ticks)
            })?;
            Ok(st.elapsed().as_secs_f64())
        })?;
        let wall_8thread_s = pool_8.install(|| -> Result<f64> {
            let st = Instant::now();
            advance_world_ticks(&mut w_8, sample_ticks)?;
            Ok(st.elapsed().as_secs_f64())
        })?;

        ensure!(w_1.audit().is_ok() && w_8.audit().is_ok(), "ab-slew audit failed on {label}");
        let h1 = w_1.hash().map_err(anyhow::Error::msg)?;
        let h8 = w_8.hash().map_err(anyhow::Error::msg)?;
        ensure!(h1 == h8, "ab-slew 1T vs 8T hash mismatch on {label}");

        let stats = SpanTimer::snapshot(&timer_inner);
        let span_count = |span: &str| -> u64 { *stats.enter_counts.get(span).unwrap_or(&0) };
        let span_ms = |span: &str| -> f64 {
            (*stats.exclusive_ns.get(span).unwrap_or(&0) as f64) / 1.0e6 / (sample_ticks as f64)
        };

        let mut phases = serde_json::Map::new();
        let mut total_core_ms = 0.0f64;
        for spec in MASTER_PHASES {
            let mut core_ms = 0.0f64;
            let mut enter_count = 0u64;
            for &sp in spec.spans {
                core_ms += span_ms(sp);
                enter_count += span_count(sp);
            }
            total_core_ms += core_ms;
            phases.insert(
                spec.name.to_string(),
                json!({
                    "core_ms": core_ms,
                    "enter_count": enter_count,
                }),
            );
        }

        let xpbd_core_ms = span_ms("xpbd");
        let l1_flux_ms = phases
            .get("l1_flux")
            .and_then(|v| v["core_ms"].as_f64())
            .unwrap_or(0.0);
        let l2_dev_weather_ms = phases
            .get("l2_dev_weather")
            .and_then(|v| v["core_ms"].as_f64())
            .unwrap_or(0.0);

        Ok(json!({
            "label": label,
            "slew_on": slew_on,
            "sample_ticks": sample_ticks,
            "wall_1core_ms_per_tick": wall_1core_s * 1000.0 / (sample_ticks as f64),
            "wall_8thread_tps": (sample_ticks as f64) / wall_8thread_s.max(1e-9),
            "wall_8thread_ms_per_tick": wall_8thread_s * 1000.0 / (sample_ticks as f64),
            "xpbd_core_ms": xpbd_core_ms,
            "l1_flux_ms": l1_flux_ms,
            "l2_dev_weather_ms": l2_dev_weather_ms,
            "l2_somatic_dev_ms": span_ms("l2_somatic_dev"),
            "total_core_ms": total_core_ms,
            "phases": Value::Object(phases),
            "audited_quad_hits": w_1.life.stroke_audited_quad_hits,
            "audited_quad_budget_fallbacks": w_1.life.stroke_audited_quad_budget_fallbacks,
            "audited_quad_other_fallbacks": w_1.life.stroke_audited_quad_other_fallbacks,
            "audited_leg_oct_hits": w_1.life.stroke_audited_leg_oct_hits,
            "audited_leg_oct_budget_fallbacks": w_1.life.stroke_audited_leg_oct_budget_fallbacks,
            "audited_leg_oct_other_fallbacks": w_1.life.stroke_audited_leg_oct_other_fallbacks,
            "hash": format!("{h1}"),
        }))
    };

    let full_r2b = measure_ab_clean("full_r2b", true)?;
    std::thread::sleep(std::time::Duration::from_secs(15));
    let full_minus_slew = measure_ab_clean("full_minus_slew", false)?;

    let f64_field = |v: &Value, k: &str| v[k].as_f64().unwrap_or(0.0);
    let delta_slew = json!({
        "xpbd_core_ms": f64_field(&full_r2b, "xpbd_core_ms") - f64_field(&full_minus_slew, "xpbd_core_ms"),
        "l1_flux_ms": f64_field(&full_r2b, "l1_flux_ms") - f64_field(&full_minus_slew, "l1_flux_ms"),
        "l2_dev_weather_ms": f64_field(&full_r2b, "l2_dev_weather_ms") - f64_field(&full_minus_slew, "l2_dev_weather_ms"),
        "l2_somatic_dev_ms": f64_field(&full_r2b, "l2_somatic_dev_ms") - f64_field(&full_minus_slew, "l2_somatic_dev_ms"),
        "total_core_ms": f64_field(&full_r2b, "total_core_ms") - f64_field(&full_minus_slew, "total_core_ms"),
        "wall_1core_ms_per_tick": f64_field(&full_r2b, "wall_1core_ms_per_tick") - f64_field(&full_minus_slew, "wall_1core_ms_per_tick"),
        "wall_8thread_ms_per_tick": f64_field(&full_r2b, "wall_8thread_ms_per_tick") - f64_field(&full_minus_slew, "wall_8thread_ms_per_tick"),
        "wall_8thread_tps": f64_field(&full_r2b, "wall_8thread_tps") - f64_field(&full_minus_slew, "wall_8thread_tps"),
    });

    // Non-timed diagnostic breakdown on fresh `full_r2b`.
    let mut w_base = r2b_fixture(4096, 16384)
        .map_err(anyhow::Error::msg)?;
    enable_r2b_production_flags(&mut w_base);
    let _ = w_base.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
    advance_world_ticks(&mut w_base, 8)?;

    let mut w_diag_1 = w_base.clone();
    let mut w_diag_8 = w_base.clone();
    let mut w_diag_8p1 = w_base;

    w_diag_1.life.profile_xpbd_enabled = true;
    w_diag_1.life.profile_xpbd = sim_life::XpbdBreakdown::default();
    w_diag_1.life.fused_stage_diag = Some(Box::default());
    sim_life::mechanics::set_ensure_cache_diag_enabled(true);
    let diag_1_res = pool_1.install(|| advance_world_ticks(&mut w_diag_1, sample_ticks));
    let (ec_misses, ec_arc_hits, ec_full_rebuilds) = sim_life::mechanics::take_ensure_cache_diag();
    diag_1_res?;

    w_diag_8.life.fused_stage_diag = Some(Box::default());
    pool_8.install(|| advance_world_ticks(&mut w_diag_8, sample_ticks))?;

    w_diag_8p1.life.profile_xpbd_enabled = false;
    w_diag_8p1.life.profile_p1_diag_enabled = true;
    w_diag_8p1.life.profile_p1_diag = sim_life::Pass1Diag::default();
    w_diag_8p1.life.fused_stage_diag = None;
    pool_8.install(|| advance_world_ticks(&mut w_diag_8p1, sample_ticks))?;

    let mut with_live_mechanics = 0usize;
    let mut with_actuator_energy = 0usize;
    let mut pelagic_with_actuator_energy = 0usize;
    let mut legged_with_actuator_energy = 0usize;
    let mut act_hist: BTreeMap<(usize, u8, bool), usize> = BTreeMap::new();
    for o in &w_diag_1.life.organisms {
        if !o.mechanics.pos.is_empty() {
            with_live_mechanics += 1;
        }
        if let Some((_n_act, nh_act, has_leg_prev)) = o.mechanics.actuator_energy_summary() {
            with_actuator_energy += 1;
            let is_legged = o.mechanics.cached_leggy_state() == 3 || has_leg_prev;
            if is_legged {
                legged_with_actuator_energy += 1;
            } else {
                pelagic_with_actuator_energy += 1;
            }
            *act_hist
                .entry((o.nodes, nh_act, o.has_hydro_node()))
                .or_insert(0) += 1;
        }
    }
    let histogram_vec: Vec<Value> = act_hist
        .into_iter()
        .map(|((n_nodes, nh_active, any_hydro), count)| {
            json!({
                "n_nodes": n_nodes,
                "nh_active": nh_active,
                "any_hydro": any_hydro,
                "count": count,
            })
        })
        .collect();

    let diag_l2_json = |d: Option<&sim_life::FusedStageDiag>| -> Value {
        if let Some(d) = d {
            let ms = |ns: u64| ns as f64 / 1.0e6 / (sample_ticks as f64);
            json!({
                "phase6_l1_canopy_ms": ms(d.phase6_l1_canopy_ns),
                "phase6_l2_dev_ms": ms(d.phase6_l2_dev_ns),
                "l2_somatic_grown": d.l2_somatic_grown,
                "l2_somatic_need_cache_true": d.l2_somatic_need_cache_true,
                "l2_sync_mechanics_ms": ms(d.l2_sync_mechanics_ns),
                "l2_refresh_biomech_ms": ms(d.l2_refresh_biomech_ns),
                "l2_reconcile_act_energy_ms": ms(d.l2_reconcile_act_energy_ns),
                "l2_somatic_modal_rebuilt": d.l2_somatic_modal_rebuilt,
                "l2_somatic_modal_ms": ms(d.l2_somatic_modal_ns),
            })
        } else {
            Value::Null
        }
    };

    let pb = &w_diag_1.life.profile_xpbd;
    let denom = pb.ticks.max(sample_ticks).max(1) as f64;
    let ns_to_ms = |ns: u64| ns as f64 / 1.0e6 / denom;
    let cnt_per_tick = |c: u64| c as f64 / denom;
    let p1d = &w_diag_8p1.life.profile_p1_diag;
    let p1_div = p1d.ticks.max(1) as f64 * 1.0e6;
    let p1_active: Vec<u64> = p1d.p1_worker_ns.iter().copied().filter(|&v| v > 0).collect();

    Ok(json!({
        "full_r2b": full_r2b,
        "full_minus_slew": full_minus_slew,
        "delta_slew": delta_slew,
        "w_diag": {
            "size_of_actuator_energy_state_bytes": sim_life::mechanics::actuator_energy_state_size_bytes(),
            "size_of_organism_bytes": std::mem::size_of::<sim_life::Organism>(),
            "free_organisms": w_diag_1.life.organisms.len(),
            "with_live_mechanics": with_live_mechanics,
            "with_actuator_energy": with_actuator_energy,
            "pelagic_with_actuator_energy": pelagic_with_actuator_energy,
            "legged_with_actuator_energy": legged_with_actuator_energy,
            "actuator_shape_histogram": histogram_vec,
            "ensure_cache_diag_1t": {
                "total_misses": ec_misses,
                "arc_clone_hits": ec_arc_hits,
                "full_rebuilds": ec_full_rebuilds,
                "misses_per_tick": ec_misses as f64 / (sample_ticks as f64),
            },
            "l2_subsplit_1t": diag_l2_json(w_diag_1.life.fused_stage_diag.as_deref()),
            "l2_subsplit_8t": diag_l2_json(w_diag_8.life.fused_stage_diag.as_deref()),
            "p1_diag_8t": {
                "p1_worker_min_ms": p1_active.iter().copied().min().unwrap_or(0) as f64 / p1_div,
                "p1_worker_max_ms": p1_active.iter().copied().max().unwrap_or(0) as f64 / p1_div,
                "p1_imbalance_ms": p1d.p1_per_tick_imbalance_ns as f64 / p1_div,
            },
            "leg_budget_rej_popcount_1t": w_diag_1.life.fused_stage_diag.as_ref().map(|d| d.leg_budget_rej_popcount),
            "leg_scalar_fb_ms_per_tick_1t": w_diag_1.life.fused_stage_diag.as_ref().map(|d| d.leg_scalar_fb_ns as f64 / (sample_ticks as f64 * 1.0e6)),
            "audited_quad_internal_replays_1t": w_diag_1.life.fused_stage_diag.as_ref().map(|d| d.audited_quad_internal_replays),
            "canopy_tick_proj_hits_1t": w_diag_1.life.fused_stage_diag.as_ref().map(|d| d.canopy_tick_proj_hits),
            "canopy_tick_proj_misses_1t": w_diag_1.life.fused_stage_diag.as_ref().map(|d| d.canopy_tick_proj_misses),
            "xpbd_ms_per_tick_1t": {
                "pass1_total": ns_to_ms(pb.pass1_total_ns),
                "p1_prep_cpg": ns_to_ms(pb.p1_prep_cpg_ns),
                "p1_prep_sync_floor": ns_to_ms(pb.p1_prep_sync_floor_ns),
                "p1_prep_dispatch": ns_to_ms(pb.p1_prep_dispatch_ns),
                "p1_prep_bucket": ns_to_ms(pb.p1_prep_bucket_ns),
                "p1_scalar_nonleg": ns_to_ms(pb.p1_scalar_nonleg_ns),
                "p1_scalar_leg": ns_to_ms(pb.p1_scalar_leg_ns),
                "p1_pel_web_solve": ns_to_ms(pb.p1_pel_web_solve_ns),
                "p1_pel_noweb_solve": ns_to_ms(pb.p1_pel_noweb_solve_ns),
                "p1_leg_oct_solve": ns_to_ms(pb.p1_leg_oct_solve_ns),
                "p1_leg_batch_solve": ns_to_ms(pb.p1_leg_batch_solve_ns),
                "p2_solve": ns_to_ms(pb.p2_solve_ns),
                "p2_post": ns_to_ms(pb.p2_post_ns),
            },
            "counts_per_tick_1t": {
                "p1_scalar_nonleg": cnt_per_tick(pb.p1_scalar_nonleg),
                "p1_scalar_leg": cnt_per_tick(pb.p1_scalar_leg),
                "p1_pel_web_quads": cnt_per_tick(pb.p1_pel_web_quads),
                "p1_pel_noweb_quads": cnt_per_tick(pb.p1_pel_noweb_quads),
                "p1_leg_octs": cnt_per_tick(pb.p1_leg_octs),
                "p1_leg_batch_orgs": cnt_per_tick(pb.p1_leg_batch_orgs),
                "p2_pel_web_quads": cnt_per_tick(pb.p2_pel_web_quads),
                "p2_pel_noweb_quads": cnt_per_tick(pb.p2_pel_noweb_quads),
                "p2_pel_pairs": cnt_per_tick(pb.p2_pel_pairs),
                "p2_leg_scalars": cnt_per_tick(pb.p2_leg_scalars),
                "p2_pel_scalars": cnt_per_tick(pb.p2_pel_scalars),
            },
        },
    }))
}
