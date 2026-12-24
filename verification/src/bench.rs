//! Gate 1 Saturated 9-Phase CPU Budget Profiler using a custom zero-dep `tracing::Subscriber`.
//! Measures real release per-phase core-ms/tick on the exact frozen load:
//! `4,096` free articulated organisms + `16,384` modal-reduced sessile flora + active Geo/Patho.
use crate::physics::physics_json;
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use sim_life::PhysicsProfile;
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

const PROFILE_SPAN_NAMES: [&str; 31] = [
    "xpbd",
    "xpbd_pass1",
    "xpbd_merge_sort_flora",
    "xpbd_pass2",
    "xpbd_phase5b",
    "brains",
    "vision",
    "acoustics",
    "metabolism",
    "meta_holling",
    "meta_eco_prep",
    "meta_org_slice",
    "meta_repro",
    "patho_excise",
    "patho_hosts",
    "patho_field",
    "l1_flux",
    "l1_visser",
    "l1_canopy",
    "l1_ocean_fvm",
    "l2_weather",
    "l2_somatic_dev",
    "l2_newborn_dev",
    "l2_modal_dev",
    "bookkeeping",
    "bk_refresh_env",
    "bk_sort_orgs",
    "bk_phase1_par",
    "bk_phase1_merge",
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

const PROFILE_PHASES: [PhaseSpec; 9] = [
    PhaseSpec {
        name: "xpbd",
        spans: &["xpbd", "xpbd_pass1", "xpbd_merge_sort_flora", "xpbd_pass2", "xpbd_phase5b"],
    },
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
        Self::new_for(&TRACKED_SPAN_NAMES)
    }

    fn new_for(tracked: &'static [&'static str]) -> (Self, Arc<Mutex<TimerInner>>) {
        let inner = Arc::new(Mutex::new(TimerInner::default()));
        (
            Self {
                next_id: AtomicU64::new(1),
                tracked,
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

pub fn run_saturation_bench(profile: PhysicsProfile) -> Result<Value> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let free_target = contract.get_u64("gate1.cpu", "free").map_err(anyhow::Error::msg)? as usize;
    let sessile_target = contract.get_u64("gate1.cpu", "sessile").map_err(anyhow::Error::msg)? as usize;
    let overrun_max = contract.get_f64("gate1.cpu", "overrun_factor_max").map_err(anyhow::Error::msg)?;
    let ref_cores = contract.get_f64("gate1.cpu", "reference_cores").map_err(anyhow::Error::msg)?;
    let tps_min = contract.get_f64("gate1.cpu", "ticks_per_second_min").map_err(anyhow::Error::msg)?;
    let budgets = contract.get_f64_vec("gate1.cpu", "phase_core_ms").map_err(anyhow::Error::msg)?;
    ensure!(budgets.len() == 9, "expected 9 phase CPU budgets in gates.toml");
    let total_budget_core_ms: f64 = budgets.iter().sum();

    // 1. Construct exact saturated 4,096 free + 16,384 sessile world without double-funding or skipped phases.
    let mut w = World::new_saturated_benchmark_with_profile(
        CANONICAL_SEED,
        free_target,
        sessile_target,
        profile,
    )
    .map_err(anyhow::Error::msg)?;
    let physics = physics_json(&w);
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
        "each seeded viral strain {:?} must maintain >= 4 umol non-latent intracellular infection and positive marine-only extracellular mass at tick 0",
        seeded_strains
    );
    w.audit().map_err(anyhow::Error::msg)?;
    let init_free = w.life.organisms.len();
    let init_sessile = w.life.sessile_flora.len();

    // Warmup 8 production `World::step()` ticks (cache warm), verify exact ledger conservation,
    // then clone identical warmed state for 1-core, 8-thread, and host-default parallel replay over ticks 9..=72.
    advance_world_ticks(&mut w, 8)?;
    w.audit().map_err(anyhow::Error::msg)?;
    let (seeded_viral_strains_post_warmup_active, _, _) =
        check_viral_persistence(&w, &seeded_strains);
    let post_warmup_free = w.life.organisms.len();
    let post_warmup_sessile = w.life.sessile_flora.len();

    let mut w_1 = w.clone();
    let mut w_8 = w.clone();
    let mut w_par = w;

    // 64 sample ticks (t = 9..=72) span 1 full 64-tick weather refresh (`t == 64`), 8 L1 ocean/field/excise
    // steps (`t % 8 == 0`), and 4 L1/L2 viral host+field steps (`t % 16 == 0`), ensuring identical production work across all 3 pools.
    let sample_ticks = 64u64;

    // Measure exact exclusive per-phase CPU core-ms/tick on a dedicated 1-thread pool
    // (1 thread == 1.0 physical core: zero SMT distortion, zero thread-barrier guessing!).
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

    // Explicit 8-thread Rayon pool wall throughput (matching reference_cores = 8) on identical state & ticks.
    let pool_8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let wall_8thread_s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_8, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;

    // Host-default Rayon pool on identical state & ticks.
    let wall_par_start = Instant::now();
    advance_world_ticks(&mut w_par, sample_ticks)?;
    let wall_sat_s = wall_par_start.elapsed().as_secs_f64();

    let world_audit_passed =
        w_1.audit().is_ok() && w_8.audit().is_ok() && w_par.audit().is_ok();
    ensure!(world_audit_passed, "world conservation audit failed after saturation sample");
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

    // Measure both low-cadence `planet` costs on 1 dedicated core:
    //  (a) the `t % 1024 == 0` world biotic root-weathering scan across saturated flora/land organisms, and
    //  (b) a full 1-model-year + `PLATE_DELAY` `planet_only` L3–L6 run with ledger closure.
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
    for (idx, spec) in MASTER_PHASES.iter().enumerate() {
        // On a 1-thread pool, measured exclusive wall ms/tick IS exact CPU core-ms/tick.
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

    // 2. Measure live canonical throughput (ticks/second on evolved world).
    let mut live_w =
        World::new_with_profile(CANONICAL_SEED, profile).map_err(anyhow::Error::msg)?;
    live_w.advance(4096).map_err(anyhow::Error::msg)?;
    let live_ticks = 8192u64;
    let live_start = Instant::now();
    live_w.advance(4096 + live_ticks).map_err(anyhow::Error::msg)?;
    let live_wall = live_start.elapsed().as_secs_f64().max(1e-6);
    let live_tps = live_ticks as f64 / live_wall;

    // Reference 8-core saturated throughput: `1000 * 8 / sum_core_ms`.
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
    let l2_dev_core_ms_per_tick =
        l2_somatic_dev_core_ms_per_tick + l2_newborn_dev_core_ms_per_tick + l2_modal_dev_core_ms_per_tick;
    let host_par_tps = sample_ticks as f64 / wall_sat_s.max(1e-6);
    let phase_pass = phases.iter().all(|p| p["passed"].as_bool().unwrap_or(false));
    let total_pass = sum_core_ms <= total_budget_core_ms
        && wall_core_ms_per_tick + planet_l3_l6_amortized_ms + planet_weathering_amortized_ms
            <= total_budget_core_ms;
    let measured_8thread_tps_pass = measured_8thread_tps >= tps_min;
    let tps_pass = live_tps >= tps_min && saturated_ref_tps >= tps_min && measured_8thread_tps_pass;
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
    let min_free_req = free_target;

    let mut out = serde_json::Map::new();
    out.insert("saturation_fixture".into(), json!(true));
    out.insert("physics".into(), physics);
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
    out.insert("min_free_organisms_required".into(), json!(min_free_req));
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
    out.insert("planet_l3_l6_amortized_core_ms_per_tick".into(), json!(planet_l3_l6_amortized_ms));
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
    out.insert("unaccounted_wall_core_ms_per_tick".into(), json!(unaccounted_wall_core_ms_per_tick));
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
    out.insert("metabolism_viral_core_ms_per_tick".into(), json!(metabolism_viral_core_ms_per_tick));
    out.insert("metabolism_viral_overrun_factor".into(), json!(metabolism_viral_overrun_factor));
    out.insert("l2_weather_core_ms_per_tick".into(), json!(l2_weather_core_ms_per_tick));
    out.insert("l2_weather_enter_count".into(), json!(l2_weather_enter_count));
    out.insert("l2_somatic_dev_core_ms_per_tick".into(), json!(l2_somatic_dev_core_ms_per_tick));
    out.insert("l2_somatic_dev_enter_count".into(), json!(l2_somatic_dev_enter_count));
    out.insert("l2_newborn_dev_core_ms_per_tick".into(), json!(l2_newborn_dev_core_ms_per_tick));
    out.insert("l2_newborn_dev_enter_count".into(), json!(l2_newborn_dev_enter_count));
    out.insert("l2_modal_dev_core_ms_per_tick".into(), json!(l2_modal_dev_core_ms_per_tick));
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
    out.insert("throughput_semantics".into(), json!("saturated_ref_8core_tps = 8000 / sum_core_ms (projected 8-core bound from 1-thread phase timings); measured_8thread_saturated_tps = actual 8-thread saturation loop"));
    out.insert("live_evolved_ticks_per_second".into(), json!(live_tps));
    out.insert("ticks_per_second_min".into(), json!(tps_min));
    out.insert("cpu_budget_pass".into(), json!(cpu_budget_pass));
    out.insert("measured_8thread_tps_pass".into(), json!(measured_8thread_tps_pass));
    out.insert("phases".into(), json!(phases));
    out.insert("passed".into(), json!(cpu_budget_pass && tps_pass));
    Ok(Value::Object(out))
}

/// Diagnostic 1-thread vs 8-thread per-phase & per-sub-span profiler on the exact Gate 1 saturation fixture.
pub fn run_profile_8t(profile: PhysicsProfile) -> Result<Value> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let free_target = contract.get_u64("gate1.cpu", "free").map_err(anyhow::Error::msg)? as usize;
    let sessile_target = contract.get_u64("gate1.cpu", "sessile").map_err(anyhow::Error::msg)? as usize;

    let mut w = World::new_saturated_benchmark_with_profile(
        CANONICAL_SEED,
        free_target,
        sessile_target,
        profile,
    )
    .map_err(anyhow::Error::msg)?;
    let physics = physics_json(&w);
    let seeded_strains = w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
    ensure!(
        seeded_strains.len() == 2 && seeded_strains[0] != seeded_strains[1],
        "expected 2 distinct seeded viral strains, got {:?}",
        seeded_strains
    );
    advance_world_ticks(&mut w, 8)?;
    w.audit().map_err(anyhow::Error::msg)?;

    let mut w_1 = w.clone();
    let mut w_8_raw = w.clone();
    let mut w_1_xpbd = w.clone();
    let mut w_8_diag = w.clone();
    let w_ab_base = w.clone();
    let mut w_8_prof = w;
    let sample_ticks = 64u64;

    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let (sub_1, inner_1) = SpanTimer::new_for(&PROFILE_SPAN_NAMES);
    let wall_1core_s = pool_1.install(|| -> Result<f64> {
        let st = Instant::now();
        tracing::subscriber::with_default(sub_1, || advance_world_ticks(&mut w_1, sample_ticks))?;
        Ok(st.elapsed().as_secs_f64())
    })?;

    let pool_8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let wall_8raw_s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_8_raw, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;

    let (sub_8, inner_8) = SpanTimer::new_for(&PROFILE_SPAN_NAMES);
    let wall_8prof_s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        tracing::subscriber::with_default(sub_8, || advance_world_ticks(&mut w_8_prof, sample_ticks))?;
        Ok(st.elapsed().as_secs_f64())
    })?;

    let world_audit_passed =
        w_1.audit().is_ok() && w_8_raw.audit().is_ok() && w_8_prof.audit().is_ok();
    ensure!(world_audit_passed, "world conservation audit failed after profile-8t");
    let h1 = w_1.hash().map_err(anyhow::Error::msg)?;
    let h8_raw = w_8_raw.hash().map_err(anyhow::Error::msg)?;
    let h8_prof = w_8_prof.hash().map_err(anyhow::Error::msg)?;
    let workload_hashes_match = h1 == h8_raw && h1 == h8_prof;

    w_1_xpbd.life.profile_xpbd_enabled = true;
    pool_1.install(|| advance_world_ticks(&mut w_1_xpbd, sample_ticks))?;
    let h1_xpbd = w_1_xpbd.hash().map_err(anyhow::Error::msg)?;
    ensure!(
        h1_xpbd == h1,
        "profile_xpbd_enabled altered 1T determinism: {h1_xpbd:?} != {h1:?}"
    );
    w_8_diag.life.profile_p1_diag_enabled = true;
    let wall_8diag_s = pool_8.install(|| -> Result<f64> {
        let st = Instant::now();
        advance_world_ticks(&mut w_8_diag, sample_ticks)?;
        Ok(st.elapsed().as_secs_f64())
    })?;
    let h8_diag = w_8_diag.hash().map_err(anyhow::Error::msg)?;
    ensure!(
        h8_diag == h1,
        "profile_p1_diag_enabled altered 8T determinism: {h8_diag:?} != {h1:?}"
    );
    let diag = &w_8_diag.life.profile_p1_diag;
    let diag_denom = diag.ticks.max(1) as f64;
    let diag_ns_to_ms = |ns: u64| ns as f64 / 1.0e6 / diag_denom;
    let p1_worker_busy_ms: [f64; 8] = std::array::from_fn(|i| diag_ns_to_ms(diag.p1_worker_ns[i]));
    let p1_flora_worker_ms: [f64; 8] =
        std::array::from_fn(|i| diag_ns_to_ms(diag.p1_flora_worker_ns[i]));
    let p2_worker_busy_ms: [f64; 8] = std::array::from_fn(|i| diag_ns_to_ms(diag.p2_worker_ns[i]));
    let p1_mean_ms = p1_worker_busy_ms.iter().sum::<f64>() / 8.0;
    let p1_max_ms = p1_worker_busy_ms.iter().copied().fold(0.0f64, f64::max);
    let p1_worker_imbalance_ratio = if p1_mean_ms > 0.0 {
        p1_max_ms / p1_mean_ms
    } else {
        0.0
    };
    let mut chunk_samples = diag.p1_chunk_ns_samples.clone();
    chunk_samples.sort_unstable();
    let chunk_pct_ms = |q: f64| -> f64 {
        if chunk_samples.is_empty() {
            0.0
        } else {
            let idx = (((chunk_samples.len() - 1) as f64) * q).round() as usize;
            chunk_samples[idx] as f64 / 1.0e6
        }
    };
    let mut top5_chunk_ms: Vec<f64> = chunk_samples
        .iter()
        .rev()
        .take(5)
        .map(|&ns| ns as f64 / 1.0e6)
        .collect();
    while top5_chunk_ms.len() < 5 {
        top5_chunk_ms.push(0.0);
    }
    let p1_last_finish_ms = diag_ns_to_ms(diag.p1_last_finish_ns);
    let p1_mean_finish_ms = diag_ns_to_ms(diag.p1_mean_finish_ns);
    let p1_tail_gap_ms = p1_last_finish_ms - p1_mean_finish_ms;
    let p1_b1_wait_ms = diag_ns_to_ms(diag.p1_b1_wait_ns);
    let p1_b2_wait_ms = diag_ns_to_ms(diag.p1_b2_wait_ns);
    let p1_mean_entry_ms = diag_ns_to_ms(diag.p1_mean_entry_ns);
    let p1_max_entry_ms = diag_ns_to_ms(diag.p1_max_entry_ns);
    let p1_mean_first_claim_ms = diag_ns_to_ms(diag.p1_mean_first_claim_ns);
    let p1_max_first_claim_ms = diag_ns_to_ms(diag.p1_max_first_claim_ns);
    let p1_per_tick_imbalance_ms = diag_ns_to_ms(diag.p1_per_tick_imbalance_ns);
    let p1_finisher_entry_ms = diag_ns_to_ms(diag.p1_finisher_entry_ns);
    let p1_finisher_busy_ms = diag_ns_to_ms(diag.p1_finisher_busy_ns);
    let p1_finisher_mean_rank = diag.p1_finisher_rank_sum as f64 / diag_denom;
    let p1_finisher_last_chunk_ms = diag_ns_to_ms(diag.p1_finisher_last_chunk_ns);
    let p2_last_finish_ms = diag_ns_to_ms(diag.p2_last_finish_ns);
    let hot_sway_occupied_cells = w_8_diag.life.sessile_flora.hot_sway_occupied_cells();
    let diag_8t_fused = json!({
        "wall_8t_diag_ms_per_tick": wall_8diag_s * 1000.0 / (sample_ticks as f64),
        "p1_worker_busy_ms": p1_worker_busy_ms,
        "p1_flora_worker_ms": p1_flora_worker_ms,
        "p1_sum_chunk_ms": diag_ns_to_ms(diag.p1_chunk_ns_sum),
        "p1_min_chunk_ms": chunk_pct_ms(0.0),
        "p1_p50_chunk_ms": chunk_pct_ms(0.50),
        "p1_p95_chunk_ms": chunk_pct_ms(0.95),
        "p1_p99_chunk_ms": chunk_pct_ms(0.99),
        "p1_max_chunk_ms": chunk_pct_ms(1.0),
        "p1_top5_chunk_ms": top5_chunk_ms,
        "p1_worker_imbalance_ratio": p1_worker_imbalance_ratio,
        "p1_last_finish_ms": p1_last_finish_ms,
        "p1_mean_finish_ms": p1_mean_finish_ms,
        "p1_tail_gap_ms": p1_tail_gap_ms,
        "p1_b1_wait_ms": p1_b1_wait_ms,
        "p1_b2_wait_ms": p1_b2_wait_ms,
        "p1_mean_entry_ms": p1_mean_entry_ms,
        "p1_max_entry_ms": p1_max_entry_ms,
        "p1_mean_first_claim_ms": p1_mean_first_claim_ms,
        "p1_max_first_claim_ms": p1_max_first_claim_ms,
        "p1_per_tick_imbalance_ms": p1_per_tick_imbalance_ms,
        "p1_finisher_entry_ms": p1_finisher_entry_ms,
        "p1_finisher_busy_ms": p1_finisher_busy_ms,
        "p1_finisher_mean_rank": p1_finisher_mean_rank,
        "p1_finisher_last_chunk_ms": p1_finisher_last_chunk_ms,
        "p2_last_finish_ms": p2_last_finish_ms,
        "hot_sway_occupied_cells": hot_sway_occupied_cells,
        "p2_worker_busy_ms": p2_worker_busy_ms,
        "bk_opt_snap_orgs_per_tick": diag.bk_opt_snap_orgs as f64 / diag_denom,
        "fuse_vab_xpbd_ticks": diag.fuse_vab_xpbd_ticks,
        "brain_calls_per_tick": diag.brain_calls as f64 / diag_denom,
        "brain_horiz_gt0_per_tick": diag.brain_horiz_gt0 as f64 / diag_denom,
        "brain_pred_upd_per_tick": diag.brain_pred_upd as f64 / diag_denom,
        "brain_pol_upd_per_tick": diag.brain_pol_upd as f64 / diag_denom,
    });
    let xp = &w_1_xpbd.life.profile_xpbd;
    let xp_denom = xp.ticks.max(1) as f64;
    let ns_to_ms = |ns: u64| ns as f64 / 1.0e6 / xp_denom;
    let p1_sub_ns = xp.p1_pel_web_solve_ns
        + xp.p1_pel_web_post_ns
        + xp.p1_pel_noweb_solve_ns
        + xp.p1_pel_noweb_post_ns
        + xp.p1_leg_oct_solve_ns
        + xp.p1_leg_oct_post_ns
        + xp.p1_leg_batch_solve_ns
        + xp.p1_leg_batch_post_ns
        + xp.p1_scalar_nonleg_ns
        + xp.p1_scalar_leg_ns
        + xp.p1_passive_ns
        + xp.p1_rooted_ns;
    let p1_prep_plus_flora_ms = ns_to_ms(xp.pass1_total_ns.saturating_sub(p1_sub_ns));
    let p1_prep_accounted_ns = p1_sub_ns
        + xp.p1_prep_cpg_ns
        + xp.p1_prep_sync_floor_ns
        + xp.p1_prep_dispatch_ns
        + xp.p1_prep_bucket_ns
        + xp.run_flora_ns;
    let p1_prep_unaccounted_ms = ns_to_ms(xp.pass1_total_ns.saturating_sub(p1_prep_accounted_ns));

    let wall_1core_ms = wall_1core_s * 1000.0 / (sample_ticks as f64);
    let wall_8raw_ms = wall_8raw_s * 1000.0 / (sample_ticks as f64);
    let wall_8prof_ms = wall_8prof_s * 1000.0 / (sample_ticks as f64);
    let profiler_overhead_ms = wall_8prof_ms - wall_8raw_ms;
    let measured_8thread_raw_tps = sample_ticks as f64 / wall_8raw_s.max(1e-9);
    let measured_8thread_prof_tps = sample_ticks as f64 / wall_8prof_s.max(1e-9);
    let overall_speedup_1t_to_8t = wall_1core_ms / wall_8raw_ms.max(1e-9);

    let stats_1 = SpanTimer::snapshot(&inner_1);
    let stats_8 = SpanTimer::snapshot(&inner_8);
    let span_count = |stats: &SpanStats, sp: &str| -> u64 {
        *stats.enter_counts.get(sp).unwrap_or(&0)
    };
    let span_ms = |stats: &SpanStats, sp: &str| -> f64 {
        (*stats.exclusive_ns.get(sp).unwrap_or(&0) as f64) / 1.0e6 / (sample_ticks as f64)
    };

    let mut phases = Vec::with_capacity(9);
    let mut sum_phases_1t_ms = 0.0f64;
    let mut sum_phases_8t_ms = 0.0f64;
    for spec in &PROFILE_PHASES {
        let mut core_1t_ms = 0.0f64;
        let mut wall_8t_ms = 0.0f64;
        let mut sub_spans = Vec::with_capacity(spec.spans.len());
        for &sp in spec.spans {
            let ms1 = span_ms(&stats_1, sp);
            let ms8 = span_ms(&stats_8, sp);
            core_1t_ms += ms1;
            wall_8t_ms += ms8;
            sub_spans.push(json!({
                "span": sp,
                "enter_count_1t": span_count(&stats_1, sp),
                "enter_count_8t": span_count(&stats_8, sp),
                "core_1t_ms": ms1,
                "wall_8t_ms": ms8,
                "speedup": if ms8 > 1e-9 { ms1 / ms8 } else { 0.0 },
                "share_8t_pct": 100.0 * ms8 / wall_8prof_ms.max(1e-9),
            }));
        }
        sum_phases_1t_ms += core_1t_ms;
        sum_phases_8t_ms += wall_8t_ms;
        phases.push(json!({
            "phase": spec.name,
            "core_1t_ms": core_1t_ms,
            "wall_8t_ms": wall_8t_ms,
            "speedup": if wall_8t_ms > 1e-9 { core_1t_ms / wall_8t_ms } else { 0.0 },
            "share_8t_pct": 100.0 * wall_8t_ms / wall_8prof_ms.max(1e-9),
            "sub_spans": sub_spans,
        }));
    }

    let unaccounted_1t_ms = wall_1core_ms - sum_phases_1t_ms;
    let unaccounted_8t_ms = wall_8prof_ms - sum_phases_8t_ms;

    let xpbd_breakdown_1t = {
        let mut m = serde_json::Map::new();
        m.insert("ticks".into(), json!(xp.ticks));
        m.insert("pass1_total_ms".into(), json!(ns_to_ms(xp.pass1_total_ns)));
        m.insert("stage2_merge_sort_ms".into(), json!(ns_to_ms(xp.stage2_merge_sort_ns)));
        m.insert("run_flora_ms".into(), json!(ns_to_ms(xp.run_flora_ns)));
        m.insert("pass2_total_ms".into(), json!(ns_to_ms(xp.pass2_total_ns)));
        m.insert("p1_prep_plus_flora_ms".into(), json!(p1_prep_plus_flora_ms));
        m.insert("p1_prep_unaccounted_ms".into(), json!(p1_prep_unaccounted_ms));
        m.insert("p1_pel_web_quads_per_tick".into(), json!(xp.p1_pel_web_quads as f64 / xp_denom));
        m.insert("p1_pel_web_solve_ms".into(), json!(ns_to_ms(xp.p1_pel_web_solve_ns)));
        m.insert("p1_pel_web_post_ms".into(), json!(ns_to_ms(xp.p1_pel_web_post_ns)));
        m.insert("p1_pel_noweb_quads_per_tick".into(), json!(xp.p1_pel_noweb_quads as f64 / xp_denom));
        m.insert("p1_pel_noweb_solve_ms".into(), json!(ns_to_ms(xp.p1_pel_noweb_solve_ns)));
        m.insert("p1_pel_noweb_post_ms".into(), json!(ns_to_ms(xp.p1_pel_noweb_post_ns)));
        m.insert("p1_leg_octs_per_tick".into(), json!(xp.p1_leg_octs as f64 / xp_denom));
        m.insert("p1_leg_oct_solve_ms".into(), json!(ns_to_ms(xp.p1_leg_oct_solve_ns)));
        m.insert("p1_leg_oct_post_ms".into(), json!(ns_to_ms(xp.p1_leg_oct_post_ns)));
        m.insert("p1_leg_batches_per_tick".into(), json!(xp.p1_leg_batches as f64 / xp_denom));
        m.insert("p1_leg_batch_orgs_per_tick".into(), json!(xp.p1_leg_batch_orgs as f64 / xp_denom));
        m.insert("p1_leg_batch_solve_ms".into(), json!(ns_to_ms(xp.p1_leg_batch_solve_ns)));
        m.insert("p1_leg_batch_post_ms".into(), json!(ns_to_ms(xp.p1_leg_batch_post_ns)));
        m.insert("p1_scalar_nonleg_per_tick".into(), json!(xp.p1_scalar_nonleg as f64 / xp_denom));
        m.insert("p1_scalar_nonleg_ms".into(), json!(ns_to_ms(xp.p1_scalar_nonleg_ns)));
        m.insert("p1_scalar_leg_per_tick".into(), json!(xp.p1_scalar_leg as f64 / xp_denom));
        m.insert("p1_scalar_leg_ms".into(), json!(ns_to_ms(xp.p1_scalar_leg_ns)));
        m.insert("p1_passive_orgs_per_tick".into(), json!(xp.p1_passive_orgs as f64 / xp_denom));
        m.insert("p1_passive_ms".into(), json!(ns_to_ms(xp.p1_passive_ns)));
        m.insert("p1_rooted_orgs_per_tick".into(), json!(xp.p1_rooted_orgs as f64 / xp_denom));
        m.insert("p1_rooted_ms".into(), json!(ns_to_ms(xp.p1_rooted_ns)));
        m.insert("p2_leg_octs_per_tick".into(), json!(xp.p2_leg_octs as f64 / xp_denom));
        m.insert("p2_pel_web_quads_per_tick".into(), json!(xp.p2_pel_web_quads as f64 / xp_denom));
        m.insert("p2_pel_noweb_quads_per_tick".into(), json!(xp.p2_pel_noweb_quads as f64 / xp_denom));
        m.insert("p2_leg_batches_per_tick".into(), json!(xp.p2_leg_batches as f64 / xp_denom));
        m.insert("p2_pel_pairs_per_tick".into(), json!(xp.p2_pel_pairs as f64 / xp_denom));
        m.insert("p2_leg_scalars_per_tick".into(), json!(xp.p2_leg_scalars as f64 / xp_denom));
        m.insert("p2_pel_scalars_per_tick".into(), json!(xp.p2_pel_scalars as f64 / xp_denom));
        m.insert("p2_solve_ms".into(), json!(ns_to_ms(xp.p2_solve_ns)));
        m.insert("p2_post_ms".into(), json!(ns_to_ms(xp.p2_post_ns)));
        m.insert("breach_fallback_lanes_total".into(), json!(xp.breach_fallback_lanes));
        m.insert("general_fallback_lanes_total".into(), json!(xp.general_fallback_lanes));
        m.insert("hinge_cold_hits_total".into(), json!(xp.hinge_cold_hits));
        m.insert("dist_cold_hits_total".into(), json!(xp.dist_cold_hits));
        m.insert("p1_prep_cpg_ms".into(), json!(ns_to_ms(xp.p1_prep_cpg_ns)));
        m.insert("p1_prep_sync_floor_ms".into(), json!(ns_to_ms(xp.p1_prep_sync_floor_ns)));
        m.insert("p1_prep_dispatch_ms".into(), json!(ns_to_ms(xp.p1_prep_dispatch_ns)));
        m.insert("p1_prep_bucket_ms".into(), json!(ns_to_ms(xp.p1_prep_bucket_ns)));
        m.insert("capture_lane_ms".into(), json!(ns_to_ms(xp.capture_lane_ns)));
        m.insert("leg_oct_prep_ik_ms".into(), json!(ns_to_ms(xp.leg_oct_prep_ik_ns)));
        m.insert("leg_oct_jac_ms".into(), json!(ns_to_ms(xp.leg_oct_jac_ns)));
        m.insert("leg_oct_sweeps_ms".into(), json!(ns_to_ms(xp.leg_oct_sweeps_ns)));
        m.insert("leg_oct_finish_ms".into(), json!(ns_to_ms(xp.leg_oct_finish_ns)));
        m.insert("leg_oct_sw_edge_anc_ms".into(), json!(ns_to_ms(xp.leg_oct_sw_edge_anc_ns)));
        m.insert("leg_oct_sw_na_ms".into(), json!(ns_to_ms(xp.leg_oct_sw_na_ns)));
        m.insert("leg_oct_sw_contact_ms".into(), json!(ns_to_ms(xp.leg_oct_sw_contact_ns)));
        m.insert("web_tan_ms".into(), json!(ns_to_ms(xp.web_tan_ns)));
        m.insert("web_mass_ms".into(), json!(ns_to_ms(xp.web_mass_ns)));
        m.insert("web_aero_ms".into(), json!(ns_to_ms(xp.web_aero_ns)));
        m.insert("web_rft_ms".into(), json!(ns_to_ms(xp.web_rft_ns)));
        m.insert("web_sgs_edge_ms".into(), json!(ns_to_ms(xp.web_sgs_edge_ns)));
        m.insert("web_sgs_hgs_ms".into(), json!(ns_to_ms(xp.web_sgs_hgs_ns)));
        m.insert("web_sgs_hjac_ms".into(), json!(ns_to_ms(xp.web_sgs_hjac_ns)));
        m.insert("web_sgs_strut_ms".into(), json!(ns_to_ms(xp.web_sgs_strut_ns)));
        m.insert("web_fin_ms".into(), json!(ns_to_ms(xp.web_fin_ns)));
        m.insert("leg_oct_n_counts".into(), json!(xp.leg_oct_n_counts));
        m.insert("leg_oct_fallback_quads".into(), json!(xp.leg_oct_fallback_quads));
        m.insert("hinge_mode_quads".into(), json!(xp.hinge_mode_quads));
        m.insert("hc_pel_uv_total".into(), json!(xp.hc_pel_uv));
        m.insert("hc_pel_planar_total".into(), json!(xp.hc_pel_planar));
        m.insert("hc_pel_3d_col_total".into(), json!(xp.hc_pel_3d_col));
        m.insert("hc_pel_3d_fast_total".into(), json!(xp.hc_pel_3d_fast));
        m.insert("hc_pel_u3d_total".into(), json!(xp.hc_pel_u3d));
        m.insert("hc_pel_pm_mix_total".into(), json!(xp.hc_pel_pm_mix));
        m.insert("hc_gen_uv_total".into(), json!(xp.hc_gen_uv));
        m.insert("hc_gen_planar_total".into(), json!(xp.hc_gen_planar));
        m.insert("hc_gen_3d_col_total".into(), json!(xp.hc_gen_3d_col));
        m.insert("hc_gen_3d_fast_total".into(), json!(xp.hc_gen_3d_fast));
        m.insert("hc_gen_3d_oop_total".into(), json!(xp.hc_gen_3d_oop));
        m.insert("hc_gen_pm_mix_total".into(), json!(xp.hc_gen_pm_mix));
        serde_json::Value::Object(m)
    };
    let sizes = sim_life::struct_sizes_bytes();
    let struct_sizes_bytes = json!({
        "organism": sizes[0],
        "mechanics_cache": sizes[1],
        "predictive_forebrain": sizes[2],
        "local_sensory_input": sizes[3],
        "global_legged_job": sizes[4],
        "global_pelagic_job": sizes[5],
        "brain_and_sense": sim_life::brain_and_sense_size_bytes(),
    });

    let ab_pattern = [true, false, false, true, true, false, false, true];
    let ab_ticks = 32u64;
    let mut ab_blocks = Vec::with_capacity(ab_pattern.len());
    let mut ab_on_ms = Vec::with_capacity(4);
    let mut ab_off_ms = Vec::with_capacity(4);
    let mut ab_ref_hash: Option<String> = None;
    let mut ab_hashes_match = true;
    for (bi, &epoch_fused) in ab_pattern.iter().enumerate() {
        let mut w_ab = w_ab_base.clone();
        w_ab.life.disable_xpbd_epoch_fuse = !epoch_fused;
        let sec = pool_8.install(|| -> Result<f64> {
            let st = Instant::now();
            advance_world_ticks(&mut w_ab, ab_ticks)?;
            Ok(st.elapsed().as_secs_f64())
        })?;
        w_ab.audit().map_err(anyhow::Error::msg)?;
        let h = w_ab.hash().map_err(anyhow::Error::msg)?;
        if let Some(ref rh) = ab_ref_hash {
            if &h != rh {
                ab_hashes_match = false;
            }
        } else {
            ab_ref_hash = Some(h);
        }
        let ms_per_tick = sec * 1000.0 / (ab_ticks as f64);
        if epoch_fused {
            ab_on_ms.push(ms_per_tick);
        } else {
            ab_off_ms.push(ms_per_tick);
        }
        ab_blocks.push(json!({
            "block": bi,
            "epoch_fused": epoch_fused,
            "ms_per_tick": ms_per_tick,
        }));
    }
    ensure!(ab_hashes_match, "ab_epoch_same_vab world hash mismatch");
    let mean_f = |xs: &[f64]| xs.iter().sum::<f64>() / (xs.len().max(1) as f64);
    let median_f = |xs: &[f64]| {
        let mut v = xs.to_vec();
        v.sort_by(f64::total_cmp);
        0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
    };
    let fused_on_mean_ms = mean_f(&ab_on_ms);
    let fused_off_mean_ms = mean_f(&ab_off_ms);
    let fused_on_median_ms = median_f(&ab_on_ms);
    let fused_off_median_ms = median_f(&ab_off_ms);
    let ab_epoch_same_vab = json!({
        "ticks_per_block": ab_ticks,
        "hashes_match": ab_hashes_match,
        "fused_on_mean_ms": fused_on_mean_ms,
        "fused_off_mean_ms": fused_off_mean_ms,
        "delta_on_minus_off_ms": fused_on_mean_ms - fused_off_mean_ms,
        "fused_on_median_ms": fused_on_median_ms,
        "fused_off_median_ms": fused_off_median_ms,
        "delta_median_on_minus_off_ms": fused_on_median_ms - fused_off_median_ms,
        "blocks": ab_blocks,
    });

    Ok(json!({
        "physics": physics,
        "sample_ticks": sample_ticks,
        "world_audit_passed": world_audit_passed,
        "workload_hashes_match": workload_hashes_match,
        "wall_1core_ms_per_tick": wall_1core_ms,
        "wall_8thread_raw_ms_per_tick": wall_8raw_ms,
        "wall_8thread_prof_ms_per_tick": wall_8prof_ms,
        "profiler_overhead_ms_per_tick": profiler_overhead_ms,
        "measured_8thread_raw_tps": measured_8thread_raw_tps,
        "measured_8thread_prof_tps": measured_8thread_prof_tps,
        "overall_speedup_1t_to_8t": overall_speedup_1t_to_8t,
        "unaccounted_1t_ms_per_tick": unaccounted_1t_ms,
        "unaccounted_8t_ms_per_tick": unaccounted_8t_ms,
        "struct_sizes_bytes": struct_sizes_bytes,
        "xpbd_breakdown_1t": xpbd_breakdown_1t,
        "diag_8t_fused": diag_8t_fused,
        "ab_epoch_same_vab": ab_epoch_same_vab,
        "phases": phases,
    }))
}

fn synthetic_5node_walker() -> (sim_life::development::Graph, sim_life::mechanics::Mechanics) {
    use sim_life::development::{tissue, Graph, Node, K_TF, TISSUE_COUNT};
    use sim_life::mechanics::Mechanics;
    let mut tis = [0.0f64; TISSUE_COUNT];
    tis[tissue::STRUCTURE] = 0.55;
    tis[tissue::MUSCLE] = 0.45;
    let mk_node = |rest: [f64; 3], axis: [f64; 3], parent: Option<u8>, m_ap: f64, m_dv: f64, m_pd: f64, phi: f64, lvl: u8| Node {
        rest,
        axis,
        parent,
        radius_m: 0.005,
        level: lvl,
        voltage: -0.7,
        morphogen: [m_ap, m_dv, m_pd, phi],
        tf: [0.0; K_TF],
        tissue: tis,
        mineral: 0.2,
        invagination: 0.2,
        light_bar: 0.0,
        stress_bar: 0.0,
        module_id: 0,
        severed_stump: false,
        expected_children: 0,
    };
    let nodes = vec![
        mk_node([0.04, 0.0, 0.025], [1.0, 0.0, 0.0], None, 0.5, 0.0, 0.0, 0.0, 0),
        mk_node([-0.04, 0.0, 0.025], [-1.0, 0.0, 0.0], Some(0), -0.5, 0.0, 0.0, 0.0, 1),
        mk_node([0.02, 0.035, 0.0], [-0.2, 0.7, -0.7], Some(0), 0.3, 0.6, 0.5, 0.0, 1),
        mk_node([0.02, -0.035, 0.0], [-0.2, -0.7, -0.7], Some(0), 0.3, -0.6, 0.5, std::f64::consts::PI, 1),
        mk_node([-0.03, 0.035, 0.0], [0.1, 0.7, -0.7], Some(1), -0.4, 0.6, 0.5, 0.0, 2),
    ];
    let g = Graph {
        nodes,
        edges: vec![[0, 1], [0, 2], [0, 3], [1, 4]],
        webs: Vec::new(),
        revision: 0,
    };
    let mut m = Mechanics::from_graph(&g, [0.0, 0.0, 0.0]);
    let z_lo = (0..5)
        .map(|i| m.pos[i][2] - m.radii[i])
        .fold(f64::INFINITY, f64::min);
    if z_lo.is_finite() {
        m.translate([0.0, 0.0, -z_lo]);
    }
    m.velocity.fill([0.0; 3]);
    (g, m)
}

struct LeggedHarvestSpecimen {
    node_count: usize,
    sampled_tick: u64,
    org_id: u64,
    synthetic: bool,
    active_gait: bool,
    graph: sim_life::development::Graph,
    mech0: sim_life::mechanics::Mechanics,
    phase0: f64,
    amp: f64,
}

struct LeggedHarvest {
    specimens: Vec<LeggedHarvestSpecimen>,
    histogram: BTreeMap<usize, usize>,
    histogram_by_tick: BTreeMap<u64, BTreeMap<String, usize>>,
    spontaneous_dry_count: usize,
    land_state_count: usize,
    world_tick: u64,
}

fn harvest_converge_specimens(amp: f64) -> Result<LeggedHarvest> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let free_target = contract.get_u64("gate1.cpu", "free").map_err(anyhow::Error::msg)? as usize;
    let sessile_target = contract.get_u64("gate1.cpu", "sessile").map_err(anyhow::Error::msg)? as usize;

    let mut w = World::new_saturated_benchmark(CANONICAL_SEED, free_target, sessile_target)
        .map_err(anyhow::Error::msg)?;
    let seeded_strains = w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
    ensure!(
        seeded_strains.len() == 2 && seeded_strains[0] != seeded_strains[1],
        "expected 2 distinct seeded viral strains, got {:?}",
        seeded_strains
    );
    advance_world_ticks(&mut w, 8)?;
    w.audit().map_err(anyhow::Error::msg)?;

    let mut histogram: BTreeMap<usize, usize> = BTreeMap::new();
    let mut histogram_by_tick: BTreeMap<u64, BTreeMap<String, usize>> = BTreeMap::new();
    let mut sampled_counts: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut specimens: Vec<LeggedHarvestSpecimen> = Vec::new();
    let mut spontaneous_dry_count = 0usize;
    let mut land_state_count = 0usize;

    let harvest_specs = [(8u64, 0u64), (32u64, 24u64), (64u64, 32u64)];
    for &(target_tick, delta_ticks) in &harvest_specs {
        if delta_ticks > 0 {
            advance_world_ticks(&mut w, delta_ticks)?;
            w.audit().map_err(anyhow::Error::msg)?;
        }
        let sea = w.geo.sea_level_m(w.tick);
        let mut by_n_tick: BTreeMap<usize, Vec<(&sim_life::Organism, bool)>> = BTreeMap::new();
        let mut tick_hist: BTreeMap<usize, usize> = BTreeMap::new();
        for o in &w.life.organisms {
            if o.nodes < 5 || o.expr.muscle <= 0.02 {
                continue;
            }
            let n = o
                .mechanics
                .pos
                .len()
                .min(o.graph.nodes.len())
                .min(sim_life::development::MAX_NODES);
            if n < 5 {
                continue;
            }
            let c = o.cell % sim_geo::mesh::CELLS;
            let on_dry_land = w.geo.elevation_m(c, w.tick) >= sea;
            let rooted = o.sessile_anchored || o.modal_sway.is_some();
            let is_spontaneous_dry = o.land.is_none()
                && on_dry_land
                && !rooted
                && sim_life::mechanics::has_lateral_feet(&o.graph, n);
            if o.land.is_some() {
                land_state_count += 1;
            } else if is_spontaneous_dry {
                spontaneous_dry_count += 1;
            } else {
                continue;
            }
            let active_gait = o.mechanics.clone().cached_has_active_gait(&o.graph, n);
            *histogram.entry(n).or_insert(0) += 1;
            *tick_hist.entry(n).or_insert(0) += 1;
            by_n_tick.entry(n).or_default().push((o, active_gait));
        }
        histogram_by_tick.insert(
            target_tick,
            tick_hist
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        );
        for (n, mut list) in by_n_tick {
            if sampled_counts.contains(&n) {
                continue;
            }
            sampled_counts.insert(n);
            list.sort_by_key(|(o, act)| (!*act, o.id));
            let cap = if n <= 8 { 4 } else { 2 };
            for &(o, active_gait) in list.iter().take(cap) {
                let mut mech0 = o.mechanics.clone();
                let z_lo = (0..n)
                    .map(|i| mech0.pos[i][2] - mech0.radii[i])
                    .fold(f64::INFINITY, f64::min);
                if z_lo.is_finite() {
                    mech0.translate([0.0, 0.0, -z_lo]);
                }
                let phase0 = o.land.as_ref().map(|l| l.gait.phase).unwrap_or(o.cpg.phase);
                specimens.push(LeggedHarvestSpecimen {
                    node_count: n,
                    sampled_tick: target_tick,
                    org_id: o.id,
                    synthetic: false,
                    active_gait,
                    graph: o.graph.clone(),
                    mech0,
                    phase0,
                    amp,
                });
            }
        }
    }
    if !sampled_counts.contains(&5) {
        let (g, mech0) = synthetic_5node_walker();
        let mut m0 = mech0;
        let active_gait = m0.cached_has_active_gait(&g, 5);
        specimens.push(LeggedHarvestSpecimen {
            node_count: 5,
            sampled_tick: 0,
            org_id: 0,
            synthetic: true,
            active_gait,
            graph: g,
            mech0: m0,
            phase0: 0.0,
            amp,
        });
    }
    Ok(LeggedHarvest {
        specimens,
        histogram,
        histogram_by_tick,
        spontaneous_dry_count,
        land_state_count,
        world_tick: w.tick,
    })
}

/// Offline fixed-compliance convergence assay for legged 3D walking across live organisms.
pub fn run_converge_legged() -> Result<Value> {
    const ROLLOUT_TICKS: usize = 96;
    const GAIT_AMP: f64 = 0.85;
    const GROUND_MU: f64 = 0.78;
    let omega_per_tick = std::f64::consts::TAU * 1.2 * sim_life::mechanics::DT;

    let harvest = harvest_converge_specimens(GAIT_AMP)?;
    let specimens = harvest.specimens;
    let histogram = harvest.histogram;
    let histogram_by_tick = harvest.histogram_by_tick;
    let spontaneous_dry_count = harvest.spontaneous_dry_count;
    let land_state_count = harvest.land_state_count;
    let world_tick = harvest.world_tick;

    #[derive(Clone, Copy)]
    struct Cfg {
        name: &'static str,
        sub_n: usize,
        sweeps: usize,
        block3_na: bool,
    }
    let configs = [
        Cfg { name: "gold_sub32_sw16_scalar", sub_n: 32, sweeps: 16, block3_na: false },
        Cfg { name: "ref_sub64_sw16_scalar", sub_n: 64, sweeps: 16, block3_na: false },
        Cfg { name: "ref_sub64_sw32_scalar", sub_n: 64, sweeps: 32, block3_na: false },
        Cfg { name: "ref_sub4_sw64_scalar", sub_n: 4, sweeps: 64, block3_na: false },
        Cfg { name: "sub4_sw4_scalar", sub_n: 4, sweeps: 4, block3_na: false },
        Cfg { name: "sub4_sw5_scalar", sub_n: 4, sweeps: 5, block3_na: false },
        Cfg { name: "sub4_sw6_scalar", sub_n: 4, sweeps: 6, block3_na: false },
        Cfg { name: "sub4_sw8_scalar", sub_n: 4, sweeps: 8, block3_na: false },
        Cfg { name: "sub4_sw32_scalar", sub_n: 4, sweeps: 32, block3_na: false },
        Cfg { name: "sub4_sw4_block3", sub_n: 4, sweeps: 4, block3_na: true },
        Cfg { name: "sub4_sw5_block3", sub_n: 4, sweeps: 5, block3_na: true },
        Cfg { name: "sub4_sw6_block3", sub_n: 4, sweeps: 6, block3_na: true },
        Cfg { name: "sub4_sw8_block3", sub_n: 4, sweeps: 8, block3_na: true },
        Cfg { name: "gold_sub32_sw16_block3", sub_n: 32, sweeps: 16, block3_na: true },
        Cfg { name: "ref_sub64_sw32_block3", sub_n: 64, sweeps: 32, block3_na: true },
        Cfg { name: "ref_sub4_sw64_block3", sub_n: 4, sweeps: 64, block3_na: true },
        Cfg { name: "sub4_sw32_block3", sub_n: 4, sweeps: 32, block3_na: true },
    ];
    const GOLD_IDX: usize = 0;
    const SUB4_REF_IDX: usize = 3;
    const SW8_SCALAR_IDX: usize = 7;

    struct RolloutOutcome {
        final_pos: Vec<[f64; 3]>,
        com_xy_disp_m: f64,
        disp_xy: [f64; 2],
        yaw_rad: f64,
        mean_avg_normal_n: f64,
        max_edge_res_m: f64,
        max_anc_res_m: f64,
        max_na_res_m: f64,
        max_ground_pen_m: f64,
        block3_fallbacks_total: u64,
        nonfinite_recoveries_total: u64,
        wall_us_per_step: f64,
        worst_pre_state: Option<(sim_life::mechanics::Mechanics, usize, f64)>,
    }

    let rollout = |sp: &LeggedHarvestSpecimen, cfg: Cfg, capture_worst: bool| -> RolloutOutcome {
        let mut m = sp.mech0.clone();
        let c0 = m.center();
        let mut sum_avg_n = 0.0f64;
        let mut max_edge = 0.0f64;
        let mut max_anc = 0.0f64;
        let mut max_na = 0.0f64;
        let mut max_pen = 0.0f64;
        let mut fb_tot = 0u64;
        let mut nf_tot = 0u64;
        let mut worst_na_seen = -1.0f64;
        let mut worst_pre_state: Option<(sim_life::mechanics::Mechanics, usize, f64)> = None;
        let t0 = Instant::now();
        for tick in 0..ROLLOUT_TICKS {
            let phase = sp.phase0 + (tick as f64) * omega_per_tick;
            let pre_m = if capture_worst { Some(m.clone()) } else { None };
            let diag = m.step_legged_3d_ref(
                &sp.graph,
                phase,
                sp.amp,
                GROUND_MU,
                9.81,
                0.0,
                cfg.sub_n,
                cfg.sweeps,
                cfg.block3_na,
            );
            if let Some(pm) = pre_m {
                if diag.max_na_res_m > worst_na_seen {
                    worst_na_seen = diag.max_na_res_m;
                    worst_pre_state = Some((pm, tick, phase));
                }
            }
            sum_avg_n += diag.avg_normal_n;
            max_edge = max_edge.max(diag.max_edge_res_m);
            max_anc = max_anc.max(diag.max_anc_res_m);
            max_na = max_na.max(diag.max_na_res_m);
            max_pen = max_pen.max(diag.max_ground_pen_m);
            fb_tot += diag.block3_fallbacks;
            if diag.nonfinite_recovered {
                nf_tot += 1;
            }
        }
        let wall_us_per_step = (t0.elapsed().as_secs_f64() * 1.0e6) / (ROLLOUT_TICKS as f64);
        let cf = m.center();
        let dx = cf[0] - c0[0];
        let dy = cf[1] - c0[1];
        let yaw_rad = m
            .legged_world_heading(&sp.graph)
            .or_else(|| m.planar_yaw(&sp.graph))
            .unwrap_or(0.0);
        RolloutOutcome {
            final_pos: m.pos[..sp.node_count].to_vec(),
            com_xy_disp_m: dx.hypot(dy),
            disp_xy: [dx, dy],
            yaw_rad,
            mean_avg_normal_n: sum_avg_n / (ROLLOUT_TICKS as f64),
            max_edge_res_m: max_edge,
            max_anc_res_m: max_anc,
            max_na_res_m: max_na,
            max_ground_pen_m: max_pen,
            block3_fallbacks_total: fb_tot,
            nonfinite_recoveries_total: nf_tot,
            wall_us_per_step,
            worst_pre_state,
        }
    };

    const INIT_SWEEPS: [usize; 9] = [1, 2, 4, 5, 6, 8, 16, 32, 64];
    const WORST_SWEEPS: [usize; 5] = [4, 8, 16, 32, 64];

    #[derive(Default, Clone, Copy)]
    struct StepDecayAgg {
        max_na_res_m: f64,
        max_anc_res_m: f64,
        max_edge_res_m: f64,
        block3_fallbacks_total: u64,
    }

    let mut init_decay: BTreeMap<usize, Vec<(usize, bool, StepDecayAgg)>> = BTreeMap::new();
    let mut worst_decay: BTreeMap<usize, Vec<(usize, bool, StepDecayAgg)>> = BTreeMap::new();
    let mut anc_geom_by_n: BTreeMap<usize, (f64, f64, f64, f64)> = BTreeMap::new();

    let wrap_angle = |a: f64| -> f64 {
        let mut d = (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        if d <= -std::f64::consts::PI {
            d += std::f64::consts::TAU;
        }
        d
    };

    struct MetricRow {
        com_xy_disp_m: f64,
        com_xy_rel_err_vs_gold: f64,
        com_xy_vec_err_m: f64,
        yaw_err_rad_vs_gold: f64,
        max_node_pos_err_m_vs_gold: f64,
        normal_rel_err_vs_gold: f64,
        com_xy_rel_err_vs_sub4_ref: f64,
        com_xy_vec_err_m_vs_sub4_ref: f64,
        yaw_err_rad_vs_sub4_ref: f64,
        max_node_pos_err_m_vs_sub4_ref: f64,
        normal_rel_err_vs_sub4_ref: f64,
        mean_avg_normal_n: f64,
        max_edge_res_m: f64,
        max_anc_res_m: f64,
        max_na_res_m: f64,
        max_ground_pen_m: f64,
        block3_fallbacks_total: u64,
        nonfinite_recoveries_total: u64,
        wall_us_per_step: f64,
    }

    let mut per_n_rows: BTreeMap<usize, Vec<Vec<MetricRow>>> = BTreeMap::new();
    let mut per_n_meta: BTreeMap<usize, (usize, usize, usize, Vec<Value>)> = BTreeMap::new();

    for sp in &specimens {
        let entry = per_n_meta
            .entry(sp.node_count)
            .or_insert_with(|| (0, 0, 0, Vec::new()));
        entry.0 += 1;
        if sp.synthetic {
            entry.1 += 1;
        }
        if sp.active_gait {
            entry.2 += 1;
        }
        let init_geom = sp.mech0.clone().legged_anchor_geom(&sp.graph);

        let outcomes: Vec<RolloutOutcome> = configs
            .iter()
            .enumerate()
            .map(|(ci, &cfg)| rollout(sp, cfg, ci == SW8_SCALAR_IDX))
            .collect();
        let (mut worst_m, worst_tick, worst_phase) = outcomes[SW8_SCALAR_IDX]
            .worst_pre_state
            .clone()
            .unwrap_or_else(|| (sp.mech0.clone(), 0, sp.phase0));
        let worst_geom = worst_m.legged_anchor_geom(&sp.graph);
        entry.3.push(json!({
            "org_id": sp.org_id,
            "sampled_tick": sp.sampled_tick,
            "synthetic": sp.synthetic,
            "active_gait": sp.active_gait,
            "phase0": sp.phase0,
            "amp": sp.amp,
            "init_anc_sin_theta": init_geom.map(|g| g.0),
            "init_anc_edge_ratio": init_geom.map(|g| g.1),
            "worst_tick": worst_tick,
            "worst_anc_sin_theta": worst_geom.map(|g| g.0),
            "worst_anc_edge_ratio": worst_geom.map(|g| g.1),
        }));
        let geom_agg = anc_geom_by_n
            .entry(sp.node_count)
            .or_insert((f64::INFINITY, 0.0, f64::INFINITY, 0.0));
        if let Some((st, er)) = init_geom {
            geom_agg.0 = geom_agg.0.min(st);
            geom_agg.1 = geom_agg.1.max(er);
        }
        if let Some((st, er)) = worst_geom {
            geom_agg.2 = geom_agg.2.min(st);
            geom_agg.3 = geom_agg.3.max(er);
        }

        let init_vec = init_decay.entry(sp.node_count).or_insert_with(|| {
            let mut v = Vec::with_capacity(INIT_SWEEPS.len() * 2);
            for b3 in [false, true] {
                for &sw in &INIT_SWEEPS {
                    v.push((sw, b3, StepDecayAgg::default()));
                }
            }
            v
        });
        for &mut (sw, b3, ref mut agg) in init_vec.iter_mut() {
            let mut m = sp.mech0.clone();
            let d = m.step_legged_3d_ref(&sp.graph, sp.phase0, sp.amp, GROUND_MU, 9.81, 0.0, 4, sw, b3);
            agg.max_na_res_m = agg.max_na_res_m.max(d.max_na_res_m);
            agg.max_anc_res_m = agg.max_anc_res_m.max(d.max_anc_res_m);
            agg.max_edge_res_m = agg.max_edge_res_m.max(d.max_edge_res_m);
            agg.block3_fallbacks_total += d.block3_fallbacks;
        }

        let worst_vec = worst_decay.entry(sp.node_count).or_insert_with(|| {
            let mut v = Vec::with_capacity(WORST_SWEEPS.len() * 2);
            for b3 in [false, true] {
                for &sw in &WORST_SWEEPS {
                    v.push((sw, b3, StepDecayAgg::default()));
                }
            }
            v
        });
        for &mut (sw, b3, ref mut agg) in worst_vec.iter_mut() {
            let mut m = worst_m.clone();
            let d = m.step_legged_3d_ref(&sp.graph, worst_phase, sp.amp, GROUND_MU, 9.81, 0.0, 4, sw, b3);
            agg.max_na_res_m = agg.max_na_res_m.max(d.max_na_res_m);
            agg.max_anc_res_m = agg.max_anc_res_m.max(d.max_anc_res_m);
            agg.max_edge_res_m = agg.max_edge_res_m.max(d.max_edge_res_m);
            agg.block3_fallbacks_total += d.block3_fallbacks;
        }
        let gold = &outcomes[GOLD_IDX];
        let sub4_ref = &outcomes[SUB4_REF_IDX];
        let err_against = |out: &RolloutOutcome, reference: &RolloutOutcome| -> (f64, f64, f64, f64, f64) {
            let vec_err = (out.disp_xy[0] - reference.disp_xy[0])
                .hypot(out.disp_xy[1] - reference.disp_xy[1]);
            let rel_err = if reference.com_xy_disp_m > 1e-6 {
                vec_err / reference.com_xy_disp_m
            } else {
                vec_err
            };
            let yaw_err = wrap_angle(out.yaw_rad - reference.yaw_rad).abs();
            let pos_err = out
                .final_pos
                .iter()
                .zip(reference.final_pos.iter())
                .map(|(p, q)| {
                    let dx = p[0] - q[0];
                    let dy = p[1] - q[1];
                    let dz = p[2] - q[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .fold(0.0f64, f64::max);
            let norm_err = (out.mean_avg_normal_n - reference.mean_avg_normal_n).abs()
                / reference.mean_avg_normal_n.abs().max(1e-6);
            (rel_err, vec_err, yaw_err, pos_err, norm_err)
        };

        let rows_vec = per_n_rows
            .entry(sp.node_count)
            .or_insert_with(|| (0..configs.len()).map(|_| Vec::new()).collect());
        for (ci, out) in outcomes.iter().enumerate() {
            let (
                com_xy_rel_err_vs_gold,
                com_xy_vec_err_m,
                yaw_err_rad_vs_gold,
                max_node_pos_err_m_vs_gold,
                normal_rel_err_vs_gold,
            ) = err_against(out, gold);
            let (
                com_xy_rel_err_vs_sub4_ref,
                com_xy_vec_err_m_vs_sub4_ref,
                yaw_err_rad_vs_sub4_ref,
                max_node_pos_err_m_vs_sub4_ref,
                normal_rel_err_vs_sub4_ref,
            ) = err_against(out, sub4_ref);

            rows_vec[ci].push(MetricRow {
                com_xy_disp_m: out.com_xy_disp_m,
                com_xy_rel_err_vs_gold,
                com_xy_vec_err_m,
                yaw_err_rad_vs_gold,
                max_node_pos_err_m_vs_gold,
                normal_rel_err_vs_gold,
                com_xy_rel_err_vs_sub4_ref,
                com_xy_vec_err_m_vs_sub4_ref,
                yaw_err_rad_vs_sub4_ref,
                max_node_pos_err_m_vs_sub4_ref,
                normal_rel_err_vs_sub4_ref,
                mean_avg_normal_n: out.mean_avg_normal_n,
                max_edge_res_m: out.max_edge_res_m,
                max_anc_res_m: out.max_anc_res_m,
                max_na_res_m: out.max_na_res_m,
                max_ground_pen_m: out.max_ground_pen_m,
                block3_fallbacks_total: out.block3_fallbacks_total,
                nonfinite_recoveries_total: out.nonfinite_recoveries_total,
                wall_us_per_step: out.wall_us_per_step,
            });
        }
    }

    let mut groups: Vec<Value> = Vec::new();
    for (&n, rows_per_cfg) in &per_n_rows {
        let (cnt, synth_cnt, act_cnt, samples_meta) = &per_n_meta[&n];
        let mut cfg_json = Vec::with_capacity(configs.len());
        for (ci, cfg) in configs.iter().enumerate() {
            let rows = &rows_per_cfg[ci];
            let k = rows.len().max(1) as f64;
            let mean_of = |f: fn(&MetricRow) -> f64| -> f64 {
                rows.iter().map(f).sum::<f64>() / k
            };
            let max_of = |f: fn(&MetricRow) -> f64| -> f64 {
                rows.iter().map(f).fold(0.0f64, f64::max)
            };
            cfg_json.push(json!({
                "config": cfg.name,
                "sub_n": cfg.sub_n,
                "sweeps": cfg.sweeps,
                "block3_na": cfg.block3_na,
                "mean_com_xy_disp_m": mean_of(|r| r.com_xy_disp_m),
                "mean_com_xy_rel_err_vs_gold": mean_of(|r| r.com_xy_rel_err_vs_gold),
                "max_com_xy_rel_err_vs_gold": max_of(|r| r.com_xy_rel_err_vs_gold),
                "mean_com_xy_vec_err_m": mean_of(|r| r.com_xy_vec_err_m),
                "max_com_xy_vec_err_m": max_of(|r| r.com_xy_vec_err_m),
                "mean_yaw_err_rad_vs_gold": mean_of(|r| r.yaw_err_rad_vs_gold),
                "max_yaw_err_rad_vs_gold": max_of(|r| r.yaw_err_rad_vs_gold),
                "mean_max_node_pos_err_m_vs_gold": mean_of(|r| r.max_node_pos_err_m_vs_gold),
                "max_node_pos_err_m_vs_gold": max_of(|r| r.max_node_pos_err_m_vs_gold),
                "mean_normal_rel_err_vs_gold": mean_of(|r| r.normal_rel_err_vs_gold),
                "max_normal_rel_err_vs_gold": max_of(|r| r.normal_rel_err_vs_gold),
                "mean_com_xy_rel_err_vs_sub4_ref": mean_of(|r| r.com_xy_rel_err_vs_sub4_ref),
                "max_com_xy_rel_err_vs_sub4_ref": max_of(|r| r.com_xy_rel_err_vs_sub4_ref),
                "mean_com_xy_vec_err_m_vs_sub4_ref": mean_of(|r| r.com_xy_vec_err_m_vs_sub4_ref),
                "mean_yaw_err_rad_vs_sub4_ref": mean_of(|r| r.yaw_err_rad_vs_sub4_ref),
                "max_node_pos_err_m_vs_sub4_ref": max_of(|r| r.max_node_pos_err_m_vs_sub4_ref),
                "mean_normal_rel_err_vs_sub4_ref": mean_of(|r| r.normal_rel_err_vs_sub4_ref),
                "mean_avg_normal_n": mean_of(|r| r.mean_avg_normal_n),
                "max_edge_res_m": max_of(|r| r.max_edge_res_m),
                "max_anc_res_m": max_of(|r| r.max_anc_res_m),
                "max_na_res_m": max_of(|r| r.max_na_res_m),
                "max_ground_pen_m": max_of(|r| r.max_ground_pen_m),
                "block3_fallbacks_total": rows.iter().map(|r| r.block3_fallbacks_total).sum::<u64>(),
                "nonfinite_recoveries_total": rows.iter().map(|r| r.nonfinite_recoveries_total).sum::<u64>(),
                "mean_wall_us_per_step": mean_of(|r| r.wall_us_per_step),
            }));
        }
        let decay_to_json = |items: &[(usize, bool, StepDecayAgg)]| -> Vec<Value> {
            items
                .iter()
                .map(|&(sw, b3, agg)| {
                    json!({
                        "sweeps": sw,
                        "block3_na": b3,
                        "max_na_res_m": agg.max_na_res_m,
                        "max_anc_res_m": agg.max_anc_res_m,
                        "max_edge_res_m": agg.max_edge_res_m,
                        "block3_fallbacks_total": agg.block3_fallbacks_total,
                    })
                })
                .collect()
        };
        let ga = anc_geom_by_n
            .get(&n)
            .copied()
            .unwrap_or((f64::NAN, f64::NAN, f64::NAN, f64::NAN));
        groups.push(json!({
            "node_count": n,
            "specimen_count": cnt,
            "synthetic_count": synth_cnt,
            "active_gait_count": act_cnt,
            "min_init_anc_sin_theta": if ga.0.is_finite() { Some(ga.0) } else { None },
            "max_init_anc_edge_ratio": if ga.1 > 0.0 && ga.1.is_finite() { Some(ga.1) } else { None },
            "min_worst_anc_sin_theta": if ga.2.is_finite() { Some(ga.2) } else { None },
            "max_worst_anc_edge_ratio": if ga.3 > 0.0 && ga.3.is_finite() { Some(ga.3) } else { None },
            "specimens": samples_meta,
            "configs": cfg_json,
            "single_step_init": init_decay.get(&n).map(|v| decay_to_json(v)).unwrap_or_default(),
            "single_step_worst_tick": worst_decay.get(&n).map(|v| decay_to_json(v)).unwrap_or_default(),
        }));
    }

    let hist_json: BTreeMap<String, usize> = histogram
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    let hist_by_tick_json: BTreeMap<String, BTreeMap<String, usize>> = histogram_by_tick
        .into_iter()
        .map(|(t, m)| (t.to_string(), m))
        .collect();

    Ok(json!({
        "rollout_ticks": ROLLOUT_TICKS,
        "omega_per_tick": omega_per_tick,
        "amp": GAIT_AMP,
        "mu": GROUND_MU,
        "world_tick": world_tick,
        "spontaneous_dry_count": spontaneous_dry_count,
        "land_state_count": land_state_count,
        "histogram_by_tick": hist_by_tick_json,
        "terrestrial_node_histogram": hist_json,
        "total_specimens": specimens.len(),
        "groups": groups,
    }))
}

/// Frozen `sub == 0` target-compatibility and 4-term residual decomposition diagnostic for spontaneous `N=8` walkers.
pub fn run_diag_n8() -> Result<Value> {
    const GAIT_AMP: f64 = 0.85;
    const GROUND_MU: f64 = 0.78;
    const SWEEP_COUNTS: &[usize] = &[1, 2, 4, 5, 6, 8, 16, 32, 64];
    let harvest = harvest_converge_specimens(GAIT_AMP)?;
    let mut out_specimens = Vec::new();
    for sp in harvest.specimens.into_iter().filter(|s| s.node_count == 8) {
        let diag = sp.mech0.diag_legged_substep0(
            &sp.graph,
            sp.node_count,
            sp.phase0,
            sp.amp,
            0.0,
            GROUND_MU,
            9.81,
            4,
            SWEEP_COUNTS,
        );
        out_specimens.push(json!({
            "org_id": sp.org_id,
            "node_count": sp.node_count,
            "sampled_tick": sp.sampled_tick,
            "synthetic": sp.synthetic,
            "active_gait": sp.active_gait,
            "phase0": sp.phase0,
            "amp": sp.amp,
            "substep0": diag,
        }));
    }
    Ok(json!({
        "world_tick": harvest.world_tick,
        "sub_n": 4,
        "mu": GROUND_MU,
        "sweep_counts": SWEEP_COUNTS,
        "specimen_count": out_specimens.len(),
        "specimens": out_specimens,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn span_timer_measures_exclusive_nested_and_reentrant_spans() {
        let (sub, inner) = SpanTimer::new();
        let wall_ns = tracing::subscriber::with_default(sub, || {
            let t0 = Instant::now();
            {
                let _m = tracing::trace_span!("metabolism").entered();
                std::thread::sleep(Duration::from_millis(18));
                {
                    let _d = tracing::trace_span!("l2_somatic_dev").entered();
                    std::thread::sleep(Duration::from_millis(12));
                }
                std::thread::sleep(Duration::from_millis(4));
            }
            {
                let _pc = tracing::trace_span!("patho_hosts").entered();
                std::thread::sleep(Duration::from_millis(14));
                {
                    let _pf = tracing::trace_span!("patho_field").entered();
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            {
                let _p = tracing::trace_span!("planet").entered();
                std::thread::sleep(Duration::from_millis(12));
                {
                    let _w = tracing::trace_span!("l2_weather").entered();
                    std::thread::sleep(Duration::from_millis(8));
                }
            }
            {
                let _f1 = tracing::trace_span!("l1_flux").entered();
                std::thread::sleep(Duration::from_millis(10));
                {
                    let _f2 = tracing::trace_span!("l1_flux").entered();
                    std::thread::sleep(Duration::from_millis(8));
                }
            }
            t0.elapsed().as_nanos() as u64
        });
        let stats = SpanTimer::snapshot(&inner);
        let m_ns = *stats.exclusive_ns.get("metabolism").unwrap_or(&0);
        let d_ns = *stats.exclusive_ns.get("l2_somatic_dev").unwrap_or(&0);
        let pc_ns = *stats.exclusive_ns.get("patho_hosts").unwrap_or(&0);
        let pf_ns = *stats.exclusive_ns.get("patho_field").unwrap_or(&0);
        let p_ns = *stats.exclusive_ns.get("planet").unwrap_or(&0);
        let w_ns = *stats.exclusive_ns.get("l2_weather").unwrap_or(&0);
        let f_ns = *stats.exclusive_ns.get("l1_flux").unwrap_or(&0);
        let total_exclusive = m_ns + d_ns + pc_ns + pf_ns + p_ns + w_ns + f_ns;

        assert_eq!(*stats.enter_counts.get("metabolism").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("l2_somatic_dev").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("patho_hosts").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("patho_field").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("planet").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("l2_weather").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("l1_flux").unwrap_or(&0), 2);
        assert_eq!(*stats.enter_counts.get("vision").unwrap_or(&0), 0);

        // Total exclusive time cannot exceed wall clock (no double counting of nested/re-entrant spans).
        assert!(
            total_exclusive <= wall_ns + 500_000,
            "exclusive total {total_exclusive} exceeded wall {wall_ns}"
        );
        // Each exclusive span must retain a meaningful share of its own sleep window without double-counting child spans.
        assert!(m_ns >= 14_000_000 && m_ns < 50_000_000, "unexpected metabolism ns={m_ns}");
        assert!(d_ns >= 7_000_000 && d_ns < 35_000_000, "unexpected l2_somatic_dev ns={d_ns}");
        assert!(pc_ns >= 8_000_000 && pc_ns < 40_000_000, "unexpected patho_hosts ns={pc_ns}");
        assert!(pf_ns >= 5_000_000 && pf_ns < 35_000_000, "unexpected patho_field ns={pf_ns}");
        assert!(p_ns >= 7_000_000 && p_ns < 35_000_000, "unexpected planet ns={p_ns}");
        assert!(w_ns >= 4_000_000 && w_ns < 30_000_000, "unexpected l2_weather ns={w_ns}");
        assert!(f_ns >= 11_000_000 && f_ns < 45_000_000, "unexpected l1_flux ns={f_ns}");
    }
}
