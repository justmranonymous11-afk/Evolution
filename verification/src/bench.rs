//! Gate 1 Saturated 9-Phase CPU Budget Profiler using a custom zero-dep `tracing::Subscriber`.
//! Measures real release per-phase core-ms/tick on the exact frozen load:
//! `4,096` free articulated organisms + `16,384` modal-reduced sessile flora + active Geo/Patho.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use sim_world::{World, CANONICAL_SEED};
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
    "patho_coupled",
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
        spans: &["metabolism", "patho_excise", "patho_coupled", "patho_field"],
    },
    PhaseSpec { name: "l1_flux", spans: &["l1_flux"] },
    PhaseSpec {
        name: "l2_dev_weather",
        spans: &["l2_weather", "l2_somatic_dev", "l2_newborn_dev", "l2_modal_dev"],
    },
    PhaseSpec { name: "bookkeeping", spans: &["bookkeeping"] },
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
    inner: Arc<Mutex<TimerInner>>,
}

impl SpanTimer {
    fn new() -> (Self, Arc<Mutex<TimerInner>>) {
        let inner = Arc::new(Mutex::new(TimerInner::default()));
        (
            Self {
                next_id: AtomicU64::new(1),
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
        TRACKED_SPAN_NAMES.contains(&metadata.name())
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let name = span.metadata().name();
        if let Some(&known) = TRACKED_SPAN_NAMES.iter().find(|&&p| p == name) {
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

pub fn run_saturation_bench() -> Result<Value> {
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
    let mut w = World::new_saturated_benchmark(CANONICAL_SEED, free_target, sessile_target)
        .map_err(anyhow::Error::msg)?;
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
                span_count("metabolism") == sample_ticks
                    && span_count("patho_excise") == sample_ticks / 8
                    && span_count("patho_coupled") == sample_ticks / 16
                    && span_count("patho_field") == sample_ticks / 16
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
    let mut live_w = World::new(CANONICAL_SEED).map_err(anyhow::Error::msg)?;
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
    let patho_coupled_enter_count = span_count("patho_coupled");
    let patho_coupled_core_ms_per_tick = span_ms("patho_coupled");
    let patho_field_enter_count = span_count("patho_field");
    let patho_field_core_ms_per_tick = span_ms("patho_field");
    let metabolism_viral_core_ms_per_tick = metabolism_core_ms_per_tick
        + patho_excise_core_ms_per_tick
        + patho_coupled_core_ms_per_tick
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
    out.insert("patho_coupled_core_ms_per_tick".into(), json!(patho_coupled_core_ms_per_tick));
    out.insert("patho_coupled_enter_count".into(), json!(patho_coupled_enter_count));
    out.insert("patho_field_core_ms_per_tick".into(), json!(patho_field_core_ms_per_tick));
    out.insert("patho_field_enter_count".into(), json!(patho_field_enter_count));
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
                let _pc = tracing::trace_span!("patho_coupled").entered();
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
        let pc_ns = *stats.exclusive_ns.get("patho_coupled").unwrap_or(&0);
        let pf_ns = *stats.exclusive_ns.get("patho_field").unwrap_or(&0);
        let p_ns = *stats.exclusive_ns.get("planet").unwrap_or(&0);
        let w_ns = *stats.exclusive_ns.get("l2_weather").unwrap_or(&0);
        let f_ns = *stats.exclusive_ns.get("l1_flux").unwrap_or(&0);
        let total_exclusive = m_ns + d_ns + pc_ns + pf_ns + p_ns + w_ns + f_ns;

        assert_eq!(*stats.enter_counts.get("metabolism").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("l2_somatic_dev").unwrap_or(&0), 1);
        assert_eq!(*stats.enter_counts.get("patho_coupled").unwrap_or(&0), 1);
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
        assert!(pc_ns >= 8_000_000 && pc_ns < 40_000_000, "unexpected patho_coupled ns={pc_ns}");
        assert!(pf_ns >= 5_000_000 && pf_ns < 35_000_000, "unexpected patho_field ns={pf_ns}");
        assert!(p_ns >= 7_000_000 && p_ns < 35_000_000, "unexpected planet ns={p_ns}");
        assert!(w_ns >= 4_000_000 && w_ns < 30_000_000, "unexpected l2_weather ns={w_ns}");
        assert!(f_ns >= 11_000_000 && f_ns < 45_000_000, "unexpected l1_flux ns={f_ns}");
    }
}
