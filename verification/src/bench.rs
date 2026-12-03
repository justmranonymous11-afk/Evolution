//! Gate 1 Saturated 9-Phase CPU Budget Profiler using a custom zero-dep `tracing::Subscriber`.
//! Measures real release per-phase core-ms/tick on the exact frozen load:
//! `4,096` free articulated organisms + `16,384` modal-reduced sessile flora + active Geo/Patho.
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use sim_life::{sphere::default_env_cells, Life};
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

const PHASE_NAMES: [&str; 9] = [
    "xpbd",
    "brains",
    "vision",
    "acoustics",
    "l1_flux",
    "l2_weather",
    "patho_field",
    "bookkeeping",
    "planet",
];

struct SpanTimer {
    next_id: AtomicU64,
    totals_ns: Arc<Mutex<BTreeMap<&'static str, u64>>>,
    active: Mutex<BTreeMap<u64, (&'static str, Instant)>>,
}

impl SpanTimer {
    fn new() -> (Self, Arc<Mutex<BTreeMap<&'static str, u64>>>) {
        let totals = Arc::new(Mutex::new(BTreeMap::new()));
        (
            Self {
                next_id: AtomicU64::new(1),
                totals_ns: totals.clone(),
                active: Mutex::new(BTreeMap::new()),
            },
            totals,
        )
    }
}

impl Subscriber for SpanTimer {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        PHASE_NAMES.contains(&metadata.name())
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let name = span.metadata().name();
        if let Some(&known) = PHASE_NAMES.iter().find(|&&p| p == name) {
            if let Ok(mut guard) = self.active.lock() {
                guard.insert(id, (known, Instant::now()));
            }
        }
        Id::from_u64(id)
    }
    fn record(&self, _span: &Id, _values: &Record<'_>) {}
    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
    fn event(&self, _event: &Event<'_>) {}
    fn enter(&self, span: &Id) {
        if let Ok(mut guard) = self.active.lock() {
            if let Some(entry) = guard.get_mut(&span.into_u64()) {
                entry.1 = Instant::now();
            }
        }
    }
    fn exit(&self, span: &Id) {
        let elapsed_ns = {
            let guard = self.active.lock().ok();
            guard.and_then(|g| g.get(&span.into_u64()).map(|(n, st)| (*n, st.elapsed().as_nanos() as u64)))
        };
        if let Some((name, ns)) = elapsed_ns {
            if let Ok(mut totals) = self.totals_ns.lock() {
                *totals.entry(name).or_insert(0) += ns;
            }
        }
    }
    fn try_close(&self, id: Id) -> bool {
        if let Ok(mut guard) = self.active.lock() {
            guard.remove(&id.into_u64());
        }
        true
    }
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

    // 1. Construct exact saturated 4,096 free + 16,384 sessile ledger-conserved fixture.
    let mut w = World::new(CANONICAL_SEED).map_err(anyhow::Error::msg)?;
    let sat_life = Life::saturated_benchmark_fixture(
        CANONICAL_SEED,
        &mut w.ledger,
        free_target,
        sessile_target,
    );
    let actual_free = sat_life.organisms.len();
    let actual_sessile = sat_life.sessile_flora.len();
    w.life = sat_life;
    w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
    let env = default_env_cells(1.0, 291.0);

    // Warmup 8 ticks (cache warm).
    for t in 1..=8u64 {
        w.life.benchmark_tick_9phase(t, &mut w.ledger, &env);
    }

    // Measure exact per-phase CPU core-ms/tick on a dedicated 1-thread pool
    // (1 thread == 1.0 physical core: zero SMT distortion, zero thread-barrier guessing!).
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let (subscriber, totals_ns) = SpanTimer::new();
    let sample_ticks = 32u64;
    let patho_env = vec![sim_patho::CellParticleEnv::default(); sim_geo::mesh::CELLS];
    let wall_1core_s = pool_1.install(|| {
        let st = Instant::now();
        tracing::subscriber::with_default(subscriber, || {
            for step in 1..=sample_ticks {
                let t = 8 + step;
                {
                    let _sp = tracing::trace_span!("planet").entered();
                    let _ = w.geo.tick(t, &mut w.ledger);
                }
                w.life.benchmark_tick_9phase(t, &mut w.ledger, &env);
                if t % 8 == 0 {
                    let _sp = tracing::trace_span!("l1_flux").entered();
                    w.field.step();
                    w.ocean_chem.step_fvm(&w.geo, t);
                }
                if t % 32 == 0 {
                    let _sp = tracing::trace_span!("patho_field").entered();
                    let _ = w.patho.step_field(
                        w.seed,
                        t,
                        &sim_geo::mesh::mesh().neighbors,
                        &patho_env,
                        0.05,
                        &mut w.ledger,
                    );
                }
            }
        });
        st.elapsed().as_secs_f64()
    });

    // Also measure explicit 8-thread Rayon pool wall throughput (matching reference_cores = 8)
    // alongside host-default parallel throughput on the exact saturated fixture.
    let pool_8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let wall_8thread_s = pool_8.install(|| {
        let st = Instant::now();
        for step in 1..=sample_ticks {
            let t = 8 + sample_ticks + step;
            let _ = w.geo.tick(t, &mut w.ledger);
            w.life.benchmark_tick_9phase(t, &mut w.ledger, &env);
            if t % 8 == 0 {
                w.field.step();
                w.ocean_chem.step_fvm(&w.geo, t);
            }
            if t % 32 == 0 {
                let _ = w.patho.step_field(
                    w.seed,
                    t,
                    &sim_geo::mesh::mesh().neighbors,
                    &patho_env,
                    0.05,
                    &mut w.ledger,
                );
            }
        }
        st.elapsed().as_secs_f64()
    });

    let wall_par_start = Instant::now();
    for step in 1..=sample_ticks {
        let t = 8 + 2 * sample_ticks + step;
        let _ = w.geo.tick(t, &mut w.ledger);
        w.life.benchmark_tick_9phase(t, &mut w.ledger, &env);
        if t % 8 == 0 {
            w.field.step();
        }
        if t % 32 == 0 {
            let _ = w.patho.step_field(
                w.seed,
                t,
                &sim_geo::mesh::mesh().neighbors,
                &patho_env,
                0.05,
                &mut w.ledger,
            );
        }
    }
    let wall_sat_s = wall_par_start.elapsed().as_secs_f64();
    let active_threads = rayon::current_num_threads().max(1) as f64;
    let measured_8thread_tps = sample_ticks as f64 / wall_8thread_s.max(1e-6);
    let totals = totals_ns.lock().unwrap().clone();

    let mut phases = Vec::with_capacity(9);
    let mut sum_core_ms = 0.0;
    let mut max_overrun = 0.0f64;
    for (idx, &name) in PHASE_NAMES.iter().enumerate() {
        // On a 1-thread pool, measured wall ms/tick IS exact CPU core-ms/tick.
        let core_ms = (*totals.get(name).unwrap_or(&0) as f64) / 1.0e6 / sample_ticks as f64;
        let budget = budgets[idx];
        let overrun = core_ms / budget;
        sum_core_ms += core_ms;
        if overrun > max_overrun {
            max_overrun = overrun;
        }
        phases.push(json!({
            "phase": name,
            "budget_core_ms": budget,
            "measured_core_ms_per_tick": core_ms,
            "overrun_factor": overrun,
            "passed": overrun <= overrun_max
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
    let unaccounted_wall_core_ms_per_tick = wall_core_ms_per_tick - sum_core_ms;
    let host_par_tps = sample_ticks as f64 / wall_sat_s.max(1e-6);
    let phase_pass = phases.iter().all(|p| p["passed"].as_bool().unwrap_or(false));
    let total_pass = sum_core_ms <= total_budget_core_ms;
    let tps_pass = live_tps >= tps_min && saturated_ref_tps >= tps_min;

    Ok(json!({
        "saturation_fixture": true,
        "free_organisms": actual_free,
        "sessile_flora": actual_sessile,
        "sample_ticks": sample_ticks,
        "wall_seconds_1core": wall_1core_s,
        "wall_core_ms_per_tick": wall_core_ms_per_tick,
        "unaccounted_wall_core_ms_per_tick": unaccounted_wall_core_ms_per_tick,
        "wall_seconds_8threads": wall_8thread_s,
        "measured_8thread_saturated_tps": measured_8thread_tps,
        "wall_seconds_parallel": wall_sat_s,
        "host_rayon_threads": active_threads as usize,
        "host_parallel_saturated_tps": host_par_tps,
        "reference_cores": ref_cores as usize,
        "total_budget_core_ms": total_budget_core_ms,
        "measured_total_core_ms_per_tick": sum_core_ms,
        "max_phase_overrun_factor": max_overrun,
        "overrun_factor_max": overrun_max,
        "saturated_ref_8core_tps": saturated_ref_tps,
        "throughput_semantics": "saturated_ref_8core_tps = 8000 / sum_core_ms (projected 8-core bound from 1-thread phase timings); measured_8thread_saturated_tps = actual 8-thread saturation loop",
        "live_evolved_ticks_per_second": live_tps,
        "ticks_per_second_min": tps_min,
        "phases": phases,
        "passed": actual_free == free_target && actual_sessile == sessile_target && phase_pass && total_pass && tps_pass
    }))
}
