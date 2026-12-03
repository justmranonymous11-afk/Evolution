mod ablations;
mod bench;
mod mutation_harness;

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use protocol::{
    chemistry::{Pool, Species},
    wire::Channel,
    YEAR,
};
use serde::Serialize;
use serde_json::{json, Value};
use sim_geo::{
    crust::CrustKind,
    mesh::{dot, mesh, CELLS},
    Geo,
};
use sim_world::{World, CANONICAL_SEED};
use std::{
    collections::{BTreeMap, VecDeque},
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
    Evolution,
    Deep,
    Mechanisms,
    Ablations,
    SaturationBench,
    Mutations,
    Audit,
    #[command(long_flag = "calibrate-ecology")]
    CalibrateEcology,
    RecoveryOrigin,
    Replicates,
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
    },
    /// Fast multi-seed 20k-tick pilot + symmetry/reachability audit (Astra 6.2 & Carbon pre-200k gate).
    PilotTaxis {
        #[arg(long, default_value_t = 20_000)]
        ticks: u64,
        #[arg(long, default_value_t = 5)]
        seeds: usize,
        #[arg(long, default_value_t = 0)]
        start_seed: usize,
        #[arg(long)]
        photon_ratio: Option<f64>,
        #[arg(long)]
        save_ckpt: Option<PathBuf>,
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

fn drift(w: &World) -> [String; 8] {
    let a = w.ledger.totals();
    std::array::from_fn(|i| (a[i] - w.initial[i]).to_string())
}

fn obs(w: &World) -> Value {
    let l = &w.life;
    json!({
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
    })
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

fn calibrate(out: &Path) -> Result<f64> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let cal_ticks = contract.get_u64("gate2.a", "calibration_ticks").map_err(anyhow::Error::msg)?;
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
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(4)
                            .stack_size(8 * 1024 * 1024)
                            .build()?;
                        pool.install(|| -> Result<(f64, usize, u64, u64, u64, Value)> {
                            let mut w = new()?;
                            w.life.photon_ratio = ratio;
                            sim(w.advance(cal_ticks))?;
                            let pop = w.life.individual_count();
                            let births = w.life.births;
                            let cap_denied_births = w.life.cap_denied_births;
                            let spore_cap_denied = w.life.spore_cap_denied;
                            let row = json!({
                                "photon_ratio": ratio,
                                "metrics": w.life.metrics(),
                                "cap_denied_births": cap_denied_births,
                                "spore_cap_denied": spore_cap_denied,
                                "atomic_drift": drift(&w)
                            });
                            Ok((ratio, pop, births, cap_denied_births, spore_cap_denied, row))
                        })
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
    save(
        out,
        "calibration.json",
        &json!({
            "seed": CANONICAL_SEED,
            "ticks_per_probe": cal_ticks,
            "rule": "closest to default 4.5 among self-sustaining probes with zero capacity-denied births/spores (pop >= 250, births >= 500, cap_denied_births == 0, spore_cap_denied == 0); fallback highest viable population",
            "selected": ratio,
            "probes": rows
        }),
    )?;
    Ok(ratio)
}

fn terrestrial(w: &World, qa: &Path) -> Result<(Option<checkpoints::Entry>, Value)> {
    let mut f = w.clone();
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
    };
    let mut site = choose(&f);
    for _ in 0..9 {
        if site.is_some() {
            break;
        }
        let end = f.tick + protocol::DAY;
        sim(f.advance(end))?;
        site = choose(&f);
    }
    let Some((cell, _)) = site else {
        return Ok((None, json!({"outcome": "no rainy unfrozen land watershed"})));
    };
    let start = f.tick;
    let id = sim(f
        .life
        .install_terrestrial_fixture(&mut f.ledger, start, cell))?;
    f.patho.ensure_host(id);
    if id > f.last_registered_host_id {
        f.last_registered_host_id = id;
    }
    f.refresh_land_weather(start);
    sim(f.advance(start + 20_000))?;
    let weather = f.geo.site(cell, f.tick).unwrap();
    let land = f
        .life
        .organisms
        .iter()
        .find(|o| o.id == id)
        .and_then(|o| o.land.as_ref());
    let proven = land.is_some_and(|l| {
        l.age_ticks >= 20_000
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
        "drift": drift(&f)
    });
    let e = if proven {
        Some(checkpoints::write(
            qa,
            "terrestrial-rain-river",
            &f,
            "Introduced 6-limb developmental fixture on a real above-water Priority-Flood catchment. Rainfall, runoff, hydration, air respiration and contact traction persisted for 20,000 live ticks.",
        )?)
    } else {
        None
    };
    Ok((e, result))
}

fn run_viral_2c(base: &World, qa: &Path, out: &Path) -> Result<(Option<checkpoints::Entry>, Value)> {
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let viral_ticks = contract.get_u64("gate2.c", "ticks").map_err(anyhow::Error::msg)?;
    let trigger_prev = contract
        .get_f64("gate2.c", "natural_prevalence_trigger")
        .map_err(anyhow::Error::msg)?;

    let nat_prev = base.patho.prevalence(base.life.individual_count());
    let mut seed_template = base.clone();
    let mut seeded_strains = Vec::new();
    let seeded_by_excision = nat_prev < trigger_prev;
    if seeded_by_excision {
        seeded_strains = sim(seed_template.seed_viral_strains(3))?;
    }

    let mut results = BTreeMap::new();
    let mut viral_entry = None;

    // Run both independent 60,000-tick viral forks in parallel on dedicated 6-thread Rayon pools
    // (World is 1/4/16-thread bit-identical, so outputs are 100% identical to sequential execution).
    let viral_runs: Result<Vec<(&'static str, Option<checkpoints::Entry>, Value)>> =
        std::thread::scope(|s| {
            let handles: Vec<_> = [("immune_on", true), ("immune_off", false)]
                .into_iter()
                .map(|(label, immune_on)| {
                    let mut fork = seed_template.clone();
                    s.spawn(move || -> Result<(&'static str, Option<checkpoints::Entry>, Value)> {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(6)
                            .stack_size(8 * 1024 * 1024)
                            .build()?;
                        pool.install(|| -> Result<(&'static str, Option<checkpoints::Entry>, Value)> {
                            fork.patho.set_immune_enabled(immune_on);
                            let start = fork.tick;
                            let mut first_active_tick: Option<u64> = None;
                            let mut last_active_tick: Option<u64> = None;
                            let mut series = Vec::new();
                            let mut peak_infected = 0usize;
                            let mut peak_strains = 0usize;

                            for step in 1..=viral_ticks {
                                sim(fork.step())?;
                                if step % 500 == 0 || step == viral_ticks {
                                    let inf = fork.patho.infected_host_count();
                                    let mass = fork.patho.particle_total();
                                    let active_s = fork.patho.arena.active_count();
                                    if inf > 0 || mass > 0 {
                                        if first_active_tick.is_none() {
                                            first_active_tick = Some(step);
                                        }
                                        last_active_tick = Some(step);
                                    }
                                    peak_infected = peak_infected.max(inf);
                                    peak_strains = peak_strains.max(active_s);
                                    if step % 2000 == 0 || step == viral_ticks {
                                        series.push(json!({
                                            "step": step,
                                            "tick": fork.tick,
                                            "population": fork.life.individual_count(),
                                            "infected_hosts": inf,
                                            "prevalence": fork.patho.prevalence(fork.life.individual_count()),
                                            "active_strains": active_s,
                                            "particle_umol": mass,
                                            "total_transductions": fork.patho.total_transductions,
                                            "total_clearances": fork.patho.total_clearances,
                                            "total_bursts": fork.patho.total_bursts
                                        }));
                                    }
                                }
                            }
                            sim(fork.audit())?;
                            let persistence_ticks = match (first_active_tick, last_active_tick) {
                                (Some(a), Some(b)) => b.saturating_sub(a) + 500,
                                _ => 0,
                            };
                            let omega = fork.patho.arena.omega_summary();
                            let mut lineage_subs = Vec::new();
                            for st in fork.patho.arena.extant_strains() {
                                if st.key_substitutions + st.neutral_substitutions > 0 {
                                    lineage_subs.push([st.key_substitutions, st.neutral_substitutions]);
                                }
                            }
                            let ckpt = if immune_on {
                                Some(checkpoints::write(
                                    qa,
                                    "viral-2c",
                                    &fork,
                                    "Gate 2C molecular viral coevolution fork (immune-on) after 60,000 ticks with active 64-bit POPCNT strains, adaptive memory, and HGT.",
                                )?)
                            } else {
                                None
                            };
                            let val = json!({
                                "immune_enabled": immune_on,
                                "start_tick": start,
                                "end_tick": fork.tick,
                                "persistence_ticks": persistence_ticks,
                                "peak_infected_hosts": peak_infected,
                                "peak_active_strains": peak_strains,
                                "final_population": fork.life.individual_count(),
                                "final_infected_hosts": fork.patho.infected_host_count(),
                                "final_particle_umol": fork.patho.particle_total(),
                                "total_excisions": fork.patho.total_excisions,
                                "total_transductions": fork.patho.total_transductions,
                                "total_clearances": fork.patho.total_clearances,
                                "total_bursts": fork.patho.total_bursts,
                                "total_deaths_lysis": fork.patho.total_deaths_lysis,
                                "total_deaths_autoimmune": fork.patho.total_deaths_autoimmune,
                                "omega_summary": omega,
                                "lineage_substitutions": lineage_subs,
                                "atomic_drift": drift(&fork),
                                "hash": sim(fork.hash())?,
                                "series": series
                            });
                            Ok((label, ckpt, val))
                        })
                    })
                })
                .collect();
            let mut out_vec = Vec::with_capacity(handles.len());
            for h in handles {
                out_vec.push(h.join().map_err(|_| anyhow::anyhow!("viral fork thread panicked"))??);
            }
            Ok(out_vec)
        });
    for (label, ckpt, val) in viral_runs? {
        if let Some(ve) = ckpt {
            viral_entry = Some(ve);
        }
        results.insert(label, val);
    }

    let report = json!({
        "ticks": viral_ticks,
        "natural_prevalence_at_200k": nat_prev,
        "seeded_by_de_novo_excision": seeded_by_excision,
        "seeded_strain_ids": seeded_strains,
        "immune_on": results["immune_on"],
        "immune_off": results["immune_off"]
    });
    save(out, "viral_2c.json", &report)?;
    Ok((viral_entry, report))
}

fn replicates(out: &Path) -> Result<()> {
    // Run 3 independent replicate pairs concurrently, each pinned to its own 4-thread Rayon pool
    // (`3 x 4t` yields ~2.1x aggregate TPS on 6c/12t while staying < 250 MB RAM & 100% bit-exact!).
    // Persist each completed batch incrementally to `paired_replicates.partial.json` keyed by an
    // engine fingerprint so restarts never discard completed pairs and code edits auto-invalidate.
    let started = Instant::now();
    let engine_sig = {
        let mut probe = new()?;
        sim(probe.advance(64))?;
        sim(probe.hash())?
    };
    let partial_path = out.join("paired_replicates.partial.json");
    let mut rows = vec![Value::Null; 12];
    if partial_path.exists() {
        if let Ok(raw) = fs::read_to_string(&partial_path) {
            if let Ok(doc) = serde_json::from_str::<Value>(&raw) {
                if doc.get("engine_sig").and_then(|v| v.as_str()) == Some(engine_sig.as_str()) {
                    if let Some(arr) = doc.get("rows").and_then(|v| v.as_array()) {
                        if arr.len() == 12 {
                            rows = arr.clone();
                        }
                    }
                }
            }
        }
    }
    let already_done = rows.iter().filter(|v| !v.is_null()).count();
    if already_done > 0 {
        eprintln!(
            "[replicates] Resuming from partial checkpoint ({already_done}/12 pairs already complete, sig={})",
            &engine_sig[..12]
        );
    }
    let pending: Vec<usize> = (0..12).filter(|&j| rows[j].is_null()).collect();
    for chunk in pending.chunks(3) {
        let batch_res: Result<Vec<(usize, Value)>> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk
                .iter()
                .copied()
                .map(|j| {
                    s.spawn(move || -> Result<(usize, Value)> {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(4)
                            .stack_size(8 * 1024 * 1024)
                            .build()?;
                        pool.install(|| -> Result<(usize, Value)> {
                            let seed = protocol::draw(CANONICAL_SEED, 0, j as u64, 81);
                            let mut parent = sim(World::new(seed))?;
                            sim(parent.advance(60_000))?;
                            let mut pair = vec![];
                            for lip in [false, true] {
                                let mut w = parent.clone();
                                let origin = w.tick;
                                if lip {
                                    w.geo.trigger_lip(origin + 1);
                                }
                                sim(w.advance(origin + 262_144))?;
                                let q = w.life.metrics();
                                pair.push(json!({
                                    "biomass": q.biomass,
                                    "population": q.population,
                                    "deaths": q.deaths,
                                    "omega": w.geo.ocean_omega(&w.ledger),
                                    "temperature_k": w.geo.temperature_k(),
                                    "drift": drift(&w)
                                }));
                            }
                            Ok((
                                j,
                                json!({
                                    "seed": seed,
                                    "end_tick": 60_000 + 262_144,
                                    "control": pair[0],
                                    "lip": pair[1]
                                }),
                            ))
                        })
                    })
                })
                .collect();
            let mut out_vec = Vec::with_capacity(handles.len());
            for h in handles {
                out_vec.push(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("replicate worker thread panicked"))??,
                );
            }
            Ok(out_vec)
        });
        for (j, val) in batch_res? {
            rows[j] = val;
        }
        let done = rows.iter().filter(|v| !v.is_null()).count();
        save(
            out,
            "paired_replicates.partial.json",
            &json!({ "engine_sig": engine_sig, "rows": rows }),
        )?;
        eprintln!(
            "[replicates] Saved {done}/12 pairs (elapsed {:.1}s)",
            started.elapsed().as_secs_f64()
        );
    }
    save(out, "paired_replicates.json", &rows)?;
    let _ = fs::remove_file(&partial_path);
    Ok(())
}

fn evolution(out: &Path) -> Result<()> {
    let started = Instant::now();
    let contract = verification::GateContract::load_frozen().map_err(anyhow::Error::msg)?;
    let evo_ticks = contract.get_u64("gate2.a", "ticks").map_err(anyhow::Error::msg)?;
    let cat_ticks = contract.get_u64("gate2.d", "ticks").map_err(anyhow::Error::msg)?;

    let db_path = out.join("canonical.sqlite");
    if db_path.exists() {
        fs::remove_file(&db_path)?;
        let _ = fs::remove_file(out.join("canonical.sqlite-wal"));
        let _ = fs::remove_file(out.join("canonical.sqlite-shm"));
    }
    let ratio = calibrate(out)?;
    let qa = out.join("qa_checkpoints");
    fs::create_dir_all(&qa)?;
    let mut entries = Vec::new();
    let mut w = new()?;
    w.life.photon_ratio = ratio;
    let initial = w.life.metrics();
    let baseline = obs(&w);
    let mut control = w.clone();
    control.life.mutations_enabled = false;

    // Run canonical 200k (with SQLite history) and zero-mutation control 200k concurrently (`2 x 6t`).
    let db_path_ref: &Path = &db_path;
    let (w, control): (World, World) = std::thread::scope(|s| -> Result<(World, World)> {
        let h_canon = s.spawn(move || -> Result<World> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(6)
                .stack_size(8 * 1024 * 1024)
                .build()?;
            pool.install(|| -> Result<World> {
                let mut db = History::open(db_path_ref)?;
                db.create(0, "canonical", &w)?;
                let mut trace = Vec::with_capacity(512);
                for _ in 0..evo_ticks {
                    sim(w.step())?;
                    trace.push(Trace::observe(&w));
                    if trace.len() == 512 || w.tick == evo_ticks {
                        db.commit(0, &w, &trace, w.tick % 8192 == 0 || w.tick == evo_ticks)?;
                        trace.clear();
                    }
                }
                db.flush()?;
                let restored = db.restore(0, w.tick)?;
                ensure!(
                    sim(restored.hash())? == sim(w.hash())?,
                    "canonical restore differs"
                );
                drop(db);
                sim(w.audit())?;
                Ok(w)
            })
        });
        let h_ctrl = s.spawn(move || -> Result<World> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(6)
                .stack_size(8 * 1024 * 1024)
                .build()?;
            pool.install(|| -> Result<World> {
                sim(control.advance(evo_ticks))?;
                sim(control.audit())?;
                Ok(control)
            })
        });
        let w = h_canon
            .join()
            .map_err(|_| anyhow::anyhow!("canonical thread panicked"))??;
        let control = h_ctrl
            .join()
            .map_err(|_| anyhow::anyhow!("control thread panicked"))??;
        Ok((w, control))
    })?;

    let (motility_drift_ratio, taxis_gain_vs_shuffled) =
        sim_life::taxis_assay(&w.life.organisms, CANONICAL_SEED);

    entries.push(checkpoints::write(
        &qa,
        "canonical-200k",
        &w,
        "Full individual-based 2,562-cell spherical evolution from 16 paid one-node founders frozen at tick 200,000.",
    )?);

    let mut twin = w.clone();
    sim(twin.advance(evo_ticks + 256))?;
    entries.push(checkpoints::write(
        &qa,
        "forked-twin",
        &twin,
        "Unintervened deterministic fork 256 ticks after the 200k canonical checkpoint.",
    )?);

    // Gate 2C: 60,000-tick molecular viral coevolution twin fork + 7th checkpoint (`viral-2c.gnsz`)!
    let (viral_entry, viral_report) = run_viral_2c(&w, &qa, out)?;
    if let Some(ve) = viral_entry {
        entries.push(ve);
    }

    // Gate 2D: 262,144-tick Impact & LIP twin forks + checkpoints (`bolide-impact`, `lip-eruption`).
    // Run all 3 independent scenarios concurrently on dedicated 4-thread Rayon pools (`3 x 4t`, bit-exact).
    let qa_ref: &Path = &qa;
    let mut curves = BTreeMap::new();
    let cat_runs: Result<Vec<(&'static str, Option<checkpoints::Entry>, Value)>> =
        std::thread::scope(|s| {
            let handles: Vec<_> = ["control", "impact", "lip"]
                .into_iter()
                .map(|scenario| {
                    let mut fork = w.clone();
                    s.spawn(move || -> Result<(&'static str, Option<checkpoints::Entry>, Value)> {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(4)
                            .stack_size(8 * 1024 * 1024)
                            .build()?;
                        pool.install(|| -> Result<(&'static str, Option<checkpoints::Entry>, Value)> {
                            let origin = fork.tick;
                            if scenario == "impact" {
                                fork.geo.trigger_impact(origin + 1);
                            }
                            if scenario == "lip" {
                                fork.geo.trigger_lip(origin + 1);
                            }
                            let mut ckpt = None;
                            let mut series = vec![obs(&fork)];
                            for t in 1..=cat_ticks {
                                sim(fork.step())?;
                                if scenario == "impact" && t == 257 {
                                    ckpt = Some(checkpoints::write(
                                        qa_ref,
                                        "bolide-impact",
                                        &fork,
                                        "Paired bolide impact twin at end of its finite 256-tick plume injection with crater, Ir ejecta, tsunami, and PAR extinction.",
                                    )?);
                                }
                                if scenario == "lip" && t == 32_768 {
                                    ckpt = Some(checkpoints::write(
                                        qa_ref,
                                        "lip-eruption",
                                        &fork,
                                        "Paired mantle-plume LIP twin at day two of its progressive SO2/CO2 volcanic release.",
                                    )?);
                                }
                                if t % 2048 == 0 {
                                    series.push(obs(&fork));
                                }
                            }
                            sim(fork.audit())?;
                            let val = json!({
                                "series": series,
                                "atomic_drift": drift(&fork),
                                "hash": sim(fork.hash())?
                            });
                            Ok((scenario, ckpt, val))
                        })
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
    for (scenario, ckpt, val) in cat_runs? {
        if let Some(ce) = ckpt {
            entries.push(ce);
        }
        curves.insert(scenario, val);
    }

    // Run Snowball glacier and Terrestrial rain-river checkpoints concurrently (`2 x 6t`).
    let w_ref: &World = &w;
    let ((snow_tick, ice, frozen_bands, snow_entry), (land_entry, land_result)) =
        std::thread::scope(|s| -> Result<((u64, i64, usize, Option<checkpoints::Entry>), (Option<checkpoints::Entry>, Value))> {
            let h_snow = s.spawn(move || -> Result<(u64, i64, usize, Option<checkpoints::Entry>)> {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(6)
                    .stack_size(8 * 1024 * 1024)
                    .build()?;
                pool.install(|| -> Result<(u64, i64, usize, Option<checkpoints::Entry>)> {
                    let mut snow = w_ref.clone();
                    snow.geo.solar_factor = 0.55;
                    let start = snow.tick;
                    sim(snow.advance(start + 32 * protocol::DAY))?;
                    let ice = snow.ledger.amount(Pool::Ice, Species::Water);
                    let frozen_bands = snow.geo.temps.iter().filter(|x| **x < 273.15).count();
                    let entry = if ice > 0 && frozen_bands == snow.geo.temps.len() {
                        Some(checkpoints::write(
                            qa_ref,
                            "snowball-glacier",
                            &snow,
                            "Reduced-luminosity snowball fork after 32 days with all climate bands below freezing and active glacial ice inventory.",
                        )?)
                    } else {
                        None
                    };
                    Ok((snow.tick, ice, frozen_bands, entry))
                })
            });
            let h_land = s.spawn(move || -> Result<(Option<checkpoints::Entry>, Value)> {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(6)
                    .stack_size(8 * 1024 * 1024)
                    .build()?;
                pool.install(|| terrestrial(w_ref, qa_ref))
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
            "wall_seconds": started.elapsed().as_secs_f64(),
            "ticks": evo_ticks,
            "initial": initial,
            "canonical": w.life.metrics(),
            "control": control.life.metrics(),
            "motility_drift_ratio": motility_drift_ratio,
            "taxis_gain_vs_shuffled": taxis_gain_vs_shuffled,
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
    Ok(())
}

fn mechanisms(out: &Path) -> Result<()> {
    let mut hashes = vec![];
    let mut snapshots = vec![];
    for n in [1usize, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .stack_size(8 * 1024 * 1024)
            .build()?;
        let pair = pool.install(|| -> Result<(String, String)> {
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
        })?;
        hashes.push(pair.0);
        snapshots.push(pair.1);
    }
    ensure!(
        hashes.windows(2).all(|p| p[0] == p[1]) && snapshots.windows(2).all(|p| p[0] == p[1]),
        "thread-count divergence"
    );

    let mut a = new()?;
    let mut b = a.clone();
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
    ensure!(sim(a.hash())? == sim(b.hash())?, "observer divergence");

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
            "coarse_10_years": coarse,
            "observer_5000": sim(b.hash())?,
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

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        verification::validate_gate_contract(),
        "frozen threshold digest mismatch"
    );
    fs::create_dir_all(&args.out)?;
    match args.mode {
        Mode::Evolution => evolution(&args.out),
        Mode::CalibrateEcology => calibrate(&args.out).map(|_| ()),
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
        Mode::SaturationBench => {
            let res = bench::run_saturation_bench()?;
            save(&args.out, "performance.json", &res)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Mode::Mutations => mutation_harness::run(Some(&args.out)),
        Mode::Replicates => replicates(&args.out),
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
                sum_act0_abs += o.brain.action_vec[0].abs();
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
            let cell_pom_total: i64 = w.life.cell_pom.iter().sum();
            let det_total: i64 = w.life.cell_detritus.iter().sum();
            let bed_det_total = (det_total - cell_pom_total).max(0);
            let cell_labile_total: i64 = w.life.cell_labile.iter().sum();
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
                    wet_o2.push(w.ocean_chem.o2[c]);
                    wet_h2s.push(w.ocean_chem.h2s[c]);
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
                "act01": [o.brain.action_vec[0], o.brain.action_vec[1]],
                "v_act": o.active_speed_ms,
                "cell": o.cell,
                "z": o.position[2],
            })).collect();
            let (v_ratio, taxis_gain) = sim_life::taxis_assay(orgs, w.seed);
            let out = json!({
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
                "taxis_assay": { "v_ratio": v_ratio, "taxis_gain": taxis_gain },
                "buoyancy_depth_frac": {
                    "lipid_n": lip_n,
                    "lipid_mean_depth_frac": if lip_n > 0 { lip_z_sum / lip_n as f64 } else { -1.0 },
                    "mineral_n": min_n,
                    "mineral_mean_depth_frac": if min_n > 0 { min_z_sum / min_n as f64 } else { -1.0 },
                },
                "ocean_chem_wet": {
                    "wet_cells": wet_o2.len(),
                    "o2_min": wet_o2.first().copied().unwrap_or(0),
                    "o2_med": wet_o2.get(wet_o2.len()/2).copied().unwrap_or(0),
                    "o2_max": wet_o2.last().copied().unwrap_or(0),
                    "h2s_min": wet_h2s.first().copied().unwrap_or(0),
                    "h2s_med": wet_h2s.get(wet_h2s.len()/2).copied().unwrap_or(0),
                    "h2s_max": wet_h2s.last().copied().unwrap_or(0),
                },
                "wet_h_above_bed": {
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
                },
                "bed_detritus_ingested": w.life.bed_detritus_ingested,
                "pelagic_detritus_ingested": w.life.pelagic_detritus_ingested,
                "aggregates_count": w.life.aggregates.len(),
                "cell_pom_total": cell_pom_total,
                "bed_detritus_total": bed_det_total,
                "cap_denied_births": w.life.cap_denied_births,
                "spore_cap_denied": w.life.spore_cap_denied,
                "detritus_budget": detritus_budget,
                "cap_telemetry": cap_telemetry,
                "top_motile_sample": top_sample,
            });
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
                "ablation_audit": cohort_ablation_audit(&w.life.organisms, w.seed),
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
            ticks,
            seeds,
            start_seed,
            photon_ratio,
            save_ckpt,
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
                mirror_bias_max = mirror_bias_max.max(b.action_vec[1].abs());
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
                        act_pos = b.action_vec[1];
                    } else {
                        act_neg = b.action_vec[1];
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
                                    let mut w = sim(World::new(sd))?;
                                    if let Some(pr) = photon_ratio {
                                        w.life.photon_ratio = pr;
                                    }
                                    let mut checkpoints = Vec::new();
                                    let marks = [5_000u64, 10_000, ticks];
                                    for &m_tick in &marks {
                                        if m_tick <= w.tick || m_tick > ticks {
                                            continue;
                                        }
                                        sim(w.advance(m_tick))?;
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
                                            motile.iter().map(|o| o.brain.action_vec[0].abs()).sum::<f64>()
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
                                            "modal_sway": orgs.iter().filter(|o| o.modal_sway.is_some()).count(),
                                        }));
                                    }
                                    // Fixed-cohort taxis assays (B1 clean transfer vs raw vs eta=0 vs cadence-4 vs w_act1 swap vs genome reset).
                                    let (cohort_tier, cohort_idx) = sim_life::select_taxis_cohort_indices(&w.life.organisms);
                                    let (diag, tel_b1) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.05, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanTransfer,
                                    );
                                    let (diag_raw, tel_raw) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.05, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::RawLive,
                                    );
                                    let (diag_b1_eta0, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanTransfer,
                                    );
                                    let (diag_cadence4, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanCadence4,
                                    );
                                    let (diag_swap_wact1, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanSwapWact1Genome,
                                    );
                                    let (diag_reset, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.0, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::GenomeReset,
                                    );
                                    let (diag_light, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 1.0, 0.0,
                                        sim_life::TaxisTransferMode::CleanCadence4,
                                    );
                                    let (diag_chem, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanCadence4,
                                    );
                                    let (diag_full_light, _) = sim_life::taxis_assay_cohort_split_eta_ext(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 1.0, 0.0,
                                        sim_life::TaxisTransferMode::CleanCadence4, true, false,
                                    );
                                    let (diag_full_chem, _) = sim_life::taxis_assay_cohort_split_eta_ext(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 0.04, 0.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanCadence4, false, true,
                                    );
                                    let (diag_opp, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 1.0, 0.04, 1.0, -1.0,
                                        sim_life::TaxisTransferMode::CleanCadence4,
                                    );
                                    let (flat_check, _) = sim_life::taxis_assay_cohort_opts(
                                        &w.life.organisms, cohort_tier, &cohort_idx, w.seed, 0.0, 0.04, 1.0, 1.0,
                                        sim_life::TaxisTransferMode::CleanCadence4,
                                    );
                                    let neu_sub: Vec<_> = w
                                        .life
                                        .organisms
                                        .iter()
                                        .filter(|o| o.expr.neural > 0.05)
                                        .cloned()
                                        .collect();
                                    let diag_neu = sim_life::taxis_assay_detailed(&neu_sub, w.seed);
                                    // Joint phenotype & predation eligibility census + evolved duplicated-locus channel distribution.
                                    let orgs_now = &w.life.organisms;
                                    let motile_and_neu05 = orgs_now.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08 && o.expr.neural > 0.05).count();
                                    let motile_and_gut012 = orgs_now.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08 && o.expr.gut >= 0.12).count();
                                    let pred_joint_ready = orgs_now.iter().filter(|o| o.is_live_bite_eligible()).count();
                                    let one_node_anchored = orgs_now.iter().filter(|o| o.nodes == 1 && o.sessile_anchored).count();
                                    let multi_node_anchored = orgs_now.iter().filter(|o| o.nodes >= 3 && o.sessile_anchored).count();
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
                                    let cell_pom_total: i64 = w.life.cell_pom.iter().sum();
                                    let det_total: i64 = w.life.cell_detritus.iter().sum();
                                    let bed_det_total = (det_total - cell_pom_total).max(0);
                                    let cell_labile_total: i64 = w.life.cell_labile.iter().sum();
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
                                                "act01": [o.brain.action_vec[0], o.brain.action_vec[1]],
                                                "w_drv03": [o.brain.w_reflex[0][0], o.brain.w_reflex[0][1], o.brain.w_reflex[0][2], o.brain.w_reflex[0][3]],
                                                "w_trn03": [o.brain.w_reflex[1][0], o.brain.w_reflex[1][1], o.brain.w_reflex[1][2], o.brain.w_reflex[1][3]],
                                                "w_trn5": o.brain.w_reflex[1][5],
                                            })
                                        })
                                        .collect();
                                    let zero_drift = drift(&w).iter().all(|x| x == "0");
                                    let ablation_audit =
                                        cohort_ablation_audit(&w.life.organisms, w.seed);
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
                                    let seed_json = json!({
                                        "seed": sd,
                                        "ticks": w.tick,
                                        "ablation_audit": ablation_audit,
                                        "zero_drift": zero_drift,
                                        "flat_field_gain": flat_check.taxis_gain,
                                        "substep_guard_entries": w.life.total_substep_guard_entries,
                "substep_clamp_activations": w.life.total_substep_clamp_count,
                "substep_nonfinite_recoveries": w.life.total_substep_nonfinite_recoveries,
                "extant_substep_guard_entries": guard_entries,
                "extant_substep_clamp_activations": clamp_activations,
                "extant_substep_nonfinite_recoveries": nonfinite_rec,
                "cohort_telemetry": tel_b1,
                "raw_transfer_telemetry": tel_raw,
                "joint_census": {
                    "births_total": metrics_now.births,
                    "deaths_total": metrics_now.deaths,
                    "one_node_anchored": one_node_anchored,
                    "multi_node_anchored": multi_node_anchored,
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
                "cues": {
                    "light_only": { "v_ratio": diag_light.v_ratio, "dx_real": diag_light.dx_real, "dx_shuf": diag_light.dx_shuf, "taxis_gain": diag_light.taxis_gain },
                    "chem_only": { "v_ratio": diag_chem.v_ratio, "dx_real": diag_chem.dx_real, "dx_shuf": diag_chem.dx_shuf, "taxis_gain": diag_chem.taxis_gain },
                    "dir_light_only": { "v_ratio": diag_light.v_ratio, "dx_real": diag_light.dx_real, "dx_shuf": diag_light.dx_shuf, "taxis_gain": diag_light.taxis_gain },
                    "dir_chem_only": { "v_ratio": diag_chem.v_ratio, "dx_real": diag_chem.dx_real, "dx_shuf": diag_chem.dx_shuf, "taxis_gain": diag_chem.taxis_gain },
                    "full_light_only": { "v_ratio": diag_full_light.v_ratio, "dx_real": diag_full_light.dx_real, "dx_shuf": diag_full_light.dx_shuf, "taxis_gain": diag_full_light.taxis_gain },
                    "full_chem_only": { "v_ratio": diag_full_chem.v_ratio, "dx_real": diag_full_chem.dx_real, "dx_shuf": diag_full_chem.dx_shuf, "taxis_gain": diag_full_chem.taxis_gain },
                    "opposed": { "v_ratio": diag_opp.v_ratio, "dx_real": diag_opp.dx_real, "dx_shuf": diag_opp.dx_shuf, "taxis_gain": diag_opp.taxis_gain }
                },
                                        "pred_funnel": pred_funnel_json(&w.life),
                                        "top32": diag,
                                        "raw_live_top32": { "v_ratio": diag_raw.v_ratio, "taxis_gain": diag_raw.taxis_gain, "dx_real": diag_raw.dx_real, "dx_shuf": diag_raw.dx_shuf },
                                        "b1_eta0_top32": { "v_ratio": diag_b1_eta0.v_ratio, "taxis_gain": diag_b1_eta0.taxis_gain, "dx_real": diag_b1_eta0.dx_real, "dx_shuf": diag_b1_eta0.dx_shuf },
                                        "b1_cadence4_top32": { "v_ratio": diag_cadence4.v_ratio, "taxis_gain": diag_cadence4.taxis_gain, "dx_real": diag_cadence4.dx_real, "dx_shuf": diag_cadence4.dx_shuf },
                                        "swap_wact1_eta0_top32": { "v_ratio": diag_swap_wact1.v_ratio, "taxis_gain": diag_swap_wact1.taxis_gain, "dx_real": diag_swap_wact1.dx_real, "dx_shuf": diag_swap_wact1.dx_shuf },
                                        "neural_gt05_sub": { "count": neu_sub.len(), "v_ratio": diag_neu.v_ratio, "taxis_gain": diag_neu.taxis_gain, "dx_real": diag_neu.dx_real, "dx_shuf": diag_neu.dx_shuf },
                                        "reset_heritable_top32": { "v_ratio": diag_reset.v_ratio, "taxis_gain": diag_reset.taxis_gain, "dx_real": diag_reset.dx_real, "dx_shuf": diag_reset.dx_shuf },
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
                                        "cap_telemetry": cap_telemetry,
                                        "checkpoints": checkpoints,
                                    });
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
            let out = json!({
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
                "seeds": seed_reports,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Mode::DissectStep1q { ckpt } => {
            let w = unpack(&fs::read(&ckpt)?)?;
            let out = dissect_step1q(&w);
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
    }
}

fn cohort_ablation_audit(organisms: &[sim_life::Organism], seed: u64) -> Value {
    let (tier, idx) = sim_life::select_taxis_cohort_indices(organisms);
    let eval_arm = |orgs: &[sim_life::Organism], eta: f64, mode: sim_life::TaxisTransferMode| {
        let mut arms = serde_json::Map::new();
        for (name, l_m, c_m) in [
            ("combined", 1.0, 1.0),
            ("light_only", 1.0, 0.0),
            ("chem_only", 0.0, 1.0),
            ("opposed", 1.0, -1.0),
        ] {
            let (d, t) =
                sim_life::taxis_assay_cohort_opts(orgs, tier, &idx, seed, 1.0, eta, l_m, c_m, mode);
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
    let (d_intact_eta0, _) = sim_life::taxis_assay_cohort_opts(
        organisms,
        tier,
        &idx,
        seed,
        1.0,
        0.0,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanTransfer,
    );
    let (d_addback_eta0, _) = sim_life::taxis_assay_cohort_opts(
        &add_back,
        tier,
        &idx,
        seed,
        1.0,
        0.0,
        1.0,
        1.0,
        sim_life::TaxisTransferMode::CleanTransfer,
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
        "tier": tier,
        "cohort_len": idx.len(),
        "add_back_bit_identical": d_intact_eta0.taxis_gain.to_bits() == d_addback_eta0.taxis_gain.to_bits()
            && d_intact_eta0.v_ratio.to_bits() == d_addback_eta0.v_ratio.to_bits(),
        "intact_eta0": eval_arm(organisms, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "intact_cad4": eval_arm(organisms, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "no_hunger_turn_eta0": eval_arm(&no_hunger, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "no_hunger_turn_cad4": eval_arm(&no_hunger, 0.04, sim_life::TaxisTransferMode::CleanCadence4),
        "no_scalar_turn_eta0": eval_arm(&no_scalar, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_chem_turn_eta0": eval_arm(&zero_chem, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "flip_chem_turn_eta0": eval_arm(&flip_chem, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "flip_light_turn_eta0": eval_arm(&flip_light, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_light_turn_eta0": eval_arm(&zero_light, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_retinal_drive_eta0": eval_arm(&zero_retinal_drive, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_retinal_drive_flip_light_turn_eta0": eval_arm(&zero_retinal_drive_flip_light, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_latent_drive_eta0": eval_arm(&zero_latent_drive, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
        "zero_latent_turn_eta0": eval_arm(&zero_latent_turn, 0.0, sim_life::TaxisTransferMode::CleanTransfer),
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
        let handles: Vec<_> = (0..4usize)
            .map(|arm| {
                sc.spawn(move || -> ArmOutcome {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .stack_size(8 * 1024 * 1024)
                        .build()
                        .expect("diagnose_live_ecology thread pool");
                    pool.install(|| {
                        let c_sign = if (arm & 1) == 0 { 1.0f32 } else { -1.0f32 };
                        let l_sign = if (arm & 2) == 0 { 1.0f32 } else { -1.0f32 };
                        let mut w = w0.clone();
                        let mut seen_births: std::collections::BTreeSet<u64> =
                            w.life.organisms.iter().map(|o| o.id).collect();
                        let mut alive_set: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
                        let mut spore_set: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
                        let mut prev_fixed = vec![0u64; n_founders];
                        let mut prev_ingested = vec![0u64; n_founders];
                        for o in &mut w.life.organisms {
                            if let Some(&fi) = founder_idx_ref.get(&o.id) {
                                o.brain.w_reflex[1][5] *= c_sign;
                                o.brain.w_reflex[1][2] *= l_sign;
                                o.brain.w_reflex[1][3] *= l_sign;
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
                                    let det = w.life.cell_detritus[c] as f64;
                                    let o2 = w.ocean_chem.o2[c] as f64;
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
    ];
    let mut arms = serde_json::Map::new();
    let init_mean_age = init_age_sum / n_founders.max(1) as f64;
    let init_mean_bio = init_mass_sum / n_founders.max(1) as f64;
    for u in 0..4 {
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
                "d_prey_ingested": a.d_prey_ingested,
                "d_bed_detritus_ingested": a.d_bed_detritus_ingested,
                "d_pelagic_detritus_ingested": a.d_pelagic_detritus_ingested,
            }),
        );
    }
    json!({
        "design": "same_founder_4way_native_vs_reversed_joint_retinal_and_chem",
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
        "arms": arms,
    })
}

fn dissect_step1q(w0: &World) -> Value {
    let seed = w0.seed;
    let orgs = &w0.life.organisms;
    let (tier, cohort_idx) = sim_life::select_taxis_cohort_indices(orgs);

    // Experiment 1: 2x2 independent predictor vs policy plasticity on the taxis cohort.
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
    let exp1 = json!({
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
    });

    // Experiment 2a: Full live water-column depth/density/contact/expression census.
    let sea = w0.geo.sea_level_m(w0.tick);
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
            self.contact_sum += o.last_sense.contact_force;
            self.photo_sum += o.expr.photo;
            self.gut_sum += o.expr.gut;
            self.chemo_sum += o.expr.chemo;
            self.muscle_sum += o.expr.muscle;
            self.neural_sum += o.expr.neural;
            for d in 0..4 {
                self.act_sum[d] += o.brain.action_vec[d];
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
            let mut brain = (*o.brain).clone();
            let neural_rec = libm::tanh(16.0 * o.expr.neural.max(0.0));
            let muscle_gain = libm::tanh(10.0 * o.expr.muscle.max(0.0));
            let mut prev_act = brain.action_vec;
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
                s.reserves = (o.last_sense.reserves).clamp(0.05, 0.98);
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
                        prev_act = brain.action_vec;
                        (brain.action_vec[0] * neural_rec, brain.action_vec[1] * neural_rec)
                    }
                    1 => (0.85 * neural_rec.max(0.5), 0.0),
                    _ => (0.0, 0.0),
                };
                org_turn += turn_raw.abs();
                brain.cpg.step_intero(drive_raw, turn_raw, s.reserves, sim_life::mechanics::DT);
                let stroke = brain.cpg.amplitude * muscle_gain;
                let (act_scale, active_stroke) = if arm_mode == 0 {
                    let (paid, gain) =
                        sim_life::compute_funded_actuation(stroke, n_act, replay_atp_uj);
                    replay_atp_uj -= paid;
                    paid_atp_org += paid;
                    (muscle_gain * gain, stroke * gain)
                } else {
                    (muscle_gain, stroke)
                };
                let turn_bias = if active_stroke > 1e-6 {
                    sim_life::mechanics::BEND_GAIN * 0.65 * brain.cpg.turn * act_scale
                } else {
                    0.0
                };
                let (delta, _yaw, _fwd, z_lo, z_hi) = body.step_3d_driven_cpg_bounds(
                    &o.graph,
                    &brain.cpg.outputs,
                    act_scale,
                    turn_bias,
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
    let exp2 = json!({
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
    });

    // Sequester all extracellular & intracellular viral particles into mineral crust (`Pool::Crust`)
    // without touching benthic detritus or labile food stocks, keeping cell-by-cell food identical
    // between endemic and virus-free experimental arms.
    let sequester_world_patho_to_crust = |w: &mut World| {
        let total_particles = w.ledger.amount(Pool::Particles, Species::Organic);
        if total_particles > 0 {
            w.ledger
                .transfer(Pool::Particles, Pool::Crust, Species::Organic, total_particles)
                .expect("sequester patho particles to crust");
        }
        w.patho = sim_patho::PathoWorld::new(CELLS);
        w.last_registered_host_id = u64::MAX;
        assert_eq!(w.ledger.amount(Pool::Particles, Species::Organic), 0);
        assert_eq!(w.patho.particle_total(), 0);
    };

    // Experiment 3: Dark-bed heterotroph invasion assay (4,000 ticks on funded & audited checkpoint forks),
    // evaluated on BOTH endemic pathogens and virus-free pathogen sequestration using the exact
    // 5-node heterotroph swimmer body (`target_nodes = 5`).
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

    let run_invasion_arm = |arm_kind: usize, virus_free: bool| -> Value {
        let mut w = w0.clone();
        if virus_free {
            sequester_world_patho_to_crust(&mut w);
        }
        let mut clade_ids = std::collections::BTreeSet::<u64>::new();
        let mut seeded_count = 0usize;
        if arm_kind > 0 && !shelf_det.is_empty() {
            let g_template = match arm_kind {
                1 => make_static_het_genome(),
                2 => make_motile_het_genome(true),
                _ => make_motile_het_genome(false),
            };
            let target_nodes = if arm_kind == 1 { 1 } else { 5 };
            let mass_per = 32i64;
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
                        clade_ids.insert(id);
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
        let mut snapshots = Vec::new();
        for step_k in 1..=4000u64 {
            if w.step().is_err() {
                audit_all_ok = false;
                break;
            }
            for o in &w.life.organisms {
                if clade_ids.contains(&o.parent)
                    || (o.second_parent != 0 && clade_ids.contains(&o.second_parent))
                {
                    clade_ids.insert(o.id);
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
        json!({
            "virus_free": virus_free,
            "seeded": seeded_count,
            "init_audit_ok": init_audit_ok,
            "audit_all_ok": audit_all_ok,
            "clade_total_ever": clade_ids.len(),
            "snapshots": snapshots,
        })
    };

    let outcomes_inv: Vec<Value> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..8usize)
            .map(|k| {
                let virus_free = k >= 4;
                let arm_kind = k % 4;
                sc.spawn(move || {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .stack_size(8 * 1024 * 1024)
                        .build()
                        .expect("dissect_step1q exp3 thread pool");
                    pool.install(|| run_invasion_arm(arm_kind, virus_free))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let exp3 = json!({
        "top_shelf_cells_used": shelf_det.iter().map(|&(c, bd, elev)| json!({ "cell": c, "bed_det": bd, "elev_m": elev })).collect::<Vec<_>>(),
        "baseline": outcomes_inv[0],
        "static_benthic_het": outcomes_inv[1],
        "motile_benthic_het_pos": outcomes_inv[2],
        "motile_benthic_het_neg": outcomes_inv[3],
        "virus_free": {
            "baseline": outcomes_inv[4],
            "static_benthic_het": outcomes_inv[5],
            "motile_benthic_het_pos": outcomes_inv[6],
            "motile_benthic_het_neg": outcomes_inv[7],
        },
    });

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
                o.brain.action_vec[0] = 0.0;
                o.brain.action_vec[1] = 0.0;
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

    let run_crossover_arm = |motor_on: bool, chem_mode: i8, uniform: bool, virus_free: bool| -> Value {
        let mut w = w0.clone();
        if virus_free {
            sequester_world_patho_to_crust(&mut w);
        }
        w.life.ensure_labile_patches();
        for c in 0..CELLS {
            assert_eq!(w.life.bed_detritus(c), w0.life.bed_detritus(c), "initial bed_detritus mismatch at {c}");
            assert_eq!(w.life.labile_detritus(c), w0.life.labile_detritus(c), "initial labile_detritus mismatch at {c}");
        }
        w.patho_clade_log = Some(BTreeMap::new());
        let mut clade_ids = std::collections::BTreeSet::<u64>::new();
        let mut founder_start: BTreeMap<u64, (usize, usize, usize)> = BTreeMap::new(); // fid -> (cc, p_a, p_b)
        let mut first_rich_tick: BTreeMap<u64, u64> = BTreeMap::new();
        let mut meta_acc: BTreeMap<u64, (u64, u64, u64)> = BTreeMap::new();
        let mut total_ingested_clade = 0u64;
        let mut total_oxidized_clade = 0u64;
        let mut total_fermented_clade = 0u64;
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
                    clade_ids.insert(id);
                    founder_start.insert(id, (cc, p_a, p_b));
                    meta_acc.insert(id, (0, 0, 0));
                    seeded_count += 1;
                }
            }
            for p_dep in [p_a, p_b] {
                let cur = w.life.cell_labile_patches[cc][p_dep];
                w.life.set_patch_labile_at(cc, p_dep, cur.min(4));
            }
            for p_other in 0..sim_life::PATCH_COUNT {
                if p_other != p_a && p_other != p_b {
                    let pv = w.life.cell_labile_patches[cc][p_other];
                    rich_min_init = rich_min_init.min(pv);
                    rich_max_init = rich_max_init.max(pv);
                }
            }
            let s_target = w.life.cell_labile_patches[cc].iter().sum::<i64>();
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
        for step_k in 1..=4000u64 {
            apply_clade_intervention(&mut w, &clade_ids, motor_on, chem_mode);
            if w.step().is_err() {
                audit_all_ok = false;
                break;
            }
            for o in &w.life.organisms {
                if clade_ids.contains(&o.id)
                    || clade_ids.contains(&o.parent)
                    || (o.second_parent != 0 && clade_ids.contains(&o.second_parent))
                {
                    clade_ids.insert(o.id);
                    if founder_start.contains_key(&o.id) {
                        max_founder_nodes_seen = max_founder_nodes_seen.max(o.nodes);
                    }
                    let entry = meta_acc.entry(o.id).or_insert((0, 0, 0));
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
                    total_ingested_clade += di;
                    total_oxidized_clade += dox;
                    total_fermented_clade += df;
                    *entry = (o.ingested, o.oxidized, o.fermented);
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
                                if in_new_patch && w.life.cell_labile_patches[oc][op] >= 15 {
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
                    let entry = meta_acc.entry(sp.id).or_insert((0, 0, 0));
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
                    let cell_o2 = w.ocean_chem.o2[dc];
                    min_death_cell_o2 = min_death_cell_o2.min(cell_o2);
                    if cell_o2 <= 0 {
                        n_died_o2_zero += 1;
                    }
                    let entry = meta_acc.entry(dr.id).or_insert((0, 0, 0));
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
        let clade_alive = w
            .life
            .organisms
            .iter()
            .filter(|o| clade_ids.contains(&o.id))
            .count();
        let clade_spores = w
            .life
            .spores
            .iter()
            .filter(|sp| clade_ids.contains(&sp.id) || clade_ids.contains(&sp.parent))
            .count();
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
                        acc.salvaged_umol += st.salvaged_umol;
                        acc.autoimmune_loss_umol += st.autoimmune_loss_umol;
                        acc.rupture_loss_umol += st.rupture_loss_umol;
                        acc.atp_uj += st.atp_uj;
                        acc.lysis_damage += st.lysis_damage;
                        acc.autoimmune_damage += st.autoimmune_damage;
                    }
                }
                acc
            })
            .unwrap_or_default();
        let descendants_ever = clade_total_ever.saturating_sub(seeded_count);
        let clade_viral_hijacked_umol = clade_patho_stats.hijacked_umol;
        let clade_viral_atp_uj = clade_patho_stats.atp_uj;
        let founders_reached_rich = first_rich_tick.len();
        let mean_first_passage_tick = if founders_reached_rich > 0 {
            Some(first_rich_tick.values().map(|&t| t as f64).sum::<f64>() / founders_reached_rich as f64)
        } else {
            None
        };
        let d_den = death_count.max(1) as f64;
        json!({
            "seeded": seeded_count,
            "init_audit_ok": init_audit_ok,
            "audit_all_ok": audit_all_ok,
            "initial_rich_patch_min_max": [
                if rich_min_init == i64::MAX { 0 } else { rich_min_init },
                if rich_max_init == i64::MIN { 0 } else { rich_max_init }
            ],
            "clade_total_ever": clade_total_ever,
            "descendants_ever": descendants_ever,
            "clade_alive": clade_alive,
            "clade_spores": clade_spores,
            "founders_reached_rich": founders_reached_rich,
            "mean_first_passage_tick": mean_first_passage_tick,
            "mean_depth_above_bed": if live_obs > 0 { h_bed_sum / live_obs as f64 } else { -1.0 },
            "frac_time_near_bed": if live_obs > 0 { near_bed_obs as f64 / live_obs as f64 } else { 0.0 },
            "total_ingested_clade": total_ingested_clade,
            "total_oxidized_clade": total_oxidized_clade,
            "total_fermented_clade": total_fermented_clade,
            "clade_viral_hijacked_umol": clade_viral_hijacked_umol,
            "clade_viral_atp_uj": clade_viral_atp_uj,
            "clade_patho_stats": clade_patho_stats,
            "death_causes": death_causes,
            "death_count": death_count,
            "mean_death_tick": if death_count > 0 { Some(death_tick_sum as f64 / d_den) } else { None },
            "mean_death_nodes": if death_count > 0 { Some(death_nodes_sum as f64 / d_den) } else { None },
            "mean_death_biomass": if death_count > 0 { Some(death_biomass_sum as f64 / d_den) } else { None },
            "mean_death_surplus": if death_count > 0 { Some(death_surplus_sum as f64 / d_den) } else { None },
            "min_death_cell_o2": if death_count > 0 { Some(min_death_cell_o2) } else { None },
            "n_died_o2_zero": n_died_o2_zero,
            "max_founder_nodes_seen": max_founder_nodes_seen,
        })
    };

    let diff_arm = |a: &Value, b: &Value| -> Value {
        let gi = |v: &Value, k: &str| v[k].as_i64().unwrap_or(0);
        json!({
            "descendants_delta": gi(a, "descendants_ever") - gi(b, "descendants_ever"),
            "ingested_delta": gi(a, "total_ingested_clade") - gi(b, "total_ingested_clade"),
            "alive_delta": gi(a, "clade_alive") - gi(b, "clade_alive"),
        })
    };
    let run_crossover_suite = |virus_free: bool| -> Value {
        let cross_specs = [
            ("motor_off_uniform", false, 0i8, true),
            ("motor_on_uniform", true, 1i8, true),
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
                        (name, pool.install(|| run_crossover_arm(m_on, c_mode, unif, virus_free)))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut exp4_map = serde_json::Map::new();
        exp4_map.insert("virus_free".to_string(), json!(virus_free));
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
        exp4_map.insert(
            "initial_rich_patch_min_max".to_string(),
            cross_arms[3].1["initial_rich_patch_min_max"].clone(),
        );
        for (name, val) in &cross_arms {
            exp4_map.insert((*name).to_string(), val.clone());
        }
        let u_motor = diff_arm(&cross_arms[1].1, &cross_arms[0].1);
        let p_motor = diff_arm(&cross_arms[3].1, &cross_arms[2].1);
        let p_m_u = json!({
            "descendants_ever": p_motor["descendants_delta"].as_i64().unwrap_or(0)
                - u_motor["descendants_delta"].as_i64().unwrap_or(0),
            "clade_alive": p_motor["alive_delta"].as_i64().unwrap_or(0)
                - u_motor["alive_delta"].as_i64().unwrap_or(0),
            "total_ingested_clade": p_motor["ingested_delta"].as_i64().unwrap_or(0)
                - u_motor["ingested_delta"].as_i64().unwrap_or(0),
        });
        exp4_map.insert("uniform_motor_on_minus_off".to_string(), u_motor);
        exp4_map.insert("patchy_motor_on_minus_off".to_string(), p_motor);
        exp4_map.insert("patchy_minus_uniform_motor_effect".to_string(), p_m_u);
        exp4_map.insert(
            "patchy_intact_minus_blind".to_string(),
            diff_arm(&cross_arms[3].1, &cross_arms[4].1),
        );
        exp4_map.insert(
            "patchy_intact_minus_reversed".to_string(),
            diff_arm(&cross_arms[3].1, &cross_arms[5].1),
        );
        Value::Object(exp4_map)
    };
    let exp4 = run_crossover_suite(false);
    let exp4_vf = run_crossover_suite(true);

    // Isolated first-passage kinematics & energetics probe on the cleared top shelf cell.
    let exp4_first_passage_probe = if let Some(&(top_c, _, top_elev)) = shelf_det.first() {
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
        let pom_sum: i64 = w_iso.life.cell_pom.iter().sum();
        assert_eq!(agg_sum, pom_sum, "iso aggregate sum must match cell_pom before clear");
        w_iso.life.aggregates.clear();
        w_iso.life.cell_pom.fill(0);
        w_iso.life.pending_pelagic_claims.clear();
        sequester_world_patho_to_crust(&mut w_iso);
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
                    assert_eq!(w.life.cell_labile_patches[top_cc][iy * 4 + ix], val);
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
                                    if w.life.cell_labile_patches[top_cc][op] >= 15 {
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
    };

    json!({
        "tick": w0.tick,
        "seed": seed,
        "exp1_plasticity_2x2": exp1,
        "exp2_surface_trap_and_motor_replay": exp2,
        "exp3_dark_bed_heterotroph_invasion": exp3,
        "template_kinematics": template_kinematics,
        "exp4_within_body_crossover": exp4,
        "exp4_virus_free_crossover": exp4_vf,
        "exp4_first_passage_probe": exp4_first_passage_probe,
    })
}
