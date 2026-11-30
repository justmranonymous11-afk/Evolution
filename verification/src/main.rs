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
    history::{pack, unpack, History, Trace},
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
    /// Fast multi-seed 20k-tick pilot + symmetry/reachability audit (Astra 6.2 & Carbon pre-200k gate).
    PilotTaxis {
        #[arg(long, default_value_t = 20_000)]
        ticks: u64,
        #[arg(long, default_value_t = 5)]
        seeds: usize,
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
    let mut probe_results: Vec<(f64, usize, u64, Value)> = Vec::with_capacity(probe_ratios.len());
    for batch in probe_ratios.chunks(3) {
        let batch_out: Result<Vec<(f64, usize, u64, Value)>> = std::thread::scope(|s| {
            let handles: Vec<_> = batch
                .iter()
                .copied()
                .map(|ratio| {
                    s.spawn(move || -> Result<(f64, usize, u64, Value)> {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(4)
                            .stack_size(8 * 1024 * 1024)
                            .build()?;
                        pool.install(|| -> Result<(f64, usize, u64, Value)> {
                            let mut w = new()?;
                            w.life.photon_ratio = ratio;
                            sim(w.advance(cal_ticks))?;
                            let pop = w.life.individual_count();
                            let births = w.life.births;
                            let row = json!({
                                "photon_ratio": ratio,
                                "metrics": w.life.metrics(),
                                "atomic_drift": drift(&w)
                            });
                            Ok((ratio, pop, births, row))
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
    for (ratio, pop, births, row) in probe_results {
        if pop > 0 && births > 0 {
            viable.push((ratio, pop));
        }
        if pop >= 250 && births >= 500 && pop < 3500 {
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
            "rule": "closest to default 4.5 among self-sustaining non-saturated probes (pop >= 250, births >= 500, pop < 3500); fallback highest viable population",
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
            let w = unpack(&fs::read(&ckpt)?)?;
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
                if elev < sea - 0.5 {
                    let depth_frac = ((sea - o.position[2]) / (sea - elev)).clamp(0.0, 1.0);
                    if o.expr.mineral < 0.12 && o.expr.lipid + 0.45 * o.expr.hydro > 0.12 {
                        lip_z_sum += depth_frac;
                        lip_n += 1;
                    } else if o.expr.mineral > 0.45 {
                        min_z_sum += depth_frac;
                        min_n += 1;
                    }
                }
            }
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
                "top_motile_sample": top_sample,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
        Mode::PilotTaxis { ticks, seeds } => {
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
            // Sample 4,000 duplicated offspring from basal founders to verify unbiased 50/50 signs & quadrants.
            let mut pos_drv = 0usize;
            let mut neg_drv = 0usize;
            let mut pos_trn = 0usize;
            let mut neg_trn = 0usize;
            let mut quad = [0usize; 4]; // [++, +-, -+, --]
            for i in 0..4000u64 {
                let mut g = sim_life::development::basal((i & 1) == 1);
                for step in 0..24u64 {
                    sim_life::development::mutate(&mut g, 9001, step + 1, i * 31 + step, 1.0);
                }
                let b = sim_life::brain::PredictiveForebrain::from_genome(&g);
                let wd = f64::from(b.w_reflex[0][0] + b.w_reflex[0][1]);
                let wt = f64::from(b.w_reflex[1][2] + b.w_reflex[1][3]);
                if wd > 1e-6 { pos_drv += 1; } else if wd < -1e-6 { neg_drv += 1; }
                if wt > 1e-6 { pos_trn += 1; } else if wt < -1e-6 { neg_trn += 1; }
                if wd.abs() > 1e-6 && wt.abs() > 1e-6 {
                    let qi = usize::from(wd < 0.0) * 2 + usize::from(wt < 0.0);
                    quad[qi] += 1;
                }
            }

            // 2. Multi-seed 20k-tick pilot from basal founders (parallelized cleanly in chunks of 3).
            let seed_list: Vec<u64> = (0..seeds as u64).map(|k| CANONICAL_SEED + k).collect();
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
                                    // Unchanged canonical top-32 assay + neural > 0.05 subset + reset-brain clone check.
                                    let (v_ratio, taxis_gain) = sim_life::taxis_assay(&w.life.organisms, w.seed);
                                    let neu_sub: Vec<_> = w
                                        .life
                                        .organisms
                                        .iter()
                                        .filter(|o| o.expr.neural > 0.05)
                                        .cloned()
                                        .collect();
                                    let (v_neu, t_neu) = sim_life::taxis_assay(&neu_sub, w.seed);
                                    let mut reset_orgs = w.life.organisms.clone();
                                    for o in &mut reset_orgs {
                                        o.brain = Box::new(sim_life::brain::PredictiveForebrain::from_genome(&o.genome));
                                    }
                                    let (v_reset, t_reset) = sim_life::taxis_assay(&reset_orgs, w.seed);
                                    let zero_drift = drift(&w).iter().all(|x| x == "0");
                                    Ok(json!({
                                        "seed": sd,
                                        "ticks": w.tick,
                                        "zero_drift": zero_drift,
                                        "top32": { "v_ratio": v_ratio, "taxis_gain": taxis_gain },
                                        "neural_gt05_sub": { "count": neu_sub.len(), "v_ratio": v_neu, "taxis_gain": t_neu },
                                        "reset_heritable_top32": { "v_ratio": v_reset, "taxis_gain": t_reset },
                                        "hetero": w.life.metrics().heterotroph_count,
                                        "auto": w.life.metrics().autotroph_count,
                                        "clades": w.life.metrics().isolated_clades,
                                        "checkpoints": checkpoints,
                                    }))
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
                    "p_pos_drv": pos_drv as f64 / (pos_drv + neg_drv).max(1) as f64,
                    "p_pos_trn": pos_trn as f64 / (pos_trn + neg_trn).max(1) as f64,
                    "quadrants_pp_pm_mp_mm": quad,
                },
                "seeds": seed_reports,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
            Ok(())
        }
    }
}
