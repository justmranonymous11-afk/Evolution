//! `score-worlds`: ecology and swim scores of saved checkpoints in one table, without stepping them.
use crate::physics::{physics_json, profile_name};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use sim_world::World;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use world_server::history::unpack_with_provenance;

const HEADING_ROTATIONS: usize = 8;

const ECOLOGY: [&str; 20] = [
    "#", "tick", "seed", "photon", "cap", "pop", "spores", "inf_live", "inf_dormant",
    "strains_extant", "strains_resident", "anchored", "flora", "bio_live", "bio_spore",
    "bio_flora", "clades", "disparity", "max_nodes", "pred_deaths",
];
const SWIM: [&str; 11] = [
    "#", "off_v_ratio", "off_gain", "world_v_ratio", "world_gain", "tier", "cohort", "strict",
    "rot8_mean_gain", "rot8_pos", "seconds",
];

/// Swim scores of one world: the gate score with the world's own settings, the old call that
/// fixes them to off, and the spread over eight heading rotations (each with its own shuffle
/// draw, as in `continue-pilot`).
pub fn swim_scores(w: &World) -> Value {
    let orgs = &w.life.organisms;
    let score = w.life.taxis_assay_world(w.seed);
    let (hard_v, hard_gain) = sim_life::taxis_assay(orgs, w.seed);
    let rotations: Vec<(f64, f64)> = (0..HEADING_ROTATIONS)
        .into_par_iter()
        .map(|k| {
            let seed = w
                .seed
                .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let offset = k as f64 * std::f64::consts::TAU / HEADING_ROTATIONS as f64;
            let d = w.life.taxis_assay_world_rotated(seed, offset).diagnostics;
            (d.v_ratio, d.taxis_gain)
        })
        .collect();
    let n = HEADING_ROTATIONS as f64;
    json!({
        "tick": w.tick,
        "world_settings": {
            "settings": score.settings,
            "v_ratio": score.diagnostics.v_ratio,
            "taxis_gain": score.diagnostics.taxis_gain,
            "dx_real": score.diagnostics.dx_real,
            "dx_shuf": score.diagnostics.dx_shuf,
            "max_single_v_ratio": score.diagnostics.max_single_v_ratio,
        },
        "hardcoded_settings_off": { "v_ratio": hard_v, "taxis_gain": hard_gain },
        "cohort_tier": score.cohort_tier,
        "cohort_size": score.cohort_size,
        "strict_cohort_size": sim_life::select_taxis_cohort_strict(orgs).len(),
        "rotations": {
            "count": HEADING_ROTATIONS,
            "mean_v_ratio": rotations.iter().map(|r| r.0).sum::<f64>() / n,
            "mean_taxis_gain": rotations.iter().map(|r| r.1).sum::<f64>() / n,
            "positive_taxis_gain": rotations.iter().filter(|r| r.1 > 0.0).count(),
            "taxis_gain": rotations.iter().map(|r| r.1).collect::<Vec<_>>(),
        },
    })
}

/// Living carbon by where it sits. `anchored_organisms` is a part of `live`.
pub fn biomass_json(w: &World) -> Value {
    let l = &w.life;
    let live: i128 = l.organisms.iter().map(|o| i128::from(o.biomass)).sum();
    let anchored: i128 = l
        .organisms
        .iter()
        .filter(|o| o.sessile_anchored)
        .map(|o| i128::from(o.biomass))
        .sum();
    let spore: i128 = l.spores.iter().map(|s| i128::from(s.biomass)).sum();
    let flora: i128 = l.sessile_flora.iter().map(|f| i128::from(f.biomass)).sum();
    json!({
        "live": live as i64,
        "anchored_organisms": anchored as i64,
        "spore": spore as i64,
        "sessile_flora": flora as i64,
        "total": l.organic_total(),
    })
}

/// Host, strain and sessile counts, each named for exactly what it counts.
pub fn census(w: &World) -> Map<String, Value> {
    let l = &w.life;
    let hosts = w.live_viral_prevalence();
    let arena = &w.patho.arena;
    let anchored = || l.organisms.iter().filter(|o| o.sessile_anchored);
    [
        ("infected_live", hosts.live_infected),
        ("infected_dormant", hosts.dormant_infected),
        // With a host or free particles, against all arena slots in use, extinct ancestors too.
        ("strains_extant", arena.extant_count()),
        ("strains_resident", arena.active_count()),
        // Flora records of their own, against organisms that have settled.
        ("sessile_flora", l.sessile_flora.len()),
        ("anchored_organisms", anchored().count()),
        (
            "anchored_with_sway",
            anchored().filter(|o| o.modal_sway.is_some()).count(),
        ),
    ]
    .into_iter()
    .map(|(name, n)| (name.to_string(), json!(n)))
    .collect()
}

/// Physics fields a checkpoint format does not store. The legacy loader sets them: switches off,
/// protocol strain limits, `p2_spatial_eps` at its default. No profile is applied.
pub fn fields_not_in_file(format_version: u32) -> Vec<&'static str> {
    let groups: [(u32, &[&'static str]); 6] = [
        (
            9,
            &[
                "enable_intralocus_recomb",
                "disable_p1_interface_mix",
                "p2_spatial_eps",
                "disable_p3_mass_action_bed",
            ],
        ),
        (
            11,
            &[
                "disable_optical_relief",
                "use_projected_area_optical",
                "enable_f2_same_layer_par",
                "use_swept_contact_predation",
                "use_non_interpenetrating_birth",
                "use_age_expenditure_senescence",
                "use_stock_dependent_sediment",
            ],
        ),
        (12, &["use_unified_feeding_kernel", "use_energetic_germination"]),
        (13, &["use_prepaid_stroke_escrow"]),
        (
            14,
            &[
                "use_settled_interoception",
                "disable_sh_linear_slip",
                "use_physical_modal_admission",
                "disable_fixed_rollout_candidates",
                "use_funded_target_slew",
            ],
        ),
        (15, &["strain_cap", "strain_phase2_threshold"]),
    ];
    groups
        .iter()
        .filter(|(since, _)| format_version < *since)
        .flat_map(|(_, names)| names.iter().copied())
        .collect()
}

fn score_file(path: &Path) -> Result<(World, Value)> {
    let started = Instant::now();
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let u = unpack_with_provenance(&bytes).with_context(|| format!("load {}", path.display()))?;
    let w = u.world;
    let m = w.life.metrics();
    let mut row = json!({
        "file": path.display().to_string(),
        "file_blake3": blake3::hash(&bytes).to_hex().to_string(),
        "format_version": u.format_version,
        "loader_notes": u.provenance_notes,
        "physics_not_stored_in_file": fields_not_in_file(u.format_version),
        "tick": w.tick,
        "seed": w.seed,
        "physics": physics_json(&w),
        "population": m.population,
        "spores": m.spore_count,
        "biomass_umol": biomass_json(&w),
        "clades": m.isolated_clades,
        "disparity": m.disparity,
        "max_nodes": m.max_nodes,
        "predation_deaths": m.predation_deaths,
        "swim": swim_scores(&w),
        "seconds": started.elapsed().as_secs_f64(),
    });
    if let Value::Object(map) = &mut row {
        map.extend(census(&w));
    }
    Ok((w, row))
}

fn switches_text(w: &World) -> String {
    let Value::Object(map) = json!(w.life.physics_switches()) else {
        return String::new();
    };
    let on: Vec<&str> = map
        .iter()
        .filter(|(_, v)| v.as_bool() == Some(true))
        .map(|(k, _)| k.as_str())
        .collect();
    let values: Vec<String> = map
        .iter()
        .filter(|(_, v)| !v.is_boolean())
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let on = if on.is_empty() { "none".to_string() } else { on.join(", ") };
    format!("{}; on: {on}", values.join(", "))
}

fn error_row(id: &str, columns: usize) -> Vec<String> {
    let mut row = vec!["-".to_string(); columns];
    row[0] = id.to_string();
    row[1] = "error".to_string();
    row
}

fn print_table(title: &str, head: &[&str], rows: &[Vec<String>]) {
    let width: Vec<usize> = (0..head.len())
        .map(|c| {
            rows.iter()
                .map(|r| r[c].len())
                .chain([head[c].len()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let line = |cells: Vec<&str>| {
        let cells: Vec<String> = cells
            .iter()
            .zip(&width)
            .map(|(c, w)| format!("{c:>w$}"))
            .collect();
        println!("{}", cells.join("  "));
    };
    println!("\n{title}");
    line(head.to_vec());
    for r in rows {
        line(r.iter().map(String::as_str).collect());
    }
}

/// Scores every file it can. A file that cannot be read becomes an error row; the table is saved
/// with the others and the command then fails.
pub fn command(ckpts: &[PathBuf], threads: usize, out: &Path) -> Result<()> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .stack_size(8 * 1024 * 1024)
        .build()?;
    let mut rows = Vec::with_capacity(ckpts.len());
    let mut ecology = Vec::new();
    let mut swim = Vec::new();
    let mut failed = 0usize;
    for (i, path) in ckpts.iter().enumerate() {
        let id = format!("[{}]", i + 1);
        let (w, row) = match pool.install(|| score_file(path)) {
            Ok(scored) => scored,
            Err(e) => {
                failed += 1;
                println!("{id} {}\n    ERROR: {e:#}", path.display());
                ecology.push(error_row(&id, ECOLOGY.len()));
                swim.push(error_row(&id, SWIM.len()));
                rows.push(json!({
                    "file": path.display().to_string(),
                    "error": format!("{e:#}"),
                }));
                continue;
            }
        };
        println!(
            "{id} {} (format v{}, profile {})\n    {}",
            path.display(),
            row["format_version"],
            profile_name(&w),
            switches_text(&w)
        );
        if let Some(missing) = row["physics_not_stored_in_file"].as_array().filter(|a| !a.is_empty()) {
            let names: Vec<&str> = missing.iter().filter_map(Value::as_str).collect();
            println!("    not stored in this format, set by the loader: {}", names.join(", "));
        }
        let int = |v: &Value| v.to_string();
        let b = &row["biomass_umol"];
        ecology.push(vec![
            id.clone(),
            int(&row["tick"]),
            int(&row["seed"]),
            int(&row["physics"]["photon_ratio"]),
            int(&row["physics"]["strain_cap"]),
            int(&row["population"]),
            int(&row["spores"]),
            int(&row["infected_live"]),
            int(&row["infected_dormant"]),
            int(&row["strains_extant"]),
            int(&row["strains_resident"]),
            int(&row["anchored_organisms"]),
            int(&row["sessile_flora"]),
            int(&b["live"]),
            int(&b["spore"]),
            int(&b["sessile_flora"]),
            int(&row["clades"]),
            format!("{:.4}", row["disparity"].as_f64().unwrap_or(f64::NAN)),
            int(&row["max_nodes"]),
            int(&row["predation_deaths"]),
        ]);
        let s = &row["swim"];
        let num = |v: &Value, digits: usize| match v.as_f64() {
            Some(x) if digits > 4 => format!("{x:+.3e}"),
            Some(x) => format!("{x:.digits$}"),
            None => "-".to_string(),
        };
        swim.push(vec![
            id,
            num(&s["hardcoded_settings_off"]["v_ratio"], 4),
            num(&s["hardcoded_settings_off"]["taxis_gain"], 9),
            num(&s["world_settings"]["v_ratio"], 4),
            num(&s["world_settings"]["taxis_gain"], 9),
            int(&s["cohort_tier"]),
            int(&s["cohort_size"]),
            int(&s["strict_cohort_size"]),
            num(&s["rotations"]["mean_taxis_gain"], 9),
            format!("{}/{HEADING_ROTATIONS}", s["rotations"]["positive_taxis_gain"]),
            num(&row["seconds"], 1),
        ]);
        rows.push(row);
    }
    print_table("Ecology (biomass in umol C)", &ECOLOGY, &ecology);
    print_table(
        "Swim score (off = old call with all four settings off, world = the world's own settings)",
        &SWIM,
        &swim,
    );
    crate::save(out, "score_worlds.json", &json!({ "worlds": rows }))?;
    println!("\nsaved {}", out.join("score_worlds.json").display());
    ensure!(failed == 0, "{failed} of {} files could not be scored", ckpts.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::TempDir;
    use world_server::history::pack;

    #[test]
    fn an_unreadable_file_becomes_a_row_and_fails_the_command() {
        let dir = TempDir::new("score_worlds");
        let (good, bad) = (dir.0.join("good.gnsz"), dir.0.join("bad.gnsz"));
        let mut w = World::new(811).unwrap();
        w.advance(16).unwrap();
        fs::write(&good, pack(&w).unwrap().1).unwrap();
        fs::write(&bad, b"not a checkpoint").unwrap();
        let files = [bad.clone(), good.clone(), dir.0.join("absent.gnsz"), good.clone()];
        let err = command(&files, 2, &dir.0).unwrap_err().to_string();
        assert!(err.contains("2 of 4"), "{err}");
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.0.join("score_worlds.json")).unwrap()).unwrap();
        let rows = saved["worlds"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert!(rows[0]["error"].as_str().unwrap().contains("invalid checkpoint"));
        assert!(rows[2]["error"].as_str().unwrap().contains("read"));
        for i in [1, 3] {
            assert!(rows[i]["error"].is_null());
            assert_eq!(rows[i]["tick"], json!(16));
            assert_eq!(rows[i]["population"], json!(w.life.organisms.len()));
        }
        assert!(command(&[good], 2, &dir.0).is_ok());
    }

    /// The old short names mixed live hosts with spores and live strains with extinct ones.
    #[test]
    fn census_separates_live_dormant_extant_and_resident() {
        let mut w = World::new(811).unwrap();
        w.advance(32).unwrap();
        w.seed_viral_strains(2).unwrap();
        w.advance(256).unwrap();
        let c = census(&w);
        let n = |k: &str| c[k].as_u64().unwrap() as usize;
        assert!(n("infected_live") <= w.life.organisms.len());
        assert!(n("infected_dormant") <= w.life.spores.len());
        assert_eq!(
            n("infected_live") + n("infected_dormant"),
            w.patho.infected_host_count()
        );
        assert_eq!(n("strains_extant"), w.patho.extant_viral_strain_count());
        assert_eq!(n("strains_resident"), w.patho.arena.active_count());
        assert!(n("strains_extant") <= n("strains_resident"));
        assert_eq!(n("sessile_flora"), w.life.sessile_flora.len());
        assert!(n("anchored_with_sway") <= n("anchored_organisms"));
        // The metric that was reported as "sessile" is the sum of two of them.
        assert_eq!(
            w.life.metrics().sessile_count,
            n("sessile_flora") + n("anchored_with_sway")
        );
    }
}
