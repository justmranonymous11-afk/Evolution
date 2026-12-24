//! Competition of genotypes recovered from two stored states. Cohort tags and
//! ancestry evidence live entirely in the observer. The engine never sees them.
use crate::jobs::Stop;
use anyhow::{anyhow, ensure, Result};
use serde_json::{json, Value};
use sim_world::World;
use std::collections::BTreeMap;

const REPLAY_LIMIT: u64 = 262_144;
#[derive(Clone, Copy)]
struct Line {
    source: u64,
    branch: Option<u64>,
}
struct Selection {
    historical: u64,
    modern: u64,
    evidence: Value,
}
fn select(historical: &World, present: &World, stop: &Stop) -> Result<Selection> {
    let first = historical
        .life
        .organisms
        .iter()
        .filter(|o| o.land.is_none())
        .min_by_key(|o| o.id)
        .ok_or_else(|| anyhow!("historical checkpoint has no marine organism"))?;
    let recent = present
        .life
        .organisms
        .iter()
        .filter(|o| o.land.is_none())
        .min_by_key(|o| (std::cmp::Reverse(o.generation), o.id))
        .ok_or_else(|| anyhow!("present checkpoint has no marine organism"))?;
    let fallback = |reason: &str| Selection {
        historical: first.id,
        modern: recent.id,
        evidence: json!({"relationship":"historical genotype competition","reason":reason}),
    };
    if historical.seed != present.seed {
        return Ok(fallback("different world seeds"));
    }
    if present.tick - historical.tick > REPLAY_LIMIT {
        return Ok(fallback(
            "replay exceeds the documented 262144-tick ancestry window",
        ));
    }
    let mut replay = historical.clone();
    let mut lines: BTreeMap<_, _> = replay
        .life
        .organisms
        .iter()
        .filter(|o| o.land.is_none())
        .map(|o| {
            (
                o.id,
                Line {
                    source: o.id,
                    branch: None,
                },
            )
        })
        .collect();
    while replay.tick < present.tick {
        stop.check()?;
        replay.step().map_err(|e| anyhow!(e))?;
        if replay.tick % 8 != 0 {
            continue;
        }
        let mut living = BTreeMap::new();
        for o in &replay.life.organisms {
            if let Some(&line) = lines.get(&o.id) {
                living.insert(o.id, line);
            } else if o.birth_tick == replay.tick {
                if let Some(&line) = lines.get(&o.parent).or_else(|| lines.get(&o.second_parent)) {
                    living.insert(
                        o.id,
                        Line {
                            source: line.source,
                            branch: line.branch.or(Some(o.id)),
                        },
                    );
                }
            }
        }
        lines = living;
    }
    let replay_hash = replay.hash().map_err(|e| anyhow!(e))?;
    if replay_hash != present.hash().map_err(|e| anyhow!(e))? {
        return Ok(fallback("replay does not match the present checkpoint"));
    }
    let mut branches: BTreeMap<u64, BTreeMap<u64, u64>> = BTreeMap::new();
    for (&id, line) in &lines {
        if let Some(branch) = line.branch {
            branches
                .entry(line.source)
                .or_default()
                .entry(branch)
                .or_insert(id);
        }
    }
    for (source, group) in &branches {
        if group.len() < 2 {
            continue;
        }
        let pair: Vec<_> = group
            .iter()
            .take(2)
            .map(|(&child, &sample)| json!({"first_child_id":child,"present_id":sample}))
            .collect();
        return Ok(Selection {
            historical: *source,
            modern: *group.values().next().unwrap(),
            evidence: json!({"relationship":"pairwise MRCA","replayed_ticks":present.tick-historical.tick,
                "present_replay_blake3":replay_hash,"present_pair":pair}),
        });
    }
    if let Some((&source, group)) = branches.first_key_value() {
        return Ok(Selection {
            historical: source,
            modern: *group.values().next().unwrap(),
            evidence: json!({"relationship":"observed ancestor of one selected present organism","present_replay_blake3":replay_hash,
                "replayed_ticks":present.tick-historical.tick,"reason":"no sampled pair with separate first-child branches at a stored organism"}),
        });
    }
    Ok(fallback(
        "no surviving descendant sampled from a historical birth branch",
    ))
}

/// Propagate the cohort label through actual births recorded in a completed L1 step.
fn observe_descendants(
    trial: &World,
    living: &mut BTreeMap<u64, usize>,
    birth_counts: &mut [u64; 2],
    deaths: &mut [u64; 2],
) {
    let mut next = BTreeMap::new();
    let mut retained = [0u64; 2];
    for o in &trial.life.organisms {
        if let Some(&cohort) = living.get(&o.id) {
            next.insert(o.id, cohort);
            retained[cohort] += 1;
        } else if o.birth_tick == trial.tick {
            if let Some(&cohort) = living.get(&o.parent) {
                next.insert(o.id, cohort);
                birth_counts[cohort] += 1;
            }
        }
    }
    for &cohort in living.values() {
        deaths[cohort] += 1;
    }
    for i in 0..2 {
        deaths[i] -= retained[i];
    }
    *living = next;
}

/// Run a deterministic common-environment competition in a private clone.
pub fn assay(ancestor: &World, present: &World, ticks: u64) -> Result<Value> {
    assay_selected(ancestor, present, ticks, None, None, &Stop::default())
}

/// Run a deterministic common-environment competition allowing explicit caller selection of
/// historical (`ancestor_id`) and/or contemporary (`present_id`) marine organisms from the
/// stored checkpoints (falling back to MRCA replay selection when omitted).
pub fn assay_selected(
    ancestor: &World,
    present: &World,
    ticks: u64,
    ancestor_id: Option<u64>,
    present_id: Option<u64>,
    stop: &Stop,
) -> Result<Value> {
    ensure!(
        ancestor.tick < present.tick,
        "historical tick must precede present tick"
    );
    ensure!(
        ticks > 0 && ticks <= 262_144,
        "assay duration must be 1..=262144 ticks"
    );
    ancestor.audit().map_err(|e| anyhow!(e))?;
    present.audit().map_err(|e| anyhow!(e))?;
    let end = present
        .tick
        .checked_add(ticks)
        .ok_or_else(|| anyhow!("tick overflow"))?;
    let selection = if ancestor_id.is_some() || present_id.is_some() {
        let base = if ancestor_id.is_none() || present_id.is_none() {
            Some(select(ancestor, present, stop)?)
        } else {
            None
        };
        let hist_id = ancestor_id.unwrap_or_else(|| base.as_ref().unwrap().historical);
        let mod_id = present_id.unwrap_or_else(|| base.as_ref().unwrap().modern);
        ensure!(
            ancestor
                .life
                .organisms
                .iter()
                .any(|o| o.id == hist_id && o.land.is_none()),
            "requested ancestor_id {} not found as marine organism at tick {}",
            hist_id,
            ancestor.tick
        );
        ensure!(
            present
                .life
                .organisms
                .iter()
                .any(|o| o.id == mod_id && o.land.is_none()),
            "requested present_id {} not found as marine organism at tick {}",
            mod_id,
            present.tick
        );
        Selection {
            historical: hist_id,
            modern: mod_id,
            evidence: json!({
                "relationship": "caller-selected lineage resurrection",
                "ancestor_id": hist_id,
                "present_id": mod_id
            }),
        }
    } else {
        select(ancestor, present, stop)?
    };
    let a = ancestor
        .life
        .organisms
        .iter()
        .find(|o| o.id == selection.historical)
        .unwrap();
    let b = present
        .life
        .organisms
        .iter()
        .find(|o| o.id == selection.modern)
        .unwrap();
    let mut trial = present.clone();
    let founders = trial
        .introduce_assay_pair(&a.genome, &b.genome)
        .map_err(|e| anyhow!(e))?;
    trial.audit().map_err(|e| anyhow!(e))?;
    let mut living = BTreeMap::new();
    for (cohort, pair) in founders.iter().enumerate() {
        for &id in pair {
            living.insert(id, cohort);
        }
    }
    let mut birth_counts = [0u64; 2];
    let mut deaths = [0u64; 2];
    while trial.tick < end {
        stop.check()?;
        trial.step().map_err(|e| anyhow!(e))?;
        if trial.tick % 8 != 0 {
            continue;
        }
        observe_descendants(&trial, &mut living, &mut birth_counts, &mut deaths);
    }
    trial.audit().map_err(|e| anyhow!(e))?;
    let mut counts = [0u64; 2];
    for &cohort in living.values() {
        counts[cohort] += 1;
    }
    let mut founder_survival = [0; 2];
    for (cohort, pair) in founders.iter().enumerate() {
        founder_survival[cohort] = pair.iter().filter(|id| living.contains_key(*id)).count();
    }
    let mut logs = [None; 2];
    for i in 0..2 {
        ensure!(
            counts[i] + deaths[i] == 2 + birth_counts[i],
            "cohort accounting failed"
        );
        if counts[i] > 0 {
            logs[i] = Some((counts[i] as f64 / 2.0).ln());
        }
    }
    let ratio = match logs {
        [Some(a), Some(b)] if b != 0.0 => Some(a / b),
        _ => None,
    };
    let genome_hash = |g: &protocol::Genome| -> Result<String> {
        Ok(blake3::hash(&bincode::serialize(g)?).to_hex().to_string())
    };
    Ok(json!({
        "historical_tick":ancestor.tick,"present_tick":present.tick,"assay_ticks":ticks,
        "source_world_hashes":[ancestor.hash().map_err(|e|anyhow!(e))?,present.hash().map_err(|e|anyhow!(e))?],
        "source_organism_ids":[a.id,b.id],"genome_blake3":[genome_hash(&a.genome)?,genome_hash(&b.genome)?],
        "ancestry":selection.evidence,"cohort_order":["historical","contemporary"],
        "founder_ids":founders,"initial_counts":[2,2],"end_counts":counts,"surviving_founders":founder_survival,
        "descendant_births":birth_counts,"cohort_deaths":deaths,
        "log_population_growth":logs,"relative_fitness_w":ratio,
        "undefined_ratio_reason":if ratio.is_some(){None}else if counts.contains(&0){Some("extinct cohort has undefined finite log growth")}else{Some("contemporary cohort has zero log growth")},
        "fitness_definition":"ln(N_historical_end/N_historical_start) / ln(N_contemporary_end/N_contemporary_start)",
        "funding":"Each founder receives 24 organic micromoles. Oxidation of one additional organic micromole pays synthesis and ATP. Detritus and mobilizable living reserves fund both cohorts.",
        "site_pairing":"Both genotypes start at each of the same two coupled geo marine sites (shelf + vent). Founder insertion order alternates between sites.",
        "end_state_blake3":trial.hash().map_err(|e|anyhow!(e))?,
        "atomic_drift":trial.ledger.totals().iter().zip(present.initial).map(|(&x,y)|(x-y) as i64).collect::<Vec<_>>()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn private_assay_counts_descendants_and_undefined_growth() {
        let a = World::new(4).unwrap();
        let mut b = a.clone();
        b.advance(2_000).unwrap();
        let h0 = a.hash().unwrap();
        let h1 = b.hash().unwrap();
        let short = assay(&a, &b, 1).unwrap();
        assert_eq!(short["end_counts"], json!([2, 2]));
        assert!(short["relative_fitness_w"].is_null());
        assert!(short["undefined_ratio_reason"].is_string());
        assert_eq!(short["ancestry"]["relationship"], "pairwise MRCA");
        let long = assay(&a, &b, 6000).unwrap();
        for i in 0..2 {
            assert_eq!(
                2 + long["descendant_births"][i].as_u64().unwrap(),
                long["end_counts"][i].as_u64().unwrap()
                    + long["cohort_deaths"][i].as_u64().unwrap()
            );
        }
        assert_eq!(a.hash().unwrap(), h0);
        assert_eq!(b.hash().unwrap(), h1);
        assert_eq!(long["atomic_drift"], json!(vec![0; 8]));
    }
}
