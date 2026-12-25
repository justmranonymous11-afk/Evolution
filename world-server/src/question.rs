//! The open question: will anything here learn to swim? The two bars, and every stored test.
//!
//! The bars come from verification/gates.toml when the program is built. The scores of earlier worlds
//! come from artifacts/swim_scores.jsonl, which scripts/swim_scores.py collects; the tests of a world
//! on this server from its record.
use crate::{about, history, record::Origin};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex, OnceLock},
};

const SCORES: &str = include_str!("../../artifacts/swim_scores.jsonl");
/// The present way of testing and the day it was changed. Since `UNCHANGED_SINCE` the bars are the
/// same.
const WAY: &str = "own_settings";
const WAY_CHANGED_ON: &str = "2026-12-24";
const UNCHANGED_SINCE: &str = "2026-11-26";
/// The speed that `v_ratio` of the swim test in sim-life is divided by.
const DRIFT_MM_S: u64 = 5;

/// A test passes when both values are above these.
struct Bars {
    speed: f64,
    gain_mm: f64,
}

/// Reads a rule like `motility_drift_ratio_gt = 3`.
fn bar(name: &str) -> Result<f64> {
    let value = about::GATES.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        (key.trim() == name).then(|| value.split('#').next().unwrap_or("").trim())
    });
    let value = value.with_context(|| format!("the gates do not name {name}"))?;
    Ok(value.parse()?)
}

impl Bars {
    fn read() -> Result<Self> {
        Ok(Self {
            speed: bar("motility_drift_ratio_gt")?,
            // The engine measures the gain in metres.
            gain_mm: 1000.0 * bar("taxis_gain_gt")?,
        })
    }

    fn passed(&self, test: &Value) -> bool {
        let above = |key: &str, bar: f64| test[key].as_f64().is_some_and(|v| v > bar);
        above("speed_over_drift", self.speed) && above("steering_gain_mm", self.gain_mm)
    }
}

/// The scores that came with this program, newest first.
fn stored() -> &'static [Value] {
    static ROWS: OnceLock<Vec<Value>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let read = |line: &str| serde_json::from_str(line).expect("a unit test reads every line");
        SCORES.lines().map(read).collect()
    })
}

pub fn is_stored(id: &str) -> bool {
    stored().iter().any(|t| t["id"] == id)
}

/// The newest answer as text, without its tick, and for which world, state and number of tests it holds.
/// Nothing else in it changes, and it is long.
#[derive(Default)]
pub struct Kept(Mutex<Option<(String, bool, usize, Arc<str>)>>);

impl Kept {
    /// `GET /api/question/{world}`. `own`: the tests of this world, newest first. `runs`: it goes on.
    pub fn answer(&self, world: u32, origin: &Origin, tick: u64, runs: bool, own: &[Value]) -> Result<String> {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let text = match &*kept {
            Some((key, was, n, text)) if (key, *was, *n) == (&origin.key, runs, own.len()) => text.clone(),
            _ => {
                let text: Arc<str> = answer(world, origin, runs, own)?.to_string().into();
                *kept = Some((origin.key.clone(), runs, own.len(), text.clone()));
                text
            }
        };
        drop(kept);
        Ok(format!("{{\"tick\":{tick},{}", &text[1..]))
    }
}

fn answer(world: u32, origin: &Origin, runs: bool, own: &[Value]) -> Result<Value> {
    let bars = Bars::read()?;
    let known = |t: &Value, key: Option<&str>| {
        let mut t = t.clone();
        t["reached_both"] = bars.passed(&t).into();
        t["counts_now"] = t["not_counted"].is_null().into();
        t["this_world"] = key.is_some().into();
        if let Some(key) = key {
            t["world_key"] = key.into();
        }
        t
    };
    let mut tests: Vec<Value> = own.iter().map(|t| known(t, Some(&origin.key))).collect();
    tests.extend(stored().iter().map(|t| known(t, None)));
    tests.sort_by_key(|t| {
        let number = |key: &str| t[key].as_u64().unwrap_or(0);
        (std::cmp::Reverse(number("tick")), number("seed"), t["id"].to_string())
    });

    let is = |t: &Value, key: &str| t[key] == true;
    let counted: Vec<&Value> =
        tests.iter().filter(|t| is(t, "counts_now") && t["repeat_of"].is_null()).collect();
    let seeds = |some: &mut dyn Iterator<Item = &&Value>| -> usize {
        some.filter_map(|t| t["seed"].as_u64()).collect::<BTreeSet<_>>().len()
    };
    let speed = |t: &Value| t["speed_over_drift"].as_f64();
    let fastest = counted
        .iter()
        .filter(|t| speed(t).is_some())
        .max_by(|a, b| speed(a).partial_cmp(&speed(b)).unwrap_or(std::cmp::Ordering::Equal));
    // The same seed under other physics is another world. A side test or a variant of today's engine is not
    // an earlier world.
    let gone = |t: &&Value| t["engine_format"] != history::FORMAT;
    let earlier = tests.iter().filter(|t| is(t, "reached_both") && !is(t, "counts_now")).filter(gone);
    let earlier: BTreeSet<_> =
        earlier.map(|t| (t["seed"].to_string(), t["profile"].to_string())).collect();
    let newest = own.first();
    let state = match newest {
        _ if !runs => "not_testable",
        None => "not_tested_yet",
        Some(t) if t["bodies"] == 0 => "nobody_fits",
        Some(_) => "tested",
    };
    Ok(json!({
        "world": world,
        "world_key": origin.key,
        "bars": {
            "speed_over_drift_above": bars.speed,
            "steering_gain_mm_above": bars.gain_mm,
            "drift_mm_s": DRIFT_MM_S,
            "unchanged_since": UNCHANGED_SINCE,
            "gates_blake3": about::gates_blake3(),
            "way": WAY,
            "way_changed_on": WAY_CHANGED_ON
        },
        // This server does not test its worlds by itself yet, so it cannot name a next test.
        "here": {
            "state": state,
            "newest_test": newest.map(|t| t["id"].clone()),
            "next_test_tick": null,
            "every_ticks": null
        },
        "counted": {
            "worlds": seeds(&mut counted.iter()),
            "passed": seeds(&mut counted.iter().filter(|t| is(t, "reached_both"))),
            "fastest": fastest.map(|t| t["id"].clone())
        },
        "earlier_reached_both": earlier.len(),
        "tests": tests
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_life::profile::PhysicsProfile;

    fn origin() -> Origin {
        Origin::new(0, 7, &"ab".repeat(32), 0, std::time::SystemTime::now())
    }

    #[test]
    fn every_stored_score_is_whole_and_says_where_it_is_from() {
        let mut ids = BTreeSet::new();
        let mut repeats = 0;
        let rate_now = PhysicsProfile::V21R2.switches().mutation_rate;
        for line in SCORES.lines() {
            let t: Value = serde_json::from_str(line).unwrap();
            assert!(ids.insert(t["id"].to_string()), "{line}");
            assert!(t["source"].as_str().unwrap().contains(".json"), "{line}");
            assert_eq!(t["bodies"] == 0, t["speed_over_drift"].is_null(), "{line}");
            assert_eq!(t["bodies"] == 0, t["steering_gain_mm"].is_null(), "{line}");
            // Only the present physics tested in the present way counts, and nothing else does.
            let now = t["engine_format"] == 15 && t["profile"] == PhysicsProfile::V21R2.name() && t["way"] == WAY;
            assert_eq!(t["not_counted"].is_null(), now, "{line}");
            assert!(t["engine_commit"].is_null() || t["engine_commit"].as_str().unwrap().len() == 40);
            // The mutation rate belongs to the physics, and another one is said in words.
            let rate = t["mutation_rate"].as_f64();
            if now {
                assert_eq!(rate, Some(rate_now), "{line}");
            } else if rate.is_some_and(|r| r != rate_now) {
                assert_eq!((&t["way"], &t["not_counted"]["reason"]), (&json!("variant_mutation_rate"), &json!("variant")));
                let said = format!("{} % in this world", rate.unwrap() * 100.0);
                assert!(t["not_counted"]["text"].as_str().unwrap().contains(&said), "{line}");
            }
            // A repeat names a row that is there and says the same.
            if let Some(first) = t["repeat_of"].as_str() {
                let first = stored().iter().find(|f| f["id"] == first).unwrap();
                for key in ["seed", "tick", "profile", "mutation_rate", "way", "speed_over_drift", "steering_gain_mm", "bodies"] {
                    assert_eq!(t[key], first[key], "{line}");
                }
                repeats += 1;
            }
        }
        assert!(ids.len() > 300 && repeats >= 4);
        let of = |way: &str| stored().iter().filter(|t| t["way"] == way).count();
        assert!(of("variant_mutation_rate") >= 8 && of("variant_touched_copy") >= 14);
    }

    #[test]
    fn the_answer_counts_worlds_and_not_tests() {
        let a = answer(0, &origin(), true, &[]).unwrap();
        assert_eq!(a["bars"]["speed_over_drift_above"], 3.0);
        assert_eq!((&a["bars"]["steering_gain_mm_above"], &a["bars"]["drift_mm_s"]), (&json!(0.0), &json!(5)));
        assert_eq!((&a["here"]["state"], &a["here"]["newest_test"]), (&json!("not_tested_yet"), &Value::Null));
        // Two seeds were tested under the present physics. Four older worlds reached both numbers in a
        // side test.
        assert_eq!((&a["counted"]["worlds"], &a["counted"]["passed"]), (&json!(2), &json!(0)));
        assert_eq!(a["earlier_reached_both"], 4);
        // Faster evolution of the same physics is no world of its own, and no earlier one either.
        let variant = |t: &Value| t["way"] == "variant_mutation_rate";
        assert!(a["tests"].as_array().unwrap().iter().filter(|t| variant(t)).all(|t| t["counts_now"] == false));
        let early = a["tests"].as_array().unwrap().iter().filter(|t| t["reached_both"] == true);
        assert!(early.into_iter().all(|t| t["not_counted"]["reason"] == "variant" && t["counts_now"] == false));

        // A test of this world that passes, a repeat of it that does not, and one without bodies.
        let test = |id: &str, tick: u64, gain: f64, repeat: Value| {
            json!({"id": id, "seed": 7, "tick": tick, "world_key": null, "engine_commit": null, "engine_format": 15,
                   "profile": "v21-r2", "way": WAY, "speed_over_drift": 3.4, "steering_gain_mm": gain, "directions": null,
                   "bodies": 32, "group_rule": 1, "not_counted": null, "repeat_of": repeat, "has_paths": false})
        };
        let mut faster = test("7-1", 1, 1.0, Value::Null);
        faster["not_counted"] = json!({"reason": "variant", "text": "…"});
        let a = answer(0, &origin(), true, &[faster]).unwrap();
        assert_eq!((&a["counted"]["worlds"], &a["earlier_reached_both"]), (&json!(2), &json!(4)));
        let own = [test("7-2-r", 2, -1.0, json!("7-2")), test("7-2", 2, 1.0, Value::Null)];
        let a = answer(0, &origin(), true, &own).unwrap();
        assert_eq!((&a["counted"]["worlds"], &a["counted"]["passed"]), (&json!(3), &json!(1)));
        assert_eq!((&a["counted"]["fastest"], &a["here"]["state"]), (&json!("7-2"), &json!("tested")));
        let here = a["tests"].as_array().unwrap().iter().filter(|t| t["this_world"] == true);
        assert!(here.clone().count() == 2 && here.into_iter().all(|t| t["world_key"] == a["world_key"]));
        let mut nobody = test("7-3", 3, 0.0, Value::Null);
        nobody["bodies"] = json!(0);
        nobody["speed_over_drift"] = Value::Null;
        nobody["steering_gain_mm"] = Value::Null;
        let nobody = [nobody];
        assert_eq!(answer(0, &origin(), true, &nobody).unwrap()["here"]["state"], "nobody_fits");
        assert_eq!(answer(0, &origin(), false, &nobody).unwrap()["here"]["state"], "not_testable");
        assert!(is_stored("20261224-40000-f15-own_settings") && !is_stored("7-2"));
    }

    #[test]
    fn a_kept_answer_is_the_one_that_would_be_made_now() {
        let (kept, here) = (Kept::default(), origin());
        let says = |origin: &Origin, tick, runs, own: &[Value]| -> Value {
            serde_json::from_str(&kept.answer(0, origin, tick, runs, own).unwrap()).unwrap()
        };
        let own = [json!({"id": "own", "tick": 9, "seed": 7, "bodies": 0, "not_counted": null})];
        let other = Origin::new(0, 8, &"cd".repeat(32), 0, std::time::SystemTime::now());
        for (origin, tick, runs, own) in
            [(&here, 5, true, &own[..0]), (&here, 6, true, &own[..0]), (&here, 9, true, &own), (&here, 9, false, &own), (&other, 9, false, &own)]
        {
            let mut now = answer(0, origin, runs, own).unwrap();
            now["tick"] = tick.into();
            assert_eq!(says(origin, tick, runs, own), now);
        }
    }
}
