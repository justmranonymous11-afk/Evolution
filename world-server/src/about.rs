//! What this server runs, what its numbers mean and which checks cover them; and the prepared worlds.
//! Both are put together once, at the start.
use crate::{checkpoints, history, record::ENGINE_COMMIT};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use sim_life::profile::PhysicsProfile;
use sim_world::World;
use std::path::Path;

/// One entry for every number that opens a method sheet; the keys are those of `FIGURE_KEYS` in
/// web-client/src/net/contract.ts.
const FIGURES: &str = include_str!("figures.json");
const REPORT: &str = include_str!("../../verification/report/subsystems.json");
/// The bars and thresholds as they were when this program was built.
pub const GATES: &str = include_str!("../../verification/gates.toml");
/// Longest part of the evidence of a check that is repeated.
const EVIDENCE: usize = 120;

pub fn gates_blake3() -> String {
    blake3::hash(GATES.as_bytes()).to_hex().to_string()
}

/// The name of the physics settings a world runs with.
pub fn physics(w: &World) -> &'static str {
    w.matching_physics_profile().map_or("own settings", PhysicsProfile::name)
}

/// The answer of `/api/about`. `main`: world 0, whose scales are shown.
pub fn about(main: &World) -> Result<Value> {
    let program = std::env::current_exe().and_then(std::fs::read);
    let f = &main.frame;
    let scale = |key: &str, label: &str, value: f64, unit: &str, meaning: &str| {
        // Whole numbers without a point, as in the other answers.
        let value = match value.fract() == 0.0 {
            true => json!(value as i64),
            false => json!(value),
        };
        json!({"key": key, "label": label, "value": value, "unit": unit, "meaning": meaning})
    };
    let from_people = "Set by the computer, not by the planet.";
    Ok(json!({
        "engine_commit": (!ENGINE_COMMIT.is_empty()).then_some(ENGINE_COMMIT),
        // Where nobody could look, the sources are not known to be those of the commit.
        "engine_changed": env!("GENESIS_BUILD_DIRTY") != "false",
        "program_blake3": program.ok().map(|p| blake3::hash(&p).to_hex().to_string()),
        "engine_format": history::FORMAT,
        "physics": physics(main),
        "wire_version": protocol::wire::GNS3_VERSION,
        "checks": checks()?,
        "scales": [
            scale("radius_m", "Planet radius", f.radius_m, "m", "Earth's is 6,371 km. The planet is small on purpose."),
            scale("adult_m", "Length of a grown body", f.adult_m, "m", "Bodies have their real size."),
            scale("ocean_depth_m", "Depth of the sea", f.ocean_depth_m, "m", "Kept between 50 and 200 body lengths."),
            scale("relief_m", "Height of the land", f.relief_m, "m", "Mountains are low because the planet is small."),
            scale("gravity_ms2", "Gravity", f.gravity_ms2, "m/s2", "As on Earth."),
            scale("day_ticks", "Length of a day", protocol::DAY as f64, "ticks", "512 seconds of the world. A year has 32 days.")
        ],
        "limits": [
            scale("living", "Bodies awake at once", protocol::FREE_CAP as f64, "bodies", from_people),
            scale("dormant", "Dormant bodies at once", protocol::SPORE_CAP as f64, "bodies", from_people),
            scale("strata", "Layers kept for one place", protocol::STRATA_CAP as f64, "layers", "When there are more, two old neighbours are joined.")
        ],
        "figures": serde_json::from_str::<Value>(FIGURES).context("figures.json")?
    }))
}

/// How the checks of the last report stand, those that failed first.
fn checks() -> Result<Value> {
    let report: Value = serde_json::from_str(REPORT).context("subsystems.json")?;
    let mut items = vec![];
    for c in report["checks"].as_array().context("no checks")? {
        let standing = match c["status"].as_str() {
            Some("pass") => "pass",
            Some("fail") => "fail",
            _ => "open",
        };
        let evidence: String = c["evidence"]
            .as_str()
            .unwrap_or("")
            .chars()
            .take(EVIDENCE)
            .collect();
        items.push(json!({"gate": c["gate"], "name": c["requirement"], "standing": standing, "evidence": evidence}));
    }
    let of = |s: &str| items.iter().filter(|c| c["standing"] == s).count();
    let (passed, failed, open) = (of("pass"), of("fail"), of("open"));
    items.sort_by_key(|c| match c["standing"].as_str() {
        Some("fail") => 0,
        Some("open") => 1,
        _ => 2,
    });
    Ok(json!({
        "passed": passed,
        "failed": failed,
        "open": open,
        "gates_blake3": report["gates_blake3"],
        // The report does not say it yet.
        "engine_commit": report.get("engine_commit"),
        "items": items
    }))
}

/// Name, label and first sentence of the prepared worlds that the interface knows.
const PREPARED: [(&str, &str, &str); 7] = [
    ("canonical-200k", "Main world at tick 200,000", "This is a prepared world. It is an older main world, stopped at tick 200,000."),
    ("forked-twin", "Untouched twin", "This is a prepared world. It is a copy in which nothing was changed."),
    ("viral-2c", "Viruses", "This is a prepared world. People released a virus here at tick 200,000 to see what follows."),
    ("bolide-impact", "Impact", "This is a prepared world. People let a rock fall here at tick 200,001 to see what follows."),
    ("lip-eruption", "Eruption", "This is a prepared world. People started an eruption here at tick 200,001 to see what follows."),
    ("snowball-glacier", "Frozen", "This is a prepared world. People made its sun weaker to see what follows."),
    ("terrestrial-rain-river", "Walker", "This body did not evolve. People built it to test walking on land."),
];

/// The prepared worlds of a folder and what is missing.
pub fn prepared(dir: &Path) -> Result<Vec<Value>> {
    let stored = checkpoints::list(dir)?;
    let item = |name: &str, label: &str, sentence: &str| {
        let entry = stored.iter().find(|e| e.name == name);
        let format = entry.map(|e| history::format_of(&dir.join(&e.file)));
        let (state, missing) = match format {
            None | Some(Err(_)) => ("missing", Some("There is no stored file of this world. It must be made first.")),
            Some(Ok(f)) if history::opens(f) => ("ready", None),
            Some(Ok(_)) => ("old_format", Some("The stored file has an old format. It must be made again with today's physics.")),
        };
        json!({
            "name": name,
            "label": label,
            "sentence": sentence,
            "state": state,
            "missing": missing,
            "seed": entry.map(|e| e.seed),
            "tick": entry.map(|e| e.tick),
            "certified": entry.is_some_and(|e| e.certified)
        })
    };
    let known = PREPARED.iter().map(|&(name, label, sentence)| item(name, label, sentence));
    let others = stored.iter().filter(|e| PREPARED.iter().all(|p| p.0 != e.name));
    let others = others.map(|e| item(&e.name, &e.name, "This is a prepared world."));
    Ok(known.chain(others).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeSet, fs};

    fn repository() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
    }

    #[test]
    fn every_figure_of_the_contract_says_where_it_comes_from() {
        let contract = fs::read_to_string(repository().join("web-client/src/net/contract.ts")).unwrap();
        let list = contract.split("FIGURE_KEYS = [").nth(1).unwrap().split(']').next().unwrap();
        let wanted: BTreeSet<&str> = list.split('\'').skip(1).step_by(2).collect();
        assert!(wanted.len() > 40);
        let answer = about(&World::new(812).unwrap()).unwrap();
        let keys = |list: &str, key: &str| -> BTreeSet<String> {
            let list = answer[list].as_array().unwrap();
            list.iter().map(|x| x[key].as_str().unwrap().to_string()).collect()
        };
        let figures = answer["figures"].as_array().unwrap();
        let named: Vec<&str> = figures.iter().map(|f| f["key"].as_str().unwrap()).collect();
        assert_eq!(named.len(), wanted.len());
        assert_eq!(named.iter().copied().collect::<BTreeSet<_>>(), wanted);
        let checks: BTreeSet<&str> =
            answer["checks"]["items"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
        let main = fs::read_to_string(repository().join("world-server/src/main.rs")).unwrap();
        for f in figures {
            let key = f["key"].as_str().unwrap();
            // The named function is still in the named file.
            let (file, function) = (&f["computed"]["file"], f["computed"]["function"].as_str().unwrap());
            let source = fs::read_to_string(repository().join(file.as_str().unwrap())).unwrap();
            let name = function.rsplit("::").next().unwrap();
            let there = [format!("fn {name}("), format!("fn {name}<"), format!("const {name} ="), format!("function {name}(")];
            assert!(there.iter().any(|t| source.contains(t.as_str())), "{key}: {function} is not in {file}");
            assert!(f["check"].is_null() || checks.contains(f["check"].as_str().unwrap()), "{key}: check");
            for (list, own) in [("limits", "limits"), ("scales", "scales")] {
                let own: Vec<&str> = f[own].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect();
                assert!(own.iter().all(|k| keys(list, "key").contains(*k)), "{key}: {list}");
            }
            // Its raw answer has an address here.
            let source = f["source"].as_str().unwrap().split('?').next().unwrap();
            assert!(main.contains(&format!("\"{source}\"")) || source.starts_with("/api/plans"), "{key}: {source}");
            for text in ["label", "unit", "counted", "not"] {
                assert!(!f[text].as_str().unwrap().is_empty(), "{key}: {text}");
            }
        }
        assert!(answer.to_string().len() < 80_000);
    }

    #[test]
    fn failed_checks_come_first_and_the_counts_fit() {
        let c = checks().unwrap();
        let items = c["items"].as_array().unwrap();
        let failed = c["failed"].as_u64().unwrap() as usize;
        assert!(items[..failed].iter().all(|i| i["standing"] == "fail"));
        assert!(items[failed..].iter().all(|i| i["standing"] != "fail"));
        let sum = failed as u64 + c["passed"].as_u64().unwrap() + c["open"].as_u64().unwrap();
        assert_eq!(items.len() as u64, sum);
        assert_eq!(c["gates_blake3"], gates_blake3(), "the report is about other gates");
    }

    #[test]
    fn worlds_say_which_physics_they_run() {
        let mut w = World::new(812).unwrap();
        assert_eq!(physics(&w), sim_life::profile::PRODUCTION_PROFILE.name());
        w.apply_physics_profile(PhysicsProfile::V21R2).unwrap();
        assert_eq!(physics(&w), "v21-r2");
        w.life.mutation_rate *= 2.0;
        assert_eq!(physics(&w), "own settings");
    }

    #[test]
    fn the_stored_worlds_of_the_repository_have_an_old_format() {
        let all = prepared(&repository().join("artifacts/qa_checkpoints")).unwrap();
        assert_eq!(all.len(), 7);
        assert!(all.iter().all(|p| p["state"] == "old_format" && p["tick"].is_u64()));
        let none = prepared(Path::new("/nowhere")).unwrap();
        assert!(none.iter().all(|p| p["state"] == "missing" && p["tick"].is_null()));
    }
}
