//! Phases of a long command that survive a kill. Every phase keeps its result, and a stepped
//! one also keeps world checkpoints, in one directory under one key. The same command with the
//! same key continues; another key is refused.
//!
//! A finished world is always read back from its file, also when nothing was interrupted, so
//! what follows cannot depend on whether the run was resumed.
use crate::store::{
    ckpt_name, load_checkpoint, lock_dir, newest_valid, read_json, save_checkpoint, write_json,
    Engine, Loaded,
};
use anyhow::{ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sim_world::World;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const STATE: &str = "phases.json";
const RESULT: &str = "result.json";

/// What must be the same for two sessions, or two machines, to work on the same results.
pub type Key = Map<String, Value>;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Session {
    started_unix: u64,
    /// Up to the last save of the session.
    wall_s: f64,
    engine: Engine,
    args: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct State {
    key: Key,
    finished: bool,
    sessions: Vec<Session>,
}

struct Saved {
    dir: PathBuf,
    save_every: u64,
    started: Instant,
    state: Mutex<State>,
    _lock: File,
}

/// `Phases::unsaved()` runs everything in memory, for commands that do not resume.
pub struct Phases(Option<Saved>);

/// Names of the fields in which two keys differ, with both values.
pub fn key_difference(a: &Key, b: &Key) -> Vec<String> {
    let mut names: Vec<&String> = a.keys().chain(b.keys()).collect();
    names.sort_unstable();
    names.dedup();
    names
        .into_iter()
        .filter(|n| a.get(*n) != b.get(*n))
        .map(|n| {
            let show = |k: &Key| k.get(n).map_or("nothing".to_string(), Value::to_string);
            format!("{n}: {} against {}", show(a), show(b))
        })
        .collect()
}

impl Phases {
    pub fn unsaved() -> Self {
        Self(None)
    }

    /// Opens `dir` for `key`. `on_new` runs before anything is saved under a new key, and again
    /// if a kill came between the two. With `fresh`, or when an earlier run with another key
    /// finished, the saved phases are deleted first; an unfinished one is never deleted unasked.
    pub fn open(
        dir: &Path,
        command: &str,
        key: Key,
        save_every: u64,
        fresh: bool,
        on_new: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        ensure!(save_every > 0, "--save-every must be positive");
        let lock = lock_dir(dir, command)?;
        let path = dir.join(STATE);
        let mut saved: Option<State> = path.exists().then(|| read_json(&path)).transpose()?;
        if let Some(s) = &saved {
            // Fields bound later are not in the key of a new session.
            let mut old = s.key.clone();
            old.retain(|k, _| key.contains_key(k));
            let diff = key_difference(&old, &key);
            ensure!(
                diff.is_empty() || fresh || s.finished || s.key.is_empty(),
                "{} holds an unfinished {command} with another key, so nothing was changed. \
                 Continue it with the same command and binary, use another --out, or pass \
                 --fresh to delete it.\n  {}",
                dir.display(),
                diff.join("\n  ")
            );
            if fresh || !diff.is_empty() {
                eprintln!("[{command}] deleting the phases saved in {}", dir.display());
                saved = None;
            }
        } else {
            ensure!(
                !fs::read_dir(dir)?.any(|e| e.is_ok_and(|e| e.path().is_dir())),
                "{} holds phases but no {STATE}",
                dir.display()
            );
        }
        let mut state = match saved {
            Some(s) => {
                let what = if s.finished { "finished before, rebuilding" } else { "continuing" };
                eprintln!("[{command}] {what} from {}", dir.display());
                s
            }
            None => {
                // An empty key marks a deletion that a kill may cut short.
                write_json(&path, &json!({ "key": {}, "finished": false, "sessions": [] }))?;
                for e in fs::read_dir(dir)? {
                    let p = e?.path();
                    if p.is_dir() {
                        fs::remove_dir_all(p)?;
                    }
                }
                on_new()?;
                State { key, finished: false, sessions: Vec::new() }
            }
        };
        state.sessions.push(Session {
            started_unix: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            wall_s: 0.0,
            engine: Engine::current()?,
            args: std::env::args().collect(),
        });
        write_json(&path, &state)?;
        Ok(Self(Some(Saved {
            dir: dir.to_path_buf(),
            save_every,
            started: Instant::now(),
            state: Mutex::new(state),
            _lock: lock,
        })))
    }

    /// Adds a field that is only known once some phases have run, such as the calibrated ratio.
    pub fn bind(&self, name: &str, value: Value) -> Result<()> {
        let Some(saved) = &self.0 else { return Ok(()) };
        let old = saved.state.lock().unwrap().key.get(name).cloned();
        if let Some(old) = old {
            ensure!(old == value, "{name} was {old} in the saved phases and is {value} now");
            return Ok(());
        }
        saved.update(|s| {
            s.key.insert(name.to_string(), value);
        })
    }

    /// Seconds spent so far, from start or resume to the last save of every session.
    pub fn wall_s(&self) -> f64 {
        self.0.as_ref().map_or(0.0, |saved| {
            let state = saved.state.lock().unwrap();
            let done = state.sessions.len().saturating_sub(1);
            state.sessions[..done].iter().map(|s| s.wall_s).sum::<f64>()
                + saved.started.elapsed().as_secs_f64()
        })
    }

    /// Key and sessions, for a record beside the report.
    pub fn record(&self) -> Result<Value> {
        let saved = self.0.as_ref().context("phases are not saved")?;
        Ok(saved.update(|s| json!({ "key": s.key, "sessions": s.sessions }))?)
    }

    /// Marks the whole command as done. Its phases stay, so running it again rebuilds the report.
    pub fn finish(&self) -> Result<()> {
        if let Some(saved) = &self.0 {
            saved.update(|s| s.finished = true)?;
        }
        Ok(())
    }

    /// Result an earlier session saved for this phase, if it finished.
    pub fn saved_result<R: DeserializeOwned>(&self, phase: &str) -> Result<Option<R>> {
        let path = self.0.as_ref().map(|s| s.dir.join(phase).join(RESULT));
        path.filter(|p| p.exists()).map(|p| read_json(&p)).transpose()
    }

    /// Result of `run`, or the one saved by an earlier session. Worlds saved by the phase and the
    /// phases inside it are deleted once its result exists.
    pub fn result<R: Serialize + DeserializeOwned>(
        &self,
        phase: &str,
        run: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        let Some(saved) = &self.0 else { return run() };
        let dir = saved.dir.join(phase);
        let path = dir.join(RESULT);
        if !path.exists() {
            let r = run()?;
            fs::create_dir_all(&dir)?;
            write_json(&path, &r)?;
            saved.update(|_| ())?;
        }
        for e in fs::read_dir(&dir)? {
            let p = e?.path();
            if p.is_dir() {
                fs::remove_dir_all(p)?;
            } else if p != path {
                fs::remove_file(p)?;
            }
        }
        read_json(&path)
    }

    /// Steps a world until `done`, together with the state `S` its result is made from. Both are
    /// saved every `save_every` ticks and at the end; a restart continues from the newest pair.
    pub fn step<S: Serialize + DeserializeOwned>(
        &self,
        phase: &str,
        start: impl FnOnce() -> Result<(World, S)>,
        done: impl Fn(&World, &S) -> bool,
        mut tick: impl FnMut(&mut World, &mut S) -> Result<()>,
    ) -> Result<(World, S)> {
        let Some(saved) = &self.0 else {
            let (mut w, mut s) = start()?;
            while !done(&w, &s) {
                tick(&mut w, &mut s)?;
            }
            return Ok((w, s));
        };
        let dir = saved.dir.join(phase);
        fs::create_dir_all(&dir)?;
        let found = newest_valid(&dir, |c| read_extra::<S>(c).map(|_| ()))
            .with_context(|| format!("phase {phase}; delete its directory to repeat it"))?;
        let (mut w, mut s, mut step_s) = match found {
            Some(c) => {
                let step_s = c.note.as_ref().map_or(0.0, |n| n.step_s);
                let (w, s) = restore::<S>(c)?;
                if done(&w, &s) {
                    return Ok((w, s));
                }
                eprintln!("[phases] {phase} continues at tick {}", w.tick);
                (w, s, step_s)
            }
            None => {
                let (w, s) = start()?;
                (w, s, 0.0)
            }
        };
        let mut saved_at = w.tick;
        loop {
            let end = done(&w, &s);
            if end || (w.tick % saved.save_every == 0 && w.tick != saved_at) {
                let extra = serde_json::to_value(Extra {
                    state: &s,
                    patho_host_updates_run: w.patho_host_updates_run,
                    patho_field_updates_run: w.patho_field_updates_run,
                })?;
                save_checkpoint(&dir, &w, (step_s, self.wall_s()), extra, |_| false)?;
                saved.update(|_| ())?;
                saved_at = w.tick;
            }
            if end {
                break;
            }
            let t0 = Instant::now();
            tick(&mut w, &mut s)?;
            step_s += t0.elapsed().as_secs_f64();
        }
        restore(load_checkpoint(&dir.join(ckpt_name(w.tick)))?)
    }
}

/// Saved in the note of a checkpoint: the state of the phase and the two counters that reports
/// use but the world format does not hold.
#[derive(Serialize, Deserialize)]
struct Extra<S> {
    state: S,
    patho_host_updates_run: u64,
    patho_field_updates_run: u64,
}

fn read_extra<S: DeserializeOwned>(c: &Loaded) -> Result<Extra<S>> {
    let note = c.note.as_ref().context("its note is missing")?;
    Ok(Extra::<S>::deserialize(&note.extra)?)
}

fn restore<S: DeserializeOwned>(c: Loaded) -> Result<(World, S)> {
    let extra = read_extra::<S>(&c)?;
    let mut w = c.world;
    w.patho_host_updates_run = extra.patho_host_updates_run;
    w.patho_field_updates_run = extra.patho_field_updates_run;
    Ok((w, extra.state))
}

impl Saved {
    /// Changes the state and writes it, with the time of this session up to now.
    fn update<T>(&self, change: impl FnOnce(&mut State) -> T) -> Result<T> {
        let mut state = self.state.lock().unwrap();
        let out = change(&mut state);
        if let Some(s) = state.sessions.last_mut() {
            s.wall_s = self.started.elapsed().as_secs_f64();
        }
        write_json(&self.dir.join(STATE), &*state)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::TempDir;
    use crate::{
        evolution, merge_replicates, replicates, terrestrial, EvolutionArgs, EvolutionTicks,
        PairList, ReplicateTicks, ReplicatesArgs,
    };
    use sim_life::PhysicsProfile;
    use std::process::{Child, Command, Stdio};
    use std::time::Duration;

    /// Selects the command a child process runs. Set only by `spawn`.
    const CHILD: &str = "GENESIS_KILL_TEST_COMMAND";
    const CHILD_OUT: &str = "GENESIS_KILL_TEST_OUT";

    /// A gate run short enough to repeat. These counts are in the key, so nothing it saves can
    /// be taken for a run with the frozen ones.
    const SHORT: EvolutionTicks = EvolutionTicks {
        calibration: 2_048,
        canonical: 3_000,
        twin: 256,
        viral: 1_600,
        cataclysm: 3_100,
        impact_checkpoint: 257,
        lip_checkpoint: 1_300,
        snowball: 1_500,
        land_wait_day: 300,
        land: 1_100,
    };
    const SHORT_PAIRS: ReplicateTicks = ReplicateTicks { spinup: 700, run: 900 };

    fn evolution_args() -> EvolutionArgs {
        EvolutionArgs {
            profile: PhysicsProfile::V21R2,
            save_every: 512,
            threads: Some(1),
            fresh: false,
        }
    }

    fn pairs_args(pairs: Option<&str>) -> ReplicatesArgs {
        ReplicatesArgs {
            profile: PhysicsProfile::V21R2,
            photon_ratio: Some(4.0),
            pairs: pairs.map(|p| p.parse::<PairList>().unwrap()),
            save_every: 256,
            threads: 1,
            fresh: false,
        }
    }

    /// Runs one command in a process of its own so that the tests can kill it. Does nothing in
    /// a normal test run.
    #[test]
    fn child_process_of_the_kill_tests() {
        let Ok(command) = std::env::var(CHILD) else { return };
        let out = PathBuf::from(std::env::var(CHILD_OUT).unwrap());
        match command.as_str() {
            "evolution" => evolution(&out, &evolution_args(), &SHORT).unwrap(),
            "replicates" => replicates(&out, &pairs_args(None), &SHORT_PAIRS).unwrap(),
            "land" => land(&out).unwrap(),
            other => panic!("unknown command {other}"),
        }
    }

    /// Rivers run for the first time at tick 133,120.
    const DRY_TICK: u64 = 131_500;

    /// The terrestrial fork of the world saved in `out`.
    fn land(out: &Path) -> Result<()> {
        let w = load_checkpoint(&out.join(ckpt_name(DRY_TICK)))?.world;
        let ticks = EvolutionTicks { land_wait_day: 400, land: 2_000, ..SHORT };
        let phases = Phases::open(&out.join("land_phases"), "land", key("a"), 256, false, || Ok(()))?;
        fs::create_dir_all(out.join("qa"))?;
        let (entry, report) =
            phases.result("terrestrial", || terrestrial(&w, &out.join("qa"), &ticks, &phases))?;
        write_json(&out.join("land_fixture.json"), &report)?;
        write_json(&out.join("land_entry.json"), &entry)?;
        phases.finish()
    }

    fn spawn(command: &str, out: &Path) -> Child {
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "phases::tests::child_process_of_the_kill_tests", "--nocapture"])
            .env(CHILD, command)
            .env(CHILD_OUT, out)
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap()
    }

    fn sessions(dir: &Path) -> usize {
        let path = dir.join(STATE);
        path.exists().then(|| read_json::<State>(&path).unwrap().sessions.len()).unwrap_or(0)
    }

    /// Runs the command once undisturbed and once with SIGKILL at many different moments, and
    /// returns how often the second one was killed.
    fn run_whole_and_killed(command: &str, phases: &str, whole: &Path, cut: &Path) -> usize {
        let t0 = Instant::now();
        assert!(spawn(command, whole).wait().unwrap().success());
        let total = t0.elapsed();
        let mut kills = 0;
        // Shares of the undisturbed time; together they reach well past its end.
        for share in [0.03, 0.11, 0.07, 0.17, 0.13, 0.05, 0.19, 0.11, 0.23, 0.09, 0.15, 0.21, 0.12] {
            let mut child = spawn(command, cut);
            std::thread::sleep(total.mul_f64(share).max(Duration::from_millis(150)));
            if child.try_wait().unwrap().is_some_and(|s| s.success()) {
                break;
            }
            child.kill().unwrap();
            assert!(!child.wait().unwrap().success());
            kills += 1;
            eprintln!("[kill test] {command}: kill {kills}, {} sessions", sessions(&cut.join(phases)));
        }
        assert!(spawn(command, cut).wait().unwrap().success());
        assert!(kills >= 5, "only {kills} kills");
        kills
    }

    fn same_file(a: &Path, b: &Path, name: &str) {
        let (x, y) = (fs::read(a.join(name)).unwrap(), fs::read(b.join(name)).unwrap());
        assert!(x == y, "{name} differs");
    }

    /// The report as written, without the line of its wall time.
    fn report(dir: &Path) -> Vec<String> {
        let text = fs::read_to_string(dir.join("evolution_proof.json")).unwrap();
        let lines: Vec<String> = text.lines().map(str::to_string).collect();
        let kept: Vec<String> =
            lines.iter().filter(|l| !l.contains("\"wall_seconds\"")).cloned().collect();
        assert_eq!(kept.len() + 1, lines.len());
        kept
    }

    #[test]
    fn killed_gate_run_gives_the_report_of_an_uninterrupted_one() {
        let (one, two) = (TempDir::new("gate_whole"), TempDir::new("gate_killed"));
        run_whole_and_killed("evolution", "evolution_phases", &one.0, &two.0);
        let compare = || {
            assert_eq!(report(&one.0), report(&two.0));
            for name in ["calibration.json", "viral_2c.json", "land_fixture.json"] {
                same_file(&one.0, &two.0, name);
            }
            let list = |d: &Path| {
                let names = fs::read_dir(d.join("qa_checkpoints")).unwrap();
                let mut names: Vec<_> = names.map(|e| e.unwrap().file_name()).collect();
                names.retain(|n| !n.to_string_lossy().starts_with('.'));
                names.sort();
                names
            };
            assert_eq!(list(&one.0), list(&two.0));
            for name in list(&one.0) {
                let name = format!("qa_checkpoints/{}", name.to_string_lossy());
                same_file(&one.0, &two.0, &name);
            }
            let history = |d: &Path| {
                let db = world_server::history::History::reader(&d.join("canonical.sqlite"));
                let db = db.unwrap();
                assert_eq!(db.head(0).unwrap(), SHORT.canonical);
                db.content_blake3().unwrap()
            };
            assert_eq!(history(&one.0), history(&two.0));
            let record: Value = read_json(&two.0.join("evolution_run.json")).unwrap();
            assert_eq!(record["canonical_history_blake3"], json!(history(&one.0)));
        };
        compare();
        // Every phase that writes a gate checkpoint was there to be interrupted.
        let index: Vec<Value> = read_json(&one.0.join("qa_checkpoints/index.json")).unwrap();
        let names: Vec<&str> = index.iter().map(|e| e["name"].as_str().unwrap()).collect();
        for name in ["canonical-200k", "forked-twin", "viral-2c", "bolide-impact", "lip-eruption"] {
            assert!(names.contains(&name), "{name} missing from {names:?}");
        }

        // A finished run started again only rebuilds its report.
        let before = sessions(&two.0.join("evolution_phases"));
        evolution(&two.0, &evolution_args(), &SHORT).unwrap();
        assert_eq!(sessions(&two.0.join("evolution_phases")), before + 1);
        compare();
    }

    #[test]
    fn killed_land_fork_waits_for_rain_and_walks_like_an_uninterrupted_one() {
        let (one, two) = (TempDir::new("land_whole"), TempDir::new("land_killed"));
        let mut w = World::new(811).unwrap();
        // Little light keeps the population small and the way to the first rivers short.
        w.life.photon_ratio = 0.1;
        w.advance(DRY_TICK).unwrap();
        for dir in [&one.0, &two.0] {
            save_checkpoint(dir, &w, (0.0, 0.0), Value::Null, |_| false).unwrap();
        }
        run_whole_and_killed("land", "land_phases", &one.0, &two.0);
        same_file(&one.0, &two.0, "land_fixture.json");
        same_file(&one.0, &two.0, "land_entry.json");
        let report: Value = read_json(&one.0.join("land_fixture.json")).unwrap();
        assert_eq!(report["land"]["age_ticks"], json!(2_000), "{report}");
    }

    #[test]
    fn killed_pairs_and_merged_parts_equal_one_uninterrupted_run() {
        let (one, two) = (TempDir::new("pairs_whole"), TempDir::new("pairs_killed"));
        run_whole_and_killed("replicates", "replicate_phases", &one.0, &two.0);
        same_file(&one.0, &two.0, "paired_replicates.json");

        // The same pairs made in two places, one of them in two calls.
        let (a, b, joined) = (TempDir::new("part_a"), TempDir::new("part_b"), TempDir::new("joined"));
        replicates(&a.0, &pairs_args(Some("0-2")), &SHORT_PAIRS).unwrap();
        replicates(&a.0, &pairs_args(Some("9,10")), &SHORT_PAIRS).unwrap();
        replicates(&b.0, &pairs_args(Some("2-8,11")), &SHORT_PAIRS).unwrap();
        let first = a.0.join("paired_replicates.pairs_0-2.json");
        let both = a.0.join("paired_replicates.pairs_0-2,9-10.json");
        let rest = b.0.join("paired_replicates.pairs_2-8,11.json");
        let err = merge_replicates(&joined.0, &[first.clone(), rest.clone()]).unwrap_err();
        assert!(err.to_string().contains("pairs 9-10 are missing"), "{err}");
        merge_replicates(&joined.0, &[first, rest.clone(), both.clone()]).unwrap();
        same_file(&one.0, &joined.0, "paired_replicates.json");

        // Another build, profile or energy level is refused, and so is a row that differs.
        let original: Value = read_json(&rest).unwrap();
        for (field, value) in [
            ("binary_blake3", json!("other")),
            ("profile", json!("v21-base")),
            ("photon_ratio", json!(4.5)),
        ] {
            let mut other = original.clone();
            other["key"][field] = value;
            write_json(&rest, &other).unwrap();
            let err = merge_replicates(&joined.0, &[both.clone(), rest.clone()]).unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
        let mut other = original;
        other["pairs"]["2"]["lip"]["deaths"] = json!(0);
        write_json(&rest, &other).unwrap();
        let err = merge_replicates(&joined.0, &[both, rest]).unwrap_err();
        assert!(err.to_string().contains("pair 2 differs"), "{err}");
    }

    #[test]
    fn pair_lists_parse_and_print() {
        for (text, want) in [("0-3,7", "0-3,7"), ("11", "11"), ("3,1,2", "1-3"), ("0-11", "0-11")] {
            assert_eq!(text.parse::<PairList>().unwrap().to_string(), want);
        }
        for bad in ["", "12", "3-1", "a", "0-12", "1,,2"] {
            assert!(bad.parse::<PairList>().is_err(), "{bad}");
        }
    }

    fn key(profile: &str) -> Key {
        Key::from_iter([("profile".to_string(), json!(profile))])
    }

    #[test]
    fn another_key_is_refused_until_the_run_is_finished_or_deleted() {
        let dir = TempDir::new("phase_key");
        let open = |k: &str, fresh: bool| {
            let mut new = false;
            Phases::open(&dir.0, "test", key(k), 1, fresh, || {
                new = true;
                Ok(())
            })
            .map(|p| (p, new))
        };
        let refusal = |k: &str| match open(k, false) {
            Ok(_) => panic!("key {k} was accepted"),
            Err(e) => e.to_string(),
        };
        let (p, new) = open("a", false).unwrap();
        assert!(new);
        assert!(refusal("a").contains("another test is using"));
        let count = |p: &Phases, v: u64| p.result("one", || Ok(v)).unwrap();
        assert_eq!(count(&p, 1), 1);
        p.bind("photon_ratio", json!(3.5)).unwrap();
        drop(p);
        let (p, new) = open("a", false).unwrap();
        assert!(!new);
        assert_eq!(count(&p, 2), 1, "the saved result is used");
        assert!(p.bind("photon_ratio", json!(4.0)).is_err());
        p.bind("photon_ratio", json!(3.5)).unwrap();
        drop(p);
        let e = refusal("b");
        assert!(e.contains("profile: \"a\" against \"b\""), "{e}");
        // Finished: another key may start over by itself, the same one keeps the results.
        let (p, _) = open("a", false).unwrap();
        p.finish().unwrap();
        drop(p);
        let (p, new) = open("b", false).unwrap();
        assert!(new);
        assert_eq!(count(&p, 3), 3);
        drop(p);
        let (p, new) = open("b", true).unwrap();
        assert!(new);
        assert_eq!(count(&p, 4), 4);
        drop(p);
        // A deletion cut short by a kill is completed, whatever the key.
        write_json(&dir.0.join(STATE), &json!({"key": {}, "finished": false, "sessions": []}))
            .unwrap();
        let (p, new) = open("c", false).unwrap();
        assert!(new);
        assert_eq!(count(&p, 5), 5);
        drop(p);
        fs::remove_file(dir.0.join(STATE)).unwrap();
        assert!(refusal("c").contains("holds phases but no"));
    }

    #[test]
    fn a_phase_whose_worlds_are_all_damaged_stops() {
        let dir = TempDir::new("phase_damaged");
        let open = || Phases::open(&dir.0, "test", key("a"), 32, false, || Ok(())).unwrap();
        let start = || Ok((World::new(811).map_err(anyhow::Error::msg)?, 0u64));
        let run = |p: &Phases, stop: u64| {
            p.step(
                "w",
                start,
                |w, _| w.tick >= 100,
                |w, n| {
                    ensure!(w.tick < stop, "stopped");
                    *n += 1;
                    w.step().map_err(anyhow::Error::msg)
                },
            )
        };
        let p = open();
        assert!(run(&p, 80).is_err());
        let note = |t: u64| dir.0.join(format!("w/tick_{t:09}.json"));
        // The state of the phase is in the note, so without it an older pair is used.
        fs::remove_file(note(64)).unwrap();
        let (w, n) = run(&p, 1_000).unwrap();
        assert_eq!((w.tick, n), (100, 100));
        let mut direct = World::new(811).unwrap();
        direct.advance(100).unwrap();
        assert_eq!(w.hash().unwrap(), direct.hash().unwrap());
        assert_eq!(w.patho_host_updates_run, direct.patho_host_updates_run);
        assert_eq!(w.patho_field_updates_run, direct.patho_field_updates_run);
        for e in fs::read_dir(dir.0.join("w")).unwrap() {
            fs::write(e.unwrap().path(), b"damaged").unwrap();
        }
        let e = format!("{:#}", run(&p, 1_000).err().unwrap());
        assert!(e.contains("none can be used") && e.contains("phase w"), "{e}");
    }
}
