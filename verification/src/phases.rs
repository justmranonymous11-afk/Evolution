//! Phases of a long command that survive a kill. Every phase keeps its result, and a stepped
//! one also keeps world checkpoints, in one directory under one key. The same command with the
//! same key continues; another key is refused.
//!
//! A finished world is always read back from its file, also when nothing was interrupted, so
//! what follows cannot depend on whether the run was resumed.
use crate::store::{
    ckpt_name, load_checkpoint, lock_dir, newest_valid, read_json, save_checkpoint, sync_dir,
    write_json, Engine, Loaded,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sim_world::World;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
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
    /// Results and world checkpoints saved so far, over all sessions.
    #[serde(default)]
    saves: u64,
    sessions: Vec<Session>,
}

struct Saved {
    dir: PathBuf,
    save_every: u64,
    started: Instant,
    state: Mutex<State>,
    /// First failure of this session.
    failed: OnceLock<String>,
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

/// Refuses to replace `result` when the phases it was made from are not saved in `dir`.
pub fn refuse_orphan(dir: &Path, result: &Path, fresh: bool) -> Result<()> {
    ensure!(
        fresh || !result.exists() || dir.join(STATE).exists(),
        "{} is there but its phases are not in {}, so nothing was changed. Use another --out, \
         or pass --fresh to replace it.",
        result.display(),
        dir.display()
    );
    Ok(())
}

/// Deletes the result files of an earlier run, in the order given, so that a directory never
/// holds files of two runs.
pub fn remove_results<'a>(out: &Path, names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    for name in names {
        let path = out.join(name);
        if path.exists() {
            eprintln!("[phases] deleting {}", path.display());
            fs::remove_file(&path)?;
            sync_dir(path.parent().context("path without parent")?)?;
        }
    }
    Ok(())
}

impl Phases {
    pub fn unsaved() -> Self {
        Self(None)
    }

    /// Opens `dir` for `key`. `on_new` runs before anything is saved under a new key, and again
    /// if a kill came between the two; it deletes the results of the run before. Only `fresh`
    /// gives up saved phases for another key, whether that run finished or not.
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
            let (what, go_on) = if s.finished {
                ("a finished", "Use")
            } else {
                ("an unfinished", "Continue it with the same command and binary, use")
            };
            ensure!(
                diff.is_empty() || fresh || s.key.is_empty(),
                "{} holds {what} {command} with another key, so nothing was changed. \
                 {go_on} another --out, or pass --fresh to delete it and its results.\n  {}",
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
                State { key, finished: false, saves: 0, sessions: Vec::new() }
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
            failed: OnceLock::new(),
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

    /// Runs part of the command. If it fails, the error is printed at once and the phases that
    /// step beside it stop, instead of running to their ends first.
    pub fn watch<R>(&self, phase: &str, run: impl FnOnce() -> Result<R>) -> Result<R> {
        run().inspect_err(|e| {
            let Some(saved) = &self.0 else { return };
            if saved.failed.set(format!("{phase} failed: {e:#}")).is_ok() {
                eprintln!("[phases] {phase} failed, stopping the others: {e:#}");
            }
        })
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
            let r = self.watch(phase, run)?;
            fs::create_dir_all(&dir)?;
            write_json(&path, &r)?;
            saved.update(|s| s.saves += 1)?;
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
                saved.update(|s| s.saves += 1)?;
                saved_at = w.tick;
            }
            if end {
                break;
            }
            if let Some(why) = saved.failed.get() {
                bail!("phase {phase} stopped at tick {} because {why}", w.tick);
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
        evolution, merge_replicates, physics_json, replicates, terrestrial, EvolutionArgs,
        EvolutionTicks, PairList, ReplicateTicks, ReplicatesArgs, REPLICATES,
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

    /// A gate run that replaces a finished one of another profile.
    fn other_profile(fresh: bool) -> EvolutionArgs {
        EvolutionArgs { profile: PhysicsProfile::V21Base, fresh, ..evolution_args() }
    }

    /// Runs one command in a process of its own so that the tests can kill it. Does nothing in
    /// a normal test run.
    #[test]
    fn child_process_of_the_kill_tests() {
        let Ok(command) = std::env::var(CHILD) else { return };
        let out = PathBuf::from(std::env::var(CHILD_OUT).unwrap());
        match command.as_str() {
            "evolution" => evolution(&out, &evolution_args(), &SHORT).unwrap(),
            "replace" => evolution(&out, &other_profile(true), &SHORT).unwrap(),
            "continue" => evolution(&out, &other_profile(false), &SHORT).unwrap(),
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

    fn state(phases: &Path) -> Option<State> {
        let path = phases.join(STATE);
        path.exists().then(|| read_json(&path).unwrap())
    }

    /// Sends SIGKILL to `child` once `ready`. False when it finished first.
    fn kill_when(mut child: Child, ready: impl Fn() -> bool, delay_ms: u64) -> bool {
        while child.try_wait().unwrap().is_none() && !ready() {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(delay_ms));
        // Without effect on a child that has ended.
        child.kill().unwrap();
        let status = child.wait().unwrap();
        // A failed test exits with 101; a killed process has no code, or 1 on Windows.
        assert!(status.code() != Some(101), "the child failed");
        !status.success()
    }

    /// Runs the command once undisturbed and once with SIGKILL at many different moments.
    /// `prepare` fills an empty directory. The moments are counted in saves, not in seconds, so
    /// they do not depend on the speed of the machine.
    fn run_whole_and_killed(
        command: &str,
        phases: &str,
        prepare: impl Fn(&Path),
        whole: &Path,
        cut: &Path,
    ) {
        const KILLS: u64 = 12;
        prepare(whole);
        assert!(spawn(command, whole).wait().unwrap().success());
        let total = state(&whole.join(phases)).unwrap().saves;
        assert!(total > KILLS, "only {total} saves");
        // A child finishes too early only if this process gets no time for much of the run.
        for _ in 0..3 {
            fs::remove_dir_all(cut).unwrap();
            fs::create_dir_all(cut).unwrap();
            prepare(cut);
            let progress = || state(&cut.join(phases)).map_or(0, |s| s.saves);
            let mut kills = 0;
            for (i, delay_ms) in (1..=KILLS).zip([0, 40, 10, 150, 25, 80].into_iter().cycle()) {
                let ready = || progress() >= total * i / (KILLS + 1);
                if !kill_when(spawn(command, cut), ready, delay_ms) {
                    break;
                }
                kills += 1;
                let done = progress();
                eprintln!("[kill test] {command}: kill {kills} after {done} of {total} saves");
            }
            assert!(spawn(command, cut).wait().unwrap().success());
            if kills >= 5 {
                return;
            }
        }
        panic!("{command} was never killed often enough");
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
        run_whole_and_killed("evolution", "evolution_phases", |_| (), &one.0, &two.0);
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
        let sessions = || state(&two.0.join("evolution_phases")).unwrap().sessions.len();
        let before = sessions();
        evolution(&two.0, &evolution_args(), &SHORT).unwrap();
        assert_eq!(sessions(), before + 1);
        compare();

        finished_run_is_replaced_whole_or_not_at_all(&two.0);
    }

    /// Digests of all files in `dir` and below.
    fn files(dir: &Path) -> Vec<(PathBuf, blake3::Hash)> {
        let mut out = Vec::new();
        for e in fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                out.extend(files(&p));
            } else {
                let digest = blake3::hash(&fs::read(&p).unwrap());
                out.push((p, digest));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// `out` holds a finished gate run. One of another profile is refused, and with `--fresh`
    /// no file of the first is left beside those of the second, also when that one is killed.
    fn finished_run_is_replaced_whole_or_not_at_all(out: &Path) {
        let before = files(out);
        let err = evolution(out, &other_profile(false), &SHORT).unwrap_err().to_string();
        assert!(err.contains("a finished evolution with another key"), "{err}");
        assert!(err.contains("profile: \"v21-r2\" against \"v21-base\""), "{err}");
        assert_eq!(files(out), before);

        // Killed early in the canonical world, whose database is then lost.
        let phases = out.join("evolution_phases");
        let canonical = phases.join("canonical");
        let started = || {
            state(&phases).is_some_and(|s| s.key.get("profile") == Some(&json!("v21-base")))
                && canonical.join(ckpt_name(512)).exists()
        };
        assert!(kill_when(spawn("replace", out), started, 0));
        fs::remove_file(out.join("canonical.sqlite")).unwrap();
        let err = format!("{:#}", evolution(out, &other_profile(false), &SHORT).unwrap_err());
        assert!(err.contains("canonical.sqlite is empty"), "{err}");
        let end = phases.join("control").join(ckpt_name(SHORT.canonical));
        assert!(!end.exists(), "the control ran to its end first");
        for e in fs::read_dir(out).unwrap() {
            let name = e.unwrap().file_name().into_string().unwrap();
            let new = ["calibration.json", "evolution_phases", "qa_checkpoints"];
            assert!(
                new.contains(&name.as_str()) || name.starts_with("canonical.sqlite"),
                "{name} is from the run before"
            );
        }
        assert_eq!(fs::read_dir(out.join("qa_checkpoints")).unwrap().count(), 0);

        // The canonical world starts again; killed after the viral twins.
        fs::remove_dir_all(&canonical).unwrap();
        let viral = || out.join("viral_2c.json").exists();
        assert!(kill_when(spawn("continue", out), viral, 0));
        for name in ["calibration.json", "viral_2c.json"] {
            let v: Value = read_json(&out.join(name)).unwrap();
            assert_eq!(v["physics"]["profile"], json!("v21-base"), "{name}");
        }
        for name in ["evolution_proof.json", "evolution_run.json", "land_fixture.json"] {
            assert!(!out.join(name).exists(), "{name} is from the run before");
        }
        assert!(!out.join("qa_checkpoints/index.json").exists());
        for e in fs::read_dir(out.join("qa_checkpoints")).unwrap() {
            let bytes = fs::read(e.unwrap().path()).unwrap();
            let w = world_server::history::unpack(&bytes).unwrap();
            assert_eq!(physics_json(&w)["profile"], json!("v21-base"));
        }

        // A database without the phases that made it is not deleted unasked either.
        fs::remove_dir_all(&phases).unwrap();
        let err = evolution(out, &other_profile(false), &SHORT).unwrap_err().to_string();
        assert!(err.contains("its phases are not in"), "{err}");
        assert!(out.join("canonical.sqlite").exists() && viral());
    }

    #[test]
    fn killed_land_fork_waits_for_rain_and_walks_like_an_uninterrupted_one() {
        let (one, two) = (TempDir::new("land_whole"), TempDir::new("land_killed"));
        let mut w = World::new(811).unwrap();
        // Little light keeps the population small and the way to the first rivers short.
        w.life.photon_ratio = 0.1;
        w.advance(DRY_TICK).unwrap();
        let prepare = |dir: &Path| {
            save_checkpoint(dir, &w, (0.0, 0.0), Value::Null, |_| false).unwrap();
        };
        run_whole_and_killed("land", "land_phases", prepare, &one.0, &two.0);
        same_file(&one.0, &two.0, "land_fixture.json");
        same_file(&one.0, &two.0, "land_entry.json");
        let report: Value = read_json(&one.0.join("land_fixture.json")).unwrap();
        assert_eq!(report["land"]["age_ticks"], json!(2_000), "{report}");
    }

    #[test]
    fn killed_pairs_and_merged_parts_equal_one_uninterrupted_run() {
        let (one, two) = (TempDir::new("pairs_whole"), TempDir::new("pairs_killed"));
        run_whole_and_killed("replicates", "replicate_phases", |_| (), &one.0, &two.0);
        same_file(&one.0, &two.0, "paired_replicates.json");

        // The same pairs made in two places, one of them in two calls.
        let (a, b, joined) = (TempDir::new("part_a"), TempDir::new("part_b"), TempDir::new("joined"));
        replicates(&a.0, &pairs_args(Some("0-2")), &SHORT_PAIRS).unwrap();
        replicates(&a.0, &pairs_args(Some("9,10")), &SHORT_PAIRS).unwrap();
        replicates(&b.0, &pairs_args(Some("2-8,11")), &SHORT_PAIRS).unwrap();
        let first = a.0.join("paired_replicates.pairs_0-2.json");
        let both = a.0.join("paired_replicates.pairs_0-2,9-10.json");
        let rest = b.0.join("paired_replicates.pairs_2-8,11.json");
        let merge = |parts: &[PathBuf]| merge_replicates(&joined.0, parts, &SHORT_PAIRS);
        let err = merge(&[first.clone(), rest.clone()]).unwrap_err();
        assert!(err.to_string().contains("pairs 9-10 are missing"), "{err}");
        merge(&[first, rest.clone(), both.clone()]).unwrap();
        same_file(&one.0, &joined.0, "paired_replicates.json");

        // Parts of a shortened run are not evidence, even when they agree with each other.
        let protocol = &ReplicateTicks::PROTOCOL;
        let err = merge_replicates(&joined.0, &[rest.clone(), both.clone()], protocol).unwrap_err();
        let err = err.to_string();
        assert!(err.contains("not made with the protocol") && err.contains("262144"), "{err}");
        same_file(&one.0, &joined.0, "paired_replicates.json");

        // Finished results give way only to --fresh, wherever their phases are.
        let other = |fresh: bool| ReplicatesArgs {
            photon_ratio: Some(4.5),
            fresh,
            ..pairs_args(Some("0"))
        };
        for (dir, want) in [(&two, "a finished replicates"), (&joined, "its phases are not in")] {
            let err = replicates(&dir.0, &other(false), &SHORT_PAIRS).unwrap_err().to_string();
            assert!(err.contains(want), "{err}");
            same_file(&one.0, &dir.0, REPLICATES);
        }
        replicates(&two.0, &other(true), &SHORT_PAIRS).unwrap();
        assert!(!two.0.join(REPLICATES).exists());

        // Another build, profile or energy level is refused, and so is a row that differs.
        let original: Value = read_json(&rest).unwrap();
        for (field, value) in [
            ("contract_blake3", json!("other")),
            ("binary_blake3", json!("other")),
            ("profile", json!("v21-base")),
            ("photon_ratio", json!(4.5)),
        ] {
            let mut other = original.clone();
            other["key"][field] = value;
            write_json(&rest, &other).unwrap();
            let err = merge(&[both.clone(), rest.clone()]).unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
        let mut other = original;
        other["pairs"]["2"]["lip"]["deaths"] = json!(0);
        write_json(&rest, &other).unwrap();
        let err = merge(&[both, rest]).unwrap_err();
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
    fn another_key_is_refused_until_the_run_is_deleted() {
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
        assert!(e.contains("an unfinished test with another key"), "{e}");
        assert!(e.contains("profile: \"a\" against \"b\""), "{e}");
        // A finished run is worth more, not less.
        let (p, _) = open("a", false).unwrap();
        p.finish().unwrap();
        drop(p);
        let e = refusal("b");
        assert!(e.contains("a finished test with another key"), "{e}");
        let (p, new) = open("a", false).unwrap();
        assert!(!new);
        assert_eq!(count(&p, 3), 1, "the same key keeps the results");
        drop(p);
        for value in [4, 5] {
            let (p, new) = open("b", true).unwrap();
            assert!(new);
            assert_eq!(count(&p, value), value);
        }
        // A deletion cut short by a kill is completed, whatever the key.
        write_json(&dir.0.join(STATE), &json!({"key": {}, "finished": false, "sessions": []}))
            .unwrap();
        let (p, new) = open("c", false).unwrap();
        assert!(new);
        assert_eq!(count(&p, 6), 6);
        drop(p);
        fs::remove_file(dir.0.join(STATE)).unwrap();
        assert!(refusal("c").contains("holds phases but no"));
    }

    #[test]
    fn a_failed_phase_stops_the_ones_beside_it() {
        let dir = TempDir::new("phase_failed");
        let p = Phases::open(&dir.0, "test", key("a"), 512, false, || Ok(())).unwrap();
        let start = || Ok((World::new(811).map_err(anyhow::Error::msg)?, ()));
        let long = || {
            let step = |w: &mut World, _: &mut ()| w.step().map_err(anyhow::Error::msg);
            p.watch("long", || p.step("long", start, |w, _| w.tick >= 20_000, step))
        };
        let e = std::thread::scope(|s| {
            let beside = s.spawn(long);
            assert!(p.watch("short", || -> Result<()> { bail!("its file is gone") }).is_err());
            beside.join().unwrap().err().expect("it ran to its end").to_string()
        });
        assert!(e.starts_with("phase long stopped at tick"), "{e}");
        assert!(e.contains("short failed: its file is gone"), "{e}");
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
