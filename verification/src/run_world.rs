//! `run-world`: lean runner for long jobs. Steps one world without per-tick telemetry, appends
//! samples to `series.jsonl`, saves checkpoints atomically and resumes bit-exactly from the
//! newest valid one when the same command is run again, also after a kill at any point.
//!
//! Order at each stop: sample, score, checkpoint. The first two are on disk before the
//! checkpoint appears under its final name, so a checkpoint never misses an earlier line.
use crate::physics::physics_json;
use crate::score_worlds::{biomass_json, swim_scores};
use crate::{drift, sim};
use anyhow::{bail, ensure, Context, Result};
use protocol::chemistry::{Pool, Species};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sim_life::{PhysicsProfile, PRODUCTION_PROFILE};
use sim_world::World;
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use world_server::history::{pack, unpack_with_provenance};

/// Checkpoints at multiples of this tick are kept for good; otherwise only the last two are.
const MILESTONE_TICKS: u64 = 40_000;
const MANIFEST: &str = "run.json";
const SERIES: &str = "series.jsonl";
const SCORES: &str = "scores.jsonl";
const SUMMARY: &str = "summary.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Scenario {
    None,
    Lip,
    Impact,
}

#[derive(Clone, Debug, clap::Args)]
pub struct RunWorldArgs {
    /// Start a new world from this seed.
    #[arg(long, required_unless_present = "from", conflicts_with = "from")]
    pub seed: Option<u64>,
    /// Start from a saved checkpoint.
    #[arg(long)]
    pub from: Option<PathBuf>,
    #[arg(long)]
    pub until_tick: u64,
    /// Physics profile: v21-base, v21-base-16k or v21-r2. With --from and no profile the
    /// checkpoint keeps the physics it was saved with.
    #[arg(long)]
    pub profile: Option<PhysicsProfile>,
    /// Energy level. Defaults to the profile's, or to the checkpoint's own with --from.
    #[arg(long)]
    pub photon_ratio: Option<f64>,
    /// Event triggered once, at start tick + 1.
    #[arg(long, value_enum, default_value_t = Scenario::None)]
    pub scenario: Scenario,
    #[arg(long, default_value_t = 2)]
    pub threads: usize,
    #[arg(long, default_value_t = 8_192)]
    pub save_every: u64,
    #[arg(long, default_value_t = 2_048)]
    pub sample_every: u64,
    #[arg(long, default_value_t = 40_000)]
    pub score_every: u64,
    /// Resume although the binary changed. The change is recorded in run.json and summary.json.
    #[arg(long, default_value_t = false)]
    pub allow_engine_change: bool,
}

/// Build that steps the world.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Engine {
    binary_blake3: String,
    git_commit: String,
    git_dirty: Option<bool>,
}

/// What makes two invocations the same run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Identity {
    seed: u64,
    source_file: Option<String>,
    source_blake3: Option<String>,
    profile: Option<PhysicsProfile>,
    photon_ratio: f64,
    scenario: Scenario,
    start_tick: u64,
    start_state_blake3: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Session {
    from_tick: u64,
    until_tick: u64,
    threads: usize,
    started_unix: u64,
    engine: Engine,
    args: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct EngineChange {
    at_tick: u64,
    from: Engine,
    to: Engine,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Manifest {
    identity: Identity,
    start_physics: Value,
    engine_changes: Vec<EngineChange>,
    sessions: Vec<Session>,
}

/// Written beside each checkpoint, before it.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CheckpointNote {
    tick: u64,
    state_blake3: String,
    file_blake3: String,
    step_s: f64,
    wall_s: f64,
}

/// Seconds spent on ticks that are part of the run. Work lost to an interruption is not counted.
struct Clock {
    step_s: f64,
    wall_base: f64,
    session: Instant,
}

impl Clock {
    fn wall_s(&self) -> f64 {
        self.wall_base + self.session.elapsed().as_secs_f64()
    }
}

fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

/// Temp file, fsync, rename, fsync of the directory: the final name holds old or new, never half.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("path without parent")?;
    let name = path.file_name().context("path without name")?.to_string_lossy();
    let tmp = dir.join(format!(".{name}.tmp"));
    let mut f = File::create(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)?;
    sync_dir(dir)
}

fn write_json(path: &Path, v: &impl Serialize) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(v)?)
}

fn append_line(path: &Path, v: &Value) -> Result<()> {
    let mut line = serde_json::to_vec(v)?;
    line.push(b'\n');
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(&line)?;
    f.sync_all()?;
    Ok(())
}

/// Every complete line as written, with its parsed value.
fn read_raw_lines(path: &Path) -> Result<Vec<(String, Value)>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read(path)?;
    let text = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut out = Vec::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        match serde_json::from_str::<Value>(line) {
            Ok(v) => out.push((line.to_string(), v)),
            // An interrupted append can only damage the last line.
            Err(_) if i + 1 == lines.len() => {}
            Err(e) => bail!("{} line {}: {e}", path.display(), i + 1),
        }
    }
    Ok(out)
}

fn read_lines(path: &Path) -> Result<Vec<Value>> {
    Ok(read_raw_lines(path)?.into_iter().map(|(_, v)| v).collect())
}

/// Drops every line later than `tick` (all of them for `None`) and a torn last line. Kept lines
/// stay byte for byte as they were.
fn trim_lines(path: &Path, tick: Option<u64>) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut kept = String::new();
    for (line, v) in read_raw_lines(path)? {
        let t = v["tick"].as_u64().context("line without tick")?;
        if tick.is_some_and(|end| t <= end) {
            kept.push_str(&line);
            kept.push('\n');
        }
    }
    write_atomic(path, kept.as_bytes())
}

fn ckpt_name(tick: u64) -> String {
    format!("tick_{tick:09}.gnsz")
}

fn note_path(ckpt: &Path) -> PathBuf {
    ckpt.with_extension("json")
}

/// Checkpoints of this run, newest first.
fn list_checkpoints(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir)? {
        let path = e?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let tick = name
            .strip_prefix("tick_")
            .and_then(|s| s.strip_suffix(".gnsz"))
            .and_then(|s| s.parse::<u64>().ok());
        if let Some(t) = tick {
            out.push((t, path));
        }
    }
    out.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    Ok(out)
}

/// Ticks to delete, given all saved ticks newest first.
fn expired(ticks: &[u64]) -> Vec<u64> {
    ticks
        .iter()
        .copied()
        .skip(2)
        .filter(|t| t % MILESTONE_TICKS != 0)
        .collect()
}

fn save_checkpoint(dir: &Path, w: &World, clock: &Clock) -> Result<()> {
    let (state_blake3, bytes) = pack(w)?;
    let path = dir.join(ckpt_name(w.tick));
    let note = CheckpointNote {
        tick: w.tick,
        state_blake3,
        file_blake3: blake3::hash(&bytes).to_hex().to_string(),
        step_s: clock.step_s,
        wall_s: clock.wall_s(),
    };
    write_json(&note_path(&path), &note)?;
    write_atomic(&path, &bytes)?;
    let saved: Vec<u64> = list_checkpoints(dir)?.iter().map(|c| c.0).collect();
    for tick in expired(&saved) {
        let old = dir.join(ckpt_name(tick));
        fs::remove_file(&old)?;
        fs::remove_file(note_path(&old))?;
    }
    Ok(())
}

fn load_checkpoint(path: &Path, tick: u64, seed: u64) -> Result<(World, CheckpointNote)> {
    let note: CheckpointNote = serde_json::from_slice(&fs::read(note_path(path))?)?;
    let bytes = fs::read(path)?;
    ensure!(
        blake3::hash(&bytes).to_hex().as_str() == note.file_blake3,
        "file digest mismatch"
    );
    let u = unpack_with_provenance(&bytes)?;
    ensure!(
        u.world.tick == tick
            && note.tick == tick
            && u.world.seed == seed
            && u.source_blake3 == note.state_blake3,
        "checkpoint does not belong to this run"
    );
    Ok((u.world, note))
}

/// Newest checkpoint that loads. Damaged ones are renamed to `*.invalid` and kept as evidence.
fn newest_valid(dir: &Path, seed: u64) -> Result<Option<(World, CheckpointNote)>> {
    for (tick, path) in list_checkpoints(dir)? {
        match load_checkpoint(&path, tick, seed) {
            Ok(found) => return Ok(Some(found)),
            Err(e) => {
                eprintln!("[run-world] skipping {}: {e:#}", path.display());
                let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                fs::rename(&path, path.with_file_name(format!("{name}.invalid")))?;
            }
        }
    }
    Ok(None)
}

fn sample(w: &World, clock: &Clock) -> Value {
    let l = &w.life;
    let m = l.metrics();
    let arena = &w.patho.arena;
    json!({
        "tick": w.tick,
        "wall_s": clock.wall_s(),
        "step_s": clock.step_s,
        "population": m.population,
        "spores": m.spore_count,
        "sessile": m.sessile_count,
        "biomass_umol": biomass_json(w),
        "births": m.births,
        "deaths": m.deaths,
        "predation_deaths": m.predation_deaths,
        "cap_denied_births": l.cap_denied_births,
        "spore_cap_denied": l.spore_cap_denied,
        "clades": m.isolated_clades,
        "disparity": m.disparity,
        "max_nodes": m.max_nodes,
        "strains": arena.active_count(),
        "strain_refusals": arena.telemetry_available().then(|| arena.total_capacity_refusals()),
        "infected_hosts": w.patho.infected_host_count(),
        "temperature_k": w.geo.temperature_k(),
        "par": w.geo.par(w.tick),
        "omega": w.geo.ocean_omega(&w.ledger),
        "gross_fixed": m.gross_fixed,
        "autotrophic_respired": m.autotrophic_respired,
        "dust_tau": w.geo.dust_tau(w.tick),
        "sulfate_tau": w.geo.events.sulfate(w.tick),
        "co2_air": w.ledger.amount(Pool::Air, Species::Co2),
        "o2_air": w.ledger.amount(Pool::Air, Species::O2),
    })
}

/// World at the start tick with profile, energy level and scenario applied, plus its identity.
fn start_world(a: &RunWorldArgs) -> Result<(World, Identity)> {
    let (mut w, source, profile) = if let Some(path) = &a.from {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let mut w = unpack_with_provenance(&bytes)?.world;
        if let Some(p) = a.profile {
            let ratio = w.life.photon_ratio;
            sim(w.apply_physics_profile(p))?;
            w.life.photon_ratio = ratio;
        }
        (w, Some((path.display().to_string(), hash)), a.profile)
    } else {
        let seed = a.seed.context("--seed or --from is required")?;
        let p = a.profile.unwrap_or(PRODUCTION_PROFILE);
        (sim(World::new_with_profile(seed, p))?, None, Some(p))
    };
    if let Some(r) = a.photon_ratio {
        ensure!(r.is_finite() && r > 0.0, "--photon-ratio must be positive");
        w.life.photon_ratio = r;
    }
    let start_tick = w.tick;
    match a.scenario {
        Scenario::None => {}
        Scenario::Lip => w.geo.trigger_lip(start_tick + 1),
        Scenario::Impact => w.geo.trigger_impact(start_tick + 1),
    }
    let (source_file, source_blake3) = source.unzip();
    let id = Identity {
        seed: w.seed,
        source_file,
        source_blake3,
        profile,
        photon_ratio: w.life.photon_ratio,
        scenario: a.scenario,
        start_tick,
        start_state_blake3: sim(w.hash())?,
    };
    Ok((w, id))
}

/// Refuses a resume that would mix two different runs in one directory.
fn check_same_run(saved: &Identity, now: &Identity, engine_changed: bool) -> Result<()> {
    let fields = |id: &Identity| {
        [
            ("seed", id.seed.to_string()),
            ("source file hash", format!("{:?}", id.source_blake3)),
            ("profile", format!("{:?}", id.profile)),
            // JSON parsing may move the last digit, so the ratio is compared to 12 of them.
            ("photon ratio", format!("{:.12e}", id.photon_ratio)),
            ("scenario", format!("{:?}", id.scenario)),
            ("start tick", id.start_tick.to_string()),
        ]
    };
    let mut diff: Vec<String> = fields(saved)
        .into_iter()
        .zip(fields(now))
        .filter(|(a, b)| a.1 != b.1)
        .map(|(a, b)| format!("{}: run has {}, command gives {}", a.0, a.1, b.1))
        .collect();
    // An accepted engine change may build another start state; only the same engine may not.
    if diff.is_empty() && !engine_changed && saved.start_state_blake3 != now.start_state_blake3 {
        diff.push(format!(
            "start state hash: run has {}, command gives {}",
            saved.start_state_blake3, now.start_state_blake3
        ));
    }
    ensure!(
        diff.is_empty(),
        "refusing to resume a different run:\n  {}",
        diff.join("\n  ")
    );
    Ok(())
}

fn next_multiple(tick: u64, every: u64) -> u64 {
    (tick / every + 1) * every
}

/// Ticks per second over the last quarter of the run, from the samples around its start.
fn last_quarter(series: &[Value], start: u64, end: u64) -> Value {
    let mark = start + (end - start) * 3 / 4;
    let from = series
        .iter()
        .rev()
        .find(|v| v["tick"].as_u64().is_some_and(|t| t <= mark));
    let (Some(from), Some(to)) = (from, series.last()) else {
        return Value::Null;
    };
    let t0 = from["tick"].as_u64().unwrap_or(0);
    let secs = to["step_s"].as_f64().unwrap_or(0.0) - from["step_s"].as_f64().unwrap_or(0.0);
    let ticks = end.saturating_sub(t0);
    json!({
        "from_tick": t0,
        "ticks": ticks,
        "step_s": secs,
        "ticks_per_s": (secs > 0.0).then(|| ticks as f64 / secs),
    })
}

fn current_engine() -> Result<Engine> {
    let exe = std::env::current_exe()?;
    let git = |args: &[&str]| -> Option<String> {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(env!("CARGO_MANIFEST_DIR"))
            .args(args)
            .output()
            .ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    Ok(Engine {
        binary_blake3: blake3::hash(&fs::read(&exe)?).to_hex().to_string(),
        git_commit: git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_string()),
        git_dirty: git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty()),
    })
}

pub fn command(a: &RunWorldArgs, out: &Path) -> Result<()> {
    ensure!(
        out != Path::new("artifacts"),
        "run-world needs its own directory: pass --out DIR"
    );
    let summary = run(a, out, current_engine()?, None)?.context("run stopped early")?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// `stop_at` ends the call at that tick without saving anything, as a kill would (tests only).
fn run(
    a: &RunWorldArgs,
    out: &Path,
    engine: Engine,
    stop_at: Option<u64>,
) -> Result<Option<Value>> {
    ensure!(
        a.save_every > 0 && a.sample_every > 0 && a.score_every > 0,
        "--save-every, --sample-every and --score-every must be positive"
    );
    let dir = out.join("checkpoints");
    fs::create_dir_all(&dir)?;
    // Released by the kernel when the process dies, so a kill never leaves a stale lock.
    let lock = File::create(out.join("run.lock"))?;
    if lock.try_lock().is_err() {
        bail!("another run-world is using {}", out.display());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads.max(1))
        .stack_size(8 * 1024 * 1024)
        .build()?;
    pool.install(|| run_in_pool(a, out, &dir, engine, stop_at))
}

fn run_in_pool(
    a: &RunWorldArgs,
    out: &Path,
    dir: &Path,
    engine: Engine,
    stop_at: Option<u64>,
) -> Result<Option<Value>> {
    let session = Instant::now();
    let manifest_path = out.join(MANIFEST);
    let series_path = out.join(SERIES);
    let scores_path = out.join(SCORES);
    let (mut w, identity) = start_world(a)?;
    ensure!(
        a.until_tick >= identity.start_tick,
        "--until-tick {} is before the start tick {}",
        a.until_tick,
        identity.start_tick
    );
    let mut clock = Clock {
        step_s: 0.0,
        wall_base: 0.0,
        session,
    };

    let mut manifest = if manifest_path.exists() {
        let saved: Manifest = serde_json::from_slice(&fs::read(&manifest_path)?)
            .with_context(|| format!("read {}", manifest_path.display()))?;
        let last = &saved.sessions.last().context("run.json has no session")?.engine;
        let engine_changed = last.binary_blake3 != engine.binary_blake3;
        ensure!(
            !engine_changed || a.allow_engine_change,
            "refusing to resume with a different engine binary (run used {}, this is {}); \
             pass --allow-engine-change to accept and record it",
            last.binary_blake3,
            engine.binary_blake3
        );
        check_same_run(&saved.identity, &identity, engine_changed)?;
        let mut saved = saved;
        let resumed = newest_valid(dir, identity.seed)?;
        let at_tick = resumed.as_ref().map_or(identity.start_tick, |(r, _)| r.tick);
        if engine_changed {
            let from = saved.sessions.last().map(|s| s.engine.clone());
            saved.engine_changes.push(EngineChange {
                at_tick,
                from: from.context("run.json has no session")?,
                to: engine.clone(),
            });
        }
        if let Some((r, note)) = resumed {
            ensure!(
                r.tick <= a.until_tick,
                "run already reached tick {}, past --until-tick {}",
                r.tick,
                a.until_tick
            );
            eprintln!("[run-world] resuming at tick {}", r.tick);
            trim_lines(&series_path, Some(r.tick))?;
            trim_lines(&scores_path, Some(r.tick))?;
            clock.step_s = note.step_s;
            clock.wall_base = note.wall_s;
            w = r;
        } else {
            eprintln!("[run-world] no valid checkpoint, starting again");
            trim_lines(&series_path, None)?;
            trim_lines(&scores_path, None)?;
        }
        saved
    } else {
        ensure!(
            list_checkpoints(dir)?.is_empty() && !series_path.exists(),
            "{} holds run files but no {MANIFEST}",
            out.display()
        );
        Manifest {
            identity: identity.clone(),
            start_physics: physics_json(&w),
            engine_changes: Vec::new(),
            sessions: Vec::new(),
        }
    };
    let start_tick = identity.start_tick;
    manifest.sessions.push(Session {
        from_tick: w.tick,
        until_tick: a.until_tick,
        threads: a.threads.max(1),
        started_unix: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        engine: engine.clone(),
        args: std::env::args().collect(),
    });
    write_json(&manifest_path, &manifest)?;
    // A finished run that is extended has no summary again until it finishes.
    let summary_path = out.join(SUMMARY);
    if summary_path.exists() && w.tick < a.until_tick {
        fs::remove_file(&summary_path)?;
    }
    if w.tick == start_tick && read_lines(&series_path)?.is_empty() {
        append_line(&series_path, &sample(&w, &clock))?;
    }

    while w.tick < a.until_tick {
        let stop = [a.save_every, a.sample_every, a.score_every, MILESTONE_TICKS]
            .into_iter()
            .map(|every| next_multiple(w.tick, every))
            .chain([a.until_tick])
            .min()
            .unwrap_or(a.until_tick);
        let t0 = Instant::now();
        while w.tick < stop {
            sim(w.step())?;
            if stop_at == Some(w.tick) {
                return Ok(None);
            }
        }
        clock.step_s += t0.elapsed().as_secs_f64();
        let last = w.tick == a.until_tick;
        if last || w.tick % a.sample_every == 0 {
            append_line(&series_path, &sample(&w, &clock))?;
        }
        if last || w.tick % a.score_every == 0 {
            append_line(&scores_path, &swim_scores(&w))?;
        }
        if last || w.tick % a.save_every == 0 || w.tick % MILESTONE_TICKS == 0 {
            save_checkpoint(dir, &w, &clock)?;
        }
    }

    // Finish: audits, final hash and summary. Safe to repeat on an already finished run.
    if read_lines(&scores_path)?.last().and_then(|v| v["tick"].as_u64()) != Some(w.tick) {
        append_line(&scores_path, &swim_scores(&w))?;
    }
    if !dir.join(ckpt_name(w.tick)).exists() {
        save_checkpoint(dir, &w, &clock)?;
    }
    sim(w.audit())?;
    let atomic_drift = drift(&w);
    ensure!(
        atomic_drift.iter().all(|d| d == "0"),
        "atomic drift at tick {}: {atomic_drift:?}",
        w.tick
    );
    let final_hash = sim(w.hash())?;
    let final_ckpt = dir.join(ckpt_name(w.tick));
    let (_, note) = load_checkpoint(&final_ckpt, w.tick, w.seed)?;
    ensure!(note.state_blake3 == final_hash, "final checkpoint differs from the final state");
    let series = read_lines(&series_path)?;
    let ticks = w.tick - start_tick;
    let rate = |secs: f64| (secs > 0.0 && ticks > 0).then(|| ticks as f64 / secs);
    let summary = json!({
        "identity": identity,
        "physics": physics_json(&w),
        "end_tick": w.tick,
        "final_state_blake3": final_hash,
        "final_checkpoint": final_ckpt.display().to_string(),
        "final_checkpoint_blake3": note.file_blake3,
        "atomic_drift": atomic_drift,
        "conservation_audit": w.conservation_audit(),
        "final_sample": series.last(),
        "final_scores": read_lines(&scores_path)?.last(),
        "timing": {
            "ticks": ticks,
            "step_s": clock.step_s,
            "wall_s": clock.wall_s(),
            "ticks_per_s": rate(clock.step_s),
            "ticks_per_s_with_overhead": rate(clock.wall_s()),
            "last_quarter": last_quarter(&series, start_tick, w.tick),
            "note": "counts only ticks kept in the run; work lost to an interruption is left out",
        },
        "provenance": {
            "engine": engine,
            "engine_changes": manifest.engine_changes,
            "args": std::env::args().collect::<Vec<_>>(),
            "sessions": manifest.sessions,
        },
    });
    write_json(&summary_path, &summary)?;
    Ok(Some(summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine(tag: &str) -> Engine {
        Engine {
            binary_blake3: tag.to_string(),
            git_commit: "test".to_string(),
            git_dirty: None,
        }
    }

    fn args(until_tick: u64) -> RunWorldArgs {
        RunWorldArgs {
            seed: Some(20_261_224),
            from: None,
            until_tick,
            profile: Some(PhysicsProfile::V21R2),
            photon_ratio: None,
            scenario: Scenario::None,
            threads: 2,
            save_every: 64,
            sample_every: 32,
            score_every: 128,
            allow_engine_change: false,
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!("run_world_{name}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Series and scores without the two timing fields.
    fn lines(dir: &Path) -> Vec<Value> {
        let mut out = read_lines(&dir.join(SERIES)).unwrap();
        for v in &mut out {
            let m = v.as_object_mut().unwrap();
            m.remove("wall_s");
            m.remove("step_s");
        }
        out.extend(read_lines(&dir.join(SCORES)).unwrap());
        out
    }

    fn finish(a: &RunWorldArgs, dir: &Path) -> Value {
        run(a, dir, engine("a"), None).unwrap().unwrap()
    }

    #[test]
    fn interrupted_run_equals_uninterrupted_one() {
        let (one, two) = (TempDir::new("whole"), TempDir::new("cut"));
        let a = args(300);
        let whole = finish(&a, &one.0);
        // Killed before the first checkpoint, between a sample and its checkpoint, and mid-way.
        for stop in [40, 170, 255] {
            assert!(run(&a, &two.0, engine("a"), Some(stop)).unwrap().is_none());
        }
        // A torn series line and a half-written temp file, as a kill during a write leaves.
        let mut f = OpenOptions::new().append(true).open(two.0.join(SERIES)).unwrap();
        f.write_all(b"{\"tick\":25").unwrap();
        fs::write(two.0.join("checkpoints/.tick_000000256.gnsz.tmp"), b"half").unwrap();
        let mut b = args(300);
        b.threads = 1;
        let cut = finish(&b, &two.0);
        assert_eq!(whole["final_state_blake3"], cut["final_state_blake3"]);
        assert_eq!(lines(&one.0), lines(&two.0));
        assert_eq!(cut["provenance"]["sessions"].as_array().unwrap().len(), 4);
        let from: Vec<u64> = cut["provenance"]["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["from_tick"].as_u64().unwrap())
            .collect();
        assert_eq!(from, [0, 0, 128, 192]);
        let direct = {
            let mut w = World::new_with_profile(20_261_224, PhysicsProfile::V21R2).unwrap();
            w.advance(300).unwrap();
            w.hash().unwrap()
        };
        assert_eq!(whole["final_state_blake3"], json!(direct));
        // Running a finished command again changes nothing but the session list.
        let again = finish(&a, &two.0);
        assert_eq!(again["final_state_blake3"], whole["final_state_blake3"]);
        assert_eq!(lines(&one.0), lines(&two.0));
    }

    #[test]
    fn damaged_newest_checkpoint_falls_back_to_the_one_before() {
        let (one, two) = (TempDir::new("intact"), TempDir::new("damaged"));
        let a = args(200);
        let whole = finish(&a, &one.0);
        assert!(run(&a, &two.0, engine("a"), Some(150)).unwrap().is_none());
        let newest = two.0.join("checkpoints").join(ckpt_name(128));
        let mut bytes = fs::read(&newest).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 1;
        fs::write(&newest, bytes).unwrap();
        let cut = finish(&a, &two.0);
        assert_eq!(whole["final_state_blake3"], cut["final_state_blake3"]);
        assert_eq!(cut["provenance"]["sessions"][1]["from_tick"], json!(64));
        assert!(two.0.join("checkpoints/tick_000000128.gnsz.invalid").exists());
        assert_eq!(lines(&one.0), lines(&two.0));
    }

    #[test]
    fn scenario_triggers_once_across_resumes() {
        for (scenario, name) in [(Scenario::Lip, "lip"), (Scenario::Impact, "impact")] {
            let one = TempDir::new(&format!("{name}_whole"));
            let two = TempDir::new(&format!("{name}_cut"));
            let mut a = args(200);
            a.scenario = scenario;
            let whole = finish(&a, &one.0);
            for stop in [1, 30, 100, 190] {
                assert!(run(&a, &two.0, engine("a"), Some(stop)).unwrap().is_none());
            }
            let cut = finish(&a, &two.0);
            assert_eq!(whole["final_state_blake3"], cut["final_state_blake3"], "{name}");
            assert_eq!(lines(&one.0), lines(&two.0), "{name}");
            let path = two.0.join("checkpoints").join(ckpt_name(200));
            let (w, _) = load_checkpoint(&path, 200, 20_261_224).unwrap();
            assert_eq!(w.geo.events.active.len(), 1, "{name}");
            let plain = finish(&args(200), &TempDir::new(&format!("{name}_none")).0);
            assert_ne!(whole["final_state_blake3"], plain["final_state_blake3"], "{name}");
        }
    }

    #[test]
    fn resume_refuses_another_run_or_engine() {
        let dir = TempDir::new("refuse");
        let a = args(200);
        assert!(run(&a, &dir.0, engine("a"), Some(100)).unwrap().is_none());
        let refused = |b: RunWorldArgs, e: &str, want: &str| {
            let err = run(&b, &dir.0, engine(e), None).unwrap_err().to_string();
            assert!(err.contains(want), "{want}: {err}");
        };
        refused(RunWorldArgs { seed: Some(7), ..a.clone() }, "a", "seed");
        refused(
            RunWorldArgs { profile: Some(PhysicsProfile::V21Base), ..a.clone() },
            "a",
            "profile",
        );
        refused(RunWorldArgs { photon_ratio: Some(4.0), ..a.clone() }, "a", "photon ratio");
        refused(RunWorldArgs { scenario: Scenario::Lip, ..a.clone() }, "a", "scenario");
        refused(a.clone(), "b", "engine binary");
        refused(RunWorldArgs { until_tick: 10, ..a.clone() }, "a", "past --until-tick");
        let ok = RunWorldArgs { allow_engine_change: true, ..a.clone() };
        let s = run(&ok, &dir.0, engine("b"), None).unwrap().unwrap();
        let change = &s["provenance"]["engine_changes"][0];
        assert_eq!(change["at_tick"], json!(64));
        assert_eq!(change["from"]["binary_blake3"], json!("a"));
        assert_eq!(change["to"]["binary_blake3"], json!("b"));
    }

    #[test]
    fn source_checkpoint_keeps_its_physics_and_is_checked_on_resume() {
        let dir = TempDir::new("source");
        let mut w = World::new_with_profile(811, PhysicsProfile::V21R2).unwrap();
        w.life.photon_ratio = 3.5;
        w.advance(50).unwrap();
        let src = dir.0.join("src.gnsz");
        fs::write(&src, pack(&w).unwrap().1).unwrap();
        let mut a = args(120);
        a.seed = None;
        a.from = Some(src.clone());
        a.profile = None;
        let out = dir.0.join("run");
        assert!(run(&a, &out, engine("a"), Some(100)).unwrap().is_none());
        let s = run(&a, &out, engine("a"), None).unwrap().unwrap();
        w.advance(120).unwrap();
        assert_eq!(s["final_state_blake3"], json!(w.hash().unwrap()));
        assert_eq!(s["physics"]["profile"], json!("v21-r2"));
        assert_eq!(s["physics"]["photon_ratio"], json!(3.5));
        // The same path with other contents is another run.
        fs::write(&src, pack(&w).unwrap().1).unwrap();
        a.until_tick = 200;
        let err = run(&a, &out, engine("a"), None).unwrap_err().to_string();
        assert!(err.contains("source file hash"), "{err}");
    }

    #[test]
    fn keeps_last_two_and_milestones() {
        assert_eq!(expired(&[90_112, 81_920, 80_000, 73_728, 40_000]), [73_728]);
        assert_eq!(expired(&[8_192]), [0u64; 0]);
    }
}
