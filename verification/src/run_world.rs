//! `run-world`: lean runner for long jobs. Steps one world without per-tick telemetry, appends
//! samples to `series.jsonl`, saves checkpoints atomically and resumes bit-exactly from the
//! newest valid one when the same command is run again, also after a kill at any point.
//!
//! Order at each stop: sample, score, checkpoint. The first two are on disk before the
//! checkpoint appears under its final name, so a checkpoint never misses an earlier line.
use crate::physics::physics_json;
use crate::score_worlds::{biomass_json, census, fields_not_in_file, swim_scores};
use crate::store::{
    ckpt_name, list_checkpoints, load_checkpoint, lock_dir, newest_valid, read_json,
    save_checkpoint, write_atomic, write_json, Engine, Loaded,
};
use crate::{drift, sim};
use anyhow::{bail, ensure, Context, Result};
use protocol::chemistry::{Pool, Species};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sim_life::{PhysicsProfile, PRODUCTION_PROFILE};
use sim_world::World;
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use world_server::history::unpack_with_provenance;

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
    /// Physics profile: v21-base, v21-base-16k, v21-r2 or v21-r3. With --from and no profile the
    /// checkpoint keeps the physics it was saved with.
    #[arg(long)]
    pub profile: Option<PhysicsProfile>,
    /// Energy level. Defaults to the profile's, or to the checkpoint's own with --from.
    #[arg(long)]
    pub photon_ratio: Option<f64>,
    /// Mutation rate. Defaults to the profile's, or to the checkpoint's own with --from.
    #[arg(long)]
    pub mutation_rate: Option<f64>,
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

/// What makes two invocations the same run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Identity {
    seed: u64,
    source_file: Option<String>,
    source_blake3: Option<String>,
    profile: Option<PhysicsProfile>,
    photon_ratio: f64,
    /// As given on the command line; absent in runs that keep the rate of their profile or file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mutation_rate: Option<f64>,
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
    /// Start state as each engine builds it. The identity holds the newer one.
    #[serde(default)]
    from_start_state_blake3: Option<String>,
    #[serde(default)]
    to_start_state_blake3: Option<String>,
}

/// What the loader said about the file a run started from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SourceRecord {
    format_version: u32,
    loader_notes: Vec<String>,
    physics_not_stored_in_file: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Manifest {
    identity: Identity,
    #[serde(default)]
    source: Option<SourceRecord>,
    start_physics: Value,
    engine_changes: Vec<EngineChange>,
    sessions: Vec<Session>,
    /// Set once a checkpoint exists, so that losing all of them is never taken for a new run.
    #[serde(default)]
    has_checkpoint: bool,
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

/// Drops a torn last line and every line whose tick `keep` rejects. Kept lines stay byte for
/// byte as they were.
fn trim_lines(path: &Path, keep: impl Fn(u64) -> bool) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut kept = String::new();
    for (line, v) in read_raw_lines(path)? {
        let t = v["tick"].as_u64().context("line without tick")?;
        if keep(t) {
            kept.push_str(&line);
            kept.push('\n');
        }
    }
    write_atomic(path, kept.as_bytes())
}

/// How many living bodies have each part a swimmer needs. `grown_free` to `strokes` is a chain:
/// each count is a subset of the one before it. The last three count all bodies.
fn swim_parts(w: &World) -> Value {
    let (mut chain, mut both, mut can_bite, mut bites) = ([0u64; 5], 0u64, 0u64, 0u64);
    for o in &w.life.organisms {
        let (muscle, nerve) = (o.expr.muscle > 0.02, o.expr.neural > 1e-4);
        let b = &o.brain;
        let drive = b.w_reflex[0].iter().chain(b.w_act[0].iter()).any(|x| x.abs() > 1e-4);
        both += u64::from(muscle && nerve);
        can_bite += u64::from(o.expr.gut >= 0.06 && o.expr.muscle >= 0.04 && nerve);
        bites += u64::from(o.is_live_bite_eligible());
        let grown_free = o.nodes >= 3 && !o.sessile_anchored && o.land.is_none();
        let links = [grown_free, muscle, nerve, drive, o.cpg.amplitude > 0.02];
        for (n, _) in chain.iter_mut().zip(links.iter().take_while(|&&has| has)) {
            *n += 1;
        }
    }
    json!({
        "grown_free": chain[0],
        "muscle": chain[1],
        "nerve": chain[2],
        "drive": chain[3],
        "strokes": chain[4],
        "muscle_and_nerve": both,
        "could_bite": can_bite,
        "gives_bite_command": bites,
    })
}

fn sample(w: &World, clock: &Clock) -> Value {
    let l = &w.life;
    let m = l.metrics();
    let arena = &w.patho.arena;
    let mut line = json!({
        "tick": w.tick,
        "wall_s": clock.wall_s(),
        "step_s": clock.step_s,
        "population": m.population,
        "spores": m.spore_count,
        "biomass_umol": biomass_json(w),
        "births": m.births,
        "deaths": m.deaths,
        "predation_deaths": m.predation_deaths,
        "cap_denied_births": l.cap_denied_births,
        "spore_cap_denied": l.spore_cap_denied,
        "clades": m.isolated_clades,
        "disparity": m.disparity,
        "max_nodes": m.max_nodes,
        "strain_refusals": arena.telemetry_available().then(|| arena.total_capacity_refusals()),
        "temperature_k": w.geo.temperature_k(),
        "par": w.geo.par(w.tick),
        "omega": w.geo.ocean_omega(&w.ledger),
        "gross_fixed": m.gross_fixed,
        "autotrophic_respired": m.autotrophic_respired,
        "dust_tau": w.geo.dust_tau(w.tick),
        "sulfate_tau": w.geo.events.sulfate(w.tick),
        "co2_air": w.ledger.amount(Pool::Air, Species::Co2),
        "o2_air": w.ledger.amount(Pool::Air, Species::O2),
        "swim_parts": swim_parts(w),
    });
    if let Value::Object(map) = &mut line {
        map.extend(census(w));
    }
    line
}

/// World at the start tick with profile, energy level and scenario applied, its identity and,
/// with `--from`, what the loader had to add.
fn start_world(a: &RunWorldArgs) -> Result<(World, Identity, Option<SourceRecord>)> {
    let mut record = None;
    let (mut w, source, profile) = if let Some(path) = &a.from {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let u = unpack_with_provenance(&bytes)?;
        record = Some(SourceRecord {
            format_version: u.format_version,
            loader_notes: u.provenance_notes,
            physics_not_stored_in_file: fields_not_in_file(u.format_version)
                .into_iter()
                .map(str::to_string)
                .collect(),
        });
        let mut w = u.world;
        if let Some(p) = a.profile {
            // A profile sets both back to its own values; the world keeps those it was saved with.
            let (ratio, rate) = (w.life.photon_ratio, w.life.mutation_rate);
            sim(w.apply_physics_profile(p))?;
            w.life.photon_ratio = ratio;
            w.life.mutation_rate = rate;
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
    if let Some(r) = a.mutation_rate {
        // The engine clamps the effective rate at 0.25.
        ensure!((0.0..=0.25).contains(&r), "--mutation-rate must be between 0 and 0.25");
        w.life.mutation_rate = r;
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
        mutation_rate: a.mutation_rate,
        scenario: a.scenario,
        start_tick,
        start_state_blake3: sim(w.hash())?,
    };
    Ok((w, id, record))
}

/// Refuses a resume that would mix two different runs in one directory.
fn check_same_run(saved: &Identity, now: &Identity, engine_changed: bool) -> Result<()> {
    let fields = |id: &Identity| {
        [
            ("seed", id.seed.to_string()),
            ("source file hash", format!("{:?}", id.source_blake3)),
            ("profile", format!("{:?}", id.profile)),
            ("photon ratio", format!("{:?}", id.photon_ratio)),
            ("mutation rate", format!("{:?}", id.mutation_rate)),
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

fn save(dir: &Path, w: &World, clock: &Clock) -> Result<()> {
    let times = (clock.step_s, clock.wall_s());
    save_checkpoint(dir, w, times, Value::Null, |t| t % MILESTONE_TICKS == 0)
}

/// Step and wall seconds at a checkpoint. Without its note they come from the last sample.
fn times_at(c: &Loaded, series: &Path) -> Result<(f64, f64)> {
    if let Some(n) = &c.note {
        return Ok((n.step_s, n.wall_s));
    }
    let lines = read_lines(series)?;
    let line = lines
        .iter()
        .rfind(|v| v["tick"].as_u64().is_some_and(|t| t <= c.world.tick));
    let secs = |name: &str| line.and_then(|v| v[name].as_f64()).unwrap_or(0.0);
    Ok((secs("step_s"), secs("wall_s")))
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

pub fn command(a: &RunWorldArgs, out: &Path) -> Result<()> {
    ensure!(
        out != Path::new("artifacts"),
        "run-world needs its own directory: pass --out DIR"
    );
    let summary = run(a, out, Engine::current()?, None)?.context("run stopped early")?;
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
    let _lock = lock_dir(out, "run-world")?;
    let dir = out.join("checkpoints");
    fs::create_dir_all(&dir)?;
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
    let (mut w, identity, source) = start_world(a)?;
    let start_tick = identity.start_tick;
    ensure!(
        a.until_tick >= start_tick,
        "--until-tick {} is before the start tick {start_tick}",
        a.until_tick
    );
    let mut clock = Clock {
        step_s: 0.0,
        wall_base: 0.0,
        session,
    };

    let mut manifest = if manifest_path.exists() {
        let mut saved: Manifest = read_json(&manifest_path)?;
        let last = saved.sessions.last().context("run.json has no session")?.engine.clone();
        let engine_changed = last.binary_blake3 != engine.binary_blake3;
        ensure!(
            !engine_changed || a.allow_engine_change,
            "refusing to resume with a different engine binary (run used {}, this is {}); \
             pass --allow-engine-change to accept and record it",
            last.binary_blake3,
            engine.binary_blake3
        );
        check_same_run(&saved.identity, &identity, engine_changed)?;
        let resumed = newest_valid(dir, |c| {
            ensure!(
                c.world.seed == identity.seed,
                "belongs to seed {}, not {}",
                c.world.seed,
                identity.seed
            );
            Ok(())
        })?;
        let had_checkpoint =
            saved.has_checkpoint || saved.sessions.iter().any(|s| s.from_tick > start_tick);
        ensure!(
            resumed.is_some() || !had_checkpoint,
            "the run had checkpoints but {} holds none, so nothing was changed",
            dir.display()
        );
        if engine_changed {
            // The new engine may build another start state. The next resume is checked against
            // that one; the change keeps both.
            let old = std::mem::replace(
                &mut saved.identity.start_state_blake3,
                identity.start_state_blake3.clone(),
            );
            saved.engine_changes.push(EngineChange {
                at_tick: resumed.as_ref().map_or(start_tick, |r| r.world.tick),
                from: last,
                to: engine.clone(),
                from_start_state_blake3: Some(old),
                to_start_state_blake3: Some(identity.start_state_blake3.clone()),
            });
        }
        if let Some(r) = resumed {
            let tick = r.world.tick;
            ensure!(
                tick <= a.until_tick,
                "run already reached tick {tick}, past --until-tick {}",
                a.until_tick
            );
            eprintln!("[run-world] resuming at tick {tick}");
            (clock.step_s, clock.wall_base) = times_at(&r, &series_path)?;
            // A run that ended here wrote a last line. If the schedule has none at this tick,
            // an extended run drops it, as an uninterrupted one never wrote it. At the start
            // tick the series always has a line and the scores never do.
            let old_end =
                tick < a.until_tick && saved.sessions.iter().any(|s| s.until_tick == tick);
            let keep = |every: u64, at_start: bool| {
                let scheduled = if tick == start_tick { at_start } else { tick % every == 0 };
                move |t: u64| t < tick || (t == tick && (scheduled || !old_end))
            };
            trim_lines(&series_path, keep(a.sample_every, true))?;
            trim_lines(&scores_path, keep(a.score_every, false))?;
            w = r.world;
            if r.note.is_none() {
                save(dir, &w, &clock)?;
            }
            saved.has_checkpoint = true;
        } else {
            eprintln!("[run-world] stopped before its first checkpoint, starting again");
            trim_lines(&series_path, |_| false)?;
            trim_lines(&scores_path, |_| false)?;
        }
        saved.source = source;
        saved
    } else {
        ensure!(
            list_checkpoints(dir)?.is_empty() && !series_path.exists(),
            "{} holds run files but no {MANIFEST}",
            out.display()
        );
        Manifest {
            identity: identity.clone(),
            source,
            start_physics: physics_json(&w),
            engine_changes: Vec::new(),
            sessions: Vec::new(),
            has_checkpoint: false,
        }
    };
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
            save(dir, &w, &clock)?;
            if !manifest.has_checkpoint {
                manifest.has_checkpoint = true;
                write_json(&manifest_path, &manifest)?;
            }
        }
    }

    // Finish: audits, final hash and summary. Safe to repeat on an already finished run.
    let last_tick = |path: &Path| -> Result<Option<u64>> {
        Ok(read_lines(path)?.last().and_then(|v| v["tick"].as_u64()))
    };
    if last_tick(&series_path)? != Some(w.tick) {
        append_line(&series_path, &sample(&w, &clock))?;
    }
    if last_tick(&scores_path)? != Some(w.tick) {
        append_line(&scores_path, &swim_scores(&w))?;
    }
    if !dir.join(ckpt_name(w.tick)).exists() {
        save(dir, &w, &clock)?;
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
    let saved = load_checkpoint(&final_ckpt)?;
    ensure!(
        saved.state_blake3 == final_hash,
        "final checkpoint differs from the final state"
    );
    let series = read_lines(&series_path)?;
    let ticks = w.tick - start_tick;
    let rate = |secs: f64| (secs > 0.0 && ticks > 0).then(|| ticks as f64 / secs);
    let summary = json!({
        "identity": identity,
        "source": manifest.source,
        "physics": physics_json(&w),
        "end_tick": w.tick,
        "final_state_blake3": final_hash,
        "final_checkpoint": final_ckpt.display().to_string(),
        "final_checkpoint_blake3": saved.file_blake3,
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
    use crate::store::tests::TempDir;
    use world_server::history::pack;

    fn engine(tag: &str) -> Engine {
        serde_json::from_value(json!({ "binary_blake3": tag })).unwrap()
    }

    fn args(until_tick: u64) -> RunWorldArgs {
        RunWorldArgs {
            seed: Some(20_261_224),
            from: None,
            until_tick,
            profile: Some(PhysicsProfile::V21R2),
            photon_ratio: None,
            mutation_rate: None,
            scenario: Scenario::None,
            threads: 2,
            save_every: 64,
            sample_every: 32,
            score_every: 128,
            allow_engine_change: false,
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
            let w = load_checkpoint(&path).unwrap().world;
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
        // The water renewal law is part of the profile, so it cannot be turned on half way.
        refused(
            RunWorldArgs { profile: Some(PhysicsProfile::V21R3), ..a.clone() },
            "a",
            "profile",
        );
        refused(RunWorldArgs { photon_ratio: Some(4.0), ..a.clone() }, "a", "photon ratio");
        refused(RunWorldArgs { mutation_rate: Some(0.2), ..a.clone() }, "a", "mutation rate");
        refused(RunWorldArgs { mutation_rate: Some(0.3), ..a.clone() }, "a", "between 0 and 0.25");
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

    /// `v21-r3` is recorded in run.json and the checkpoints, resumes exactly, and a world saved
    /// under it keeps it. Under `v21-r2` the law ends.
    #[test]
    fn water_renewal_is_recorded_and_kept_on_resume() {
        let (one, two) = (TempDir::new("renew"), TempDir::new("renew_cut"));
        let mut a = args(200);
        a.profile = Some(PhysicsProfile::V21R3);
        let whole = finish(&a, &one.0);
        assert_eq!(whole["physics"]["profile"], json!("v21-r3"));
        assert_eq!(whole["physics"]["switches"]["use_water_renewal"], json!(true));
        assert!(run(&a, &two.0, engine("a"), Some(100)).unwrap().is_none());
        assert_eq!(finish(&a, &two.0)["final_state_blake3"], whole["final_state_blake3"]);
        let r2 = finish(&args(200), &TempDir::new("renew_off").0);
        assert!(r2["physics"]["switches"].get("use_water_renewal").is_none());
        assert_ne!(r2["final_state_blake3"], whole["final_state_blake3"]);

        let from = |profile: Option<PhysicsProfile>, tag: &str| {
            let b = RunWorldArgs {
                seed: None,
                from: Some(one.0.join("checkpoints").join(ckpt_name(200))),
                profile,
                ..args(264)
            };
            finish(&b, &TempDir::new(tag).0)
        };
        let kept = from(None, "renew_kept");
        assert_eq!(kept["physics"]["profile"], json!("v21-r3"));
        let mut w = World::new_with_profile(20_261_224, PhysicsProfile::V21R3).unwrap();
        w.advance(264).unwrap();
        assert_eq!(kept["final_state_blake3"], json!(w.hash().unwrap()));
        let ended = from(Some(PhysicsProfile::V21R2), "renew_ended");
        assert_eq!(ended["physics"]["profile"], json!("v21-r2"));
        assert_ne!(ended["final_state_blake3"], kept["final_state_blake3"]);
    }

    #[test]
    fn mutation_rate_is_applied_recorded_and_kept_on_resume() {
        let (one, two) = (TempDir::new("rate"), TempDir::new("rate_cut"));
        let mut a = args(200);
        a.mutation_rate = Some(0.2);
        let whole = finish(&a, &one.0);
        assert_eq!(whole["physics"]["switches"]["mutation_rate"], json!(0.2));
        assert!(run(&a, &two.0, engine("a"), Some(100)).unwrap().is_none());
        let cut = run(&a, &two.0, engine("a"), None).unwrap().unwrap();
        assert_eq!(cut["final_state_blake3"], whole["final_state_blake3"]);
        assert_ne!(finish(&args(200), &TempDir::new("rate_default").0)["final_state_blake3"], whole["final_state_blake3"]);
        let parts = &whole["final_sample"]["swim_parts"];
        let chain = ["grown_free", "muscle", "nerve", "drive", "strokes"].map(|k| parts[k].as_u64().unwrap());
        assert!(chain.windows(2).all(|p| p[0] >= p[1]), "{chain:?}");
    }

    /// A saved world goes on with its own rate and energy level, also when the profile is named again.
    #[test]
    fn a_named_profile_keeps_the_rate_and_energy_of_the_file() {
        let (one, two) = (TempDir::new("own_rate"), TempDir::new("own_rate_direct"));
        let with = |until| RunWorldArgs { mutation_rate: Some(0.2), photon_ratio: Some(3.5), ..args(until) };
        finish(&with(100), &one.0);
        let direct = finish(&with(200), &two.0);
        let on = RunWorldArgs {
            seed: None,
            from: Some(one.0.join("checkpoints").join(ckpt_name(100))),
            ..args(200)
        };
        let on = finish(&on, &TempDir::new("own_rate_on").0);
        assert_eq!(on["physics"]["switches"]["mutation_rate"], json!(0.2));
        assert_eq!(on["final_state_blake3"], direct["final_state_blake3"]);
    }

    /// Extending a finished run gives the files of one that went there directly.
    #[test]
    fn extended_run_equals_uninterrupted_one() {
        let (one, two) = (TempDir::new("direct"), TempDir::new("extended"));
        let whole = finish(&args(300), &one.0);
        // 0 is the start, 100 is on neither schedule, 160 only on the sample schedule.
        for until in [0, 100, 160] {
            let part = finish(&args(until), &two.0);
            assert_eq!(part["final_sample"]["tick"], json!(until));
            assert_eq!(part["final_scores"]["tick"], json!(until));
        }
        assert!(run(&args(300), &two.0, engine("a"), Some(170)).unwrap().is_none());
        assert!(!two.0.join(SUMMARY).exists());
        // Back to the old end: its last lines return.
        let back = finish(&args(160), &two.0);
        assert_eq!(back["final_sample"]["tick"], json!(160));
        assert_eq!(back["final_scores"]["tick"], json!(160));
        assert!(run(&args(300), &two.0, engine("a"), Some(290)).unwrap().is_none());
        let cut = finish(&args(300), &two.0);
        assert_eq!(whole["final_state_blake3"], cut["final_state_blake3"]);
        assert_eq!(lines(&one.0), lines(&two.0));
    }

    /// The start state differs between two engines, as after a change to the world's setup.
    #[test]
    fn accepted_engine_change_replaces_the_start_hash() {
        let dir = TempDir::new("start_hash");
        let a = args(400);
        assert!(run(&a, &dir.0, engine("a"), Some(70)).unwrap().is_none());
        // This process has one engine, so the hash engine "a" would have built is written here.
        let path = dir.0.join(MANIFEST);
        let mut m: Manifest = read_json(&path).unwrap();
        let built = std::mem::replace(&mut m.identity.start_state_blake3, "old".to_string());
        write_json(&path, &m).unwrap();
        let err = run(&a, &dir.0, engine("a"), Some(80)).unwrap_err().to_string();
        assert!(err.contains("start state hash"), "{err}");

        let ok = RunWorldArgs { allow_engine_change: true, ..a.clone() };
        assert!(run(&ok, &dir.0, engine("b"), Some(140)).unwrap().is_none());
        // Two later resumes by the accepted engine, without the flag.
        assert!(run(&a, &dir.0, engine("b"), Some(200)).unwrap().is_none());
        let s = run(&a, &dir.0, engine("b"), None).unwrap().unwrap();
        assert_eq!(s["identity"]["start_state_blake3"], json!(built));
        let m: Manifest = read_json(&path).unwrap();
        assert_eq!(m.identity.start_state_blake3, built);
        assert_eq!(m.engine_changes.len(), 1);
        let c = &m.engine_changes[0];
        assert_eq!(c.at_tick, 64);
        assert_eq!(c.from_start_state_blake3.as_deref(), Some("old"));
        assert_eq!(c.to_start_state_blake3.as_ref(), Some(&built));
        // The same engine with another start state is still refused.
        let mut m = m;
        m.identity.start_state_blake3 = "other".to_string();
        write_json(&path, &m).unwrap();
        assert!(run(&a, &dir.0, engine("b"), None).is_err());
    }

    #[test]
    fn unusable_checkpoints_stop_the_run_and_keep_its_files() {
        let dir = TempDir::new("none_loads");
        let a = args(300);
        assert!(run(&a, &dir.0, engine("a"), Some(200)).unwrap().is_none());
        let ckpts = dir.0.join("checkpoints");
        for tick in [128, 192] {
            fs::write(ckpts.join(ckpt_name(tick)), b"damaged").unwrap();
        }
        let before = fs::read(dir.0.join(SERIES)).unwrap();
        for _ in 0..2 {
            let err = run(&a, &dir.0, engine("a"), None).unwrap_err().to_string();
            assert!(err.contains("none can be used"), "{err}");
            assert_eq!(fs::read(dir.0.join(SERIES)).unwrap(), before);
        }
        for tick in [128, 192] {
            fs::remove_file(ckpts.join(ckpt_name(tick))).unwrap();
        }
        let err = run(&a, &dir.0, engine("a"), None).unwrap_err().to_string();
        assert!(err.contains("had checkpoints"), "{err}");
        assert_eq!(fs::read(dir.0.join(SERIES)).unwrap(), before);
    }

    #[test]
    fn missing_or_damaged_note_leaves_the_checkpoint_usable() {
        let (one, two) = (TempDir::new("notes"), TempDir::new("no_note"));
        let a = args(300);
        let whole = finish(&a, &one.0);
        assert!(run(&a, &two.0, engine("a"), Some(150)).unwrap().is_none());
        let note = two.0.join("checkpoints/tick_000000128.json");
        fs::remove_file(&note).unwrap();
        assert!(run(&a, &two.0, engine("a"), Some(200)).unwrap().is_none());
        assert!(note.exists(), "the note is written again");
        fs::write(two.0.join("checkpoints/tick_000000192.json"), b"{").unwrap();
        let cut = finish(&a, &two.0);
        let from = |i: usize| cut["provenance"]["sessions"][i]["from_tick"].clone();
        assert_eq!((from(1), from(2)), (json!(128), json!(192)));
        assert!(cut["timing"]["step_s"].as_f64().unwrap() > 0.0);
        assert_eq!(whole["final_state_blake3"], cut["final_state_blake3"]);
        assert_eq!(lines(&one.0), lines(&two.0));
        assert!(!fs::read_dir(two.0.join("checkpoints"))
            .unwrap()
            .any(|e| e.unwrap().path().extension().is_some_and(|x| x == "invalid")));
    }

    #[test]
    fn source_of_an_older_format_is_recorded() {
        let dir = TempDir::new("old_format");
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../world-server/tests/fixtures/real_v9_fcd29af.gnsz");
        let a = RunWorldArgs { seed: None, from: Some(src), profile: None, ..args(12_936) };
        let s = finish(&a, &dir.0);
        let m: Manifest = read_json(&dir.0.join(MANIFEST)).unwrap();
        let source = m.source.unwrap();
        assert_eq!(source.format_version, 9);
        assert!(source.loader_notes.join("\n").contains("GNSC v9"));
        let missing = &source.physics_not_stored_in_file;
        assert!(missing.iter().any(|f| f == "use_funded_target_slew"), "{missing:?}");
        assert!(missing.iter().any(|f| f == "strain_cap"), "{missing:?}");
        assert_eq!(s["source"], json!(source));
    }
}
