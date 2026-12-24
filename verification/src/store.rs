//! Files of the commands that survive interruptions: atomic writes, world checkpoints with a
//! note beside each, the directory lock and the identity of the build.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sim_world::World;
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};
use world_server::history::{pack, unpack_with_provenance};

/// Build that steps the world. `binary_blake3` is its identity. Commit and dirty state were
/// recorded by the build script, so they describe the sources of the binary, not the worktree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Engine {
    pub binary_blake3: String,
    #[serde(default)]
    pub build_commit: Option<String>,
    #[serde(default)]
    pub build_dirty: Option<bool>,
    /// Fields of records written by earlier builds, kept as they were.
    #[serde(flatten)]
    pub earlier_fields: Map<String, Value>,
}

impl Engine {
    pub fn current() -> Result<Self> {
        let exe = std::env::current_exe()?;
        let commit = env!("GENESIS_BUILD_COMMIT");
        Ok(Self {
            binary_blake3: blake3::hash(&fs::read(&exe)?).to_hex().to_string(),
            build_commit: (!commit.is_empty()).then(|| commit.to_string()),
            build_dirty: env!("GENESIS_BUILD_DIRTY").parse().ok(),
            earlier_fields: Map::new(),
        })
    }
}

pub fn sync_dir(dir: &Path) -> Result<()> {
    // Windows cannot open a directory as a file.
    if cfg!(unix) {
        File::open(dir)?.sync_all()?;
    }
    Ok(())
}

/// Temp file, fsync, rename, fsync of the directory: the final name holds old or new, never half.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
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

pub fn write_json(path: &Path, v: &impl Serialize) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(v)?)
}

pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

/// Exclusive use of `dir`. Released by the kernel when the process dies, so a kill never leaves
/// a stale lock.
pub fn lock_dir(dir: &Path, command: &str) -> Result<File> {
    fs::create_dir_all(dir)?;
    let lock = File::create(dir.join("run.lock"))?;
    if lock.try_lock().is_err() {
        bail!("another {command} is using {}", dir.display());
    }
    Ok(lock)
}

/// Written beside each checkpoint, before it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointNote {
    pub tick: u64,
    pub state_blake3: String,
    pub file_blake3: String,
    pub step_s: f64,
    pub wall_s: f64,
    /// What a command keeps besides the world.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub extra: Value,
}

/// A checkpoint whose contents were verified.
pub struct Loaded {
    pub world: World,
    pub file_blake3: String,
    pub state_blake3: String,
    /// `None` when the note is missing or unreadable. The checkpoint itself is intact.
    pub note: Option<CheckpointNote>,
}

pub fn ckpt_name(tick: u64) -> String {
    format!("tick_{tick:09}.gnsz")
}

fn note_path(ckpt: &Path) -> PathBuf {
    ckpt.with_extension("json")
}

/// Checkpoints in `dir`, newest first.
pub fn list_checkpoints(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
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

/// Saves the world, then deletes all but the last two checkpoints and those `keep` names.
pub fn save_checkpoint(
    dir: &Path,
    w: &World,
    (step_s, wall_s): (f64, f64),
    extra: Value,
    keep: impl Fn(u64) -> bool,
) -> Result<()> {
    let (state_blake3, bytes) = pack(w)?;
    let path = dir.join(ckpt_name(w.tick));
    let note = CheckpointNote {
        tick: w.tick,
        state_blake3,
        file_blake3: blake3::hash(&bytes).to_hex().to_string(),
        step_s,
        wall_s,
        extra,
    };
    write_json(&note_path(&path), &note)?;
    write_atomic(&path, &bytes)?;
    let saved: Vec<u64> = list_checkpoints(dir)?.iter().map(|c| c.0).collect();
    for tick in expired(&saved, keep) {
        remove_checkpoint(&dir.join(ckpt_name(tick)))?;
    }
    Ok(())
}

pub fn remove_checkpoint(path: &Path) -> Result<()> {
    fs::remove_file(path)?;
    let note = note_path(path);
    if note.exists() {
        fs::remove_file(note)?;
    }
    Ok(())
}

/// Ticks to delete, given all saved ticks newest first.
fn expired(ticks: &[u64], keep: impl Fn(u64) -> bool) -> Vec<u64> {
    ticks.iter().copied().skip(2).filter(|&t| !keep(t)).collect()
}

/// Loads one checkpoint. The file carries a digest of its own state, so it can be verified
/// without the note; a note that is there must agree with it.
pub fn load_checkpoint(path: &Path) -> Result<Loaded> {
    let bytes = fs::read(path)?;
    let u = unpack_with_provenance(&bytes)?;
    let file_blake3 = blake3::hash(&bytes).to_hex().to_string();
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    ensure!(
        name == ckpt_name(u.world.tick),
        "file holds tick {}",
        u.world.tick
    );
    let note = match read_json::<CheckpointNote>(&note_path(path)) {
        Ok(n) => {
            ensure!(
                n.tick == u.world.tick
                    && n.file_blake3 == file_blake3
                    && n.state_blake3 == u.source_blake3,
                "checkpoint and note disagree"
            );
            Some(n)
        }
        Err(e) => {
            eprintln!("[checkpoint] {} is intact, its note is not: {e:#}", path.display());
            None
        }
    };
    Ok(Loaded {
        world: u.world,
        file_blake3,
        state_blake3: u.source_blake3,
        note,
    })
}

/// Newest checkpoint that loads and passes `accept`, or `None` when there never was one.
/// Damaged newer ones are renamed to `*.invalid` and kept as evidence. When checkpoints exist
/// but none can be used this is an error, so the caller never starts over what it cannot read.
pub fn newest_valid(
    dir: &Path,
    accept: impl Fn(&Loaded) -> Result<()>,
) -> Result<Option<Loaded>> {
    let mut problems = Vec::new();
    let mut damaged: Vec<PathBuf> = Vec::new();
    for (_, path) in list_checkpoints(dir)? {
        match load_checkpoint(&path) {
            Ok(found) => match accept(&found) {
                Ok(()) => {
                    for p in &damaged {
                        mark_invalid(p)?;
                    }
                    for p in &problems {
                        eprintln!("[checkpoint] skipped {p}");
                    }
                    return Ok(Some(found));
                }
                Err(e) => problems.push(format!("{}: {e:#}", path.display())),
            },
            Err(e) => {
                problems.push(format!("{}: {e:#}", path.display()));
                damaged.push(path);
            }
        }
    }
    for e in fs::read_dir(dir)? {
        let path = e?.path();
        if path.extension().is_some_and(|x| x == "invalid") {
            problems.push(format!("{}: found damaged earlier", path.display()));
        }
    }
    ensure!(
        problems.is_empty(),
        "{} holds checkpoints but none can be used, so nothing was changed:\n  {}",
        dir.display(),
        problems.join("\n  ")
    );
    Ok(None)
}

fn mark_invalid(path: &Path) -> Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    fs::rename(path, path.with_file_name(format!("{name}.invalid")))?;
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub struct TempDir(pub PathBuf);
    impl TempDir {
        pub fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!("genesis_{name}_{}", std::process::id()));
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

    #[test]
    fn keeps_last_two_and_named_ticks() {
        let every_40k = |t: u64| t % 40_000 == 0;
        assert_eq!(
            expired(&[90_112, 81_920, 80_000, 73_728, 40_000], every_40k),
            [73_728]
        );
        assert_eq!(expired(&[90_112, 81_920, 80_000], |_| false), [80_000]);
        assert_eq!(expired(&[8_192], every_40k), [0u64; 0]);
    }

    /// The build script ran in this repository, so the commit it saw must be a real one.
    #[test]
    fn engine_records_the_build_not_the_worktree() {
        let e = Engine::current().unwrap();
        assert_eq!(e.binary_blake3.len(), 64);
        if let Some(c) = &e.build_commit {
            assert!(c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()), "{c}");
            assert!(e.build_dirty.is_some());
        }
        // A record of an earlier build keeps the fields it was written with.
        let old = serde_json::json!({
            "binary_blake3": "a", "git_commit": "b", "git_dirty": true
        });
        let read: Engine = serde_json::from_value(old).unwrap();
        assert_eq!((&read.build_commit, read.build_dirty), (&None, None));
        let again = serde_json::to_value(&read).unwrap();
        assert_eq!(again["git_commit"], "b");
        assert_eq!(again["git_dirty"], true);
    }
}
