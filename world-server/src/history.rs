//! Immutable snapshots plus transactional tick batches, Tier-1 globe frames,
//! and coalescent SQLite phylogeny persistence. The advertised head advances
//! only after the time series and its replay information reach WAL.
use crate::jobs::Stop;
use anyhow::{ensure, Context, Result};
use bincode::Options;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sim_world::{PhysicalProbeKind, World};
use std::{io::Read, path::Path, time::Duration};

/// Form of a full copy as this server writes it.
pub const FORMAT: u32 = 15;
const LEGACY_FORMAT_V14: u32 = 14;
const LEGACY_FORMAT_V13: u32 = 13;
const LEGACY_FORMAT_V12: u32 = 12;
const LEGACY_FORMAT_V11: u32 = 11;
const LEGACY_FORMAT_V9: u32 = 9;
const LEGACY_FORMAT_V8: u32 = 8;
const LEGACY_FORMAT_V7: u32 = 7;
const LEGACY_FORMAT_V6: u32 = 6;
const LEGACY_FORMAT_V5: u32 = 5;
const LEGACY_FORMAT_V4: u32 = 4;
const LEGACY_FORMAT_V3: u32 = 3;
const MAX_STATE: u64 = 256 * 1024 * 1024;

#[derive(Clone)]
pub struct UnpackedWorld {
    pub world: World,
    pub format_version: u32,
    pub provenance_notes: Vec<String>,
    pub source_blake3: String,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PoseSample {
    pub id: u64,
    pub cell: u16,
    pub nodes: u8,
    pub pos: [f32; 3],
    pub heading: f32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Trace {
    pub tick: u64,
    pub par: f64,
    pub temperature_k: f64,
    pub sea_level_m: f64,
    #[serde(default)]
    pub pose_count: u8,
    #[serde(default)]
    pub poses: [PoseSample; 16],
}
impl Trace {
    pub fn observe(w: &World) -> Self {
        let mut poses = [PoseSample::default(); 16];
        let mut count = 0usize;
        for o in w.life.organisms.iter().take(16) {
            poses[count] = PoseSample {
                id: o.id,
                cell: (o.cell % 2562) as u16,
                nodes: o.nodes.min(255) as u8,
                pos: [o.position[0] as f32, o.position[1] as f32, o.position[2] as f32],
                heading: o.heading_rad as f32,
            };
            count += 1;
        }
        Self {
            tick: w.tick,
            par: w.geo.par(w.tick),
            temperature_k: w.geo.temperature_k(),
            sea_level_m: w.geo.sea_level_m(w.tick),
            pose_count: count as u8,
            poses,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhylogenyRow {
    pub id: u64,
    pub parent_a: u64,
    pub parent_b: u64,
    pub birth_tick: u64,
    pub generation: u32,
    pub genome_hash: String,
}

/// Something a person did to a world. It is stored with the tick it was done at, before it is done,
/// and every replay does it again: after that tick was computed and before the next one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub tick: u64,
    pub kind: PhysicalProbeKind,
    pub cell: usize,
    pub magnitude: f64,
}
impl Change {
    /// A world that fails its audit afterwards is marked as faulted and takes no further step.
    fn apply(&self, w: &mut World) -> Result<()> {
        w.apply_physical_probe(self.cell, self.kind, self.magnitude)
            .map_err(anyhow::Error::msg)?;
        w.audit().map_err(|e| {
            w.faulted = true;
            anyhow::Error::msg(e)
        })
    }
}
const PROBES: [(PhysicalProbeKind, &str); 3] = [
    (PhysicalProbeKind::NutrientPulse, "nutrient-pulse"),
    (PhysicalProbeKind::AcousticPulse, "acoustic-pulse"),
    (PhysicalProbeKind::ThermalPulse, "thermal-pulse"),
];

/// Full copies kept by the option that thins them out, besides the first one.
const COPIES_KEPT: usize = 32;
const COPY_KEPT_EVERY: u64 = 65_536;

/// Which of the stored copies, oldest first, the option removes: all but the first, the newest 32 and
/// every 65,536th tick. A removed state can still be computed from the copy before it.
pub fn spare_copies(copies: &[u64]) -> impl Iterator<Item = u64> + '_ {
    let old = copies.len().saturating_sub(COPIES_KEPT);
    copies[..old].iter().copied().skip(1).filter(|t| t % COPY_KEPT_EVERY != 0)
}

/// Removes full copies on a connection of its own, one at a time so that no commit waits long.
pub fn drop_copies(path: &Path, id: u32, ticks: &[u64]) -> Result<()> {
    if ticks.is_empty() {
        return Ok(());
    }
    let db = Connection::open(path)?;
    db.busy_timeout(Duration::from_secs(10))?;
    for t in ticks {
        db.execute("DELETE FROM snapshots WHERE world=?1 AND tick=?2", params![id, t])?;
    }
    Ok(())
}

fn codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(MAX_STATE)
        .reject_trailing_bytes()
}

/// Each writer owns one compressor and pre-allocated reusable zero-faulted buffers per record shape
/// so repeated snapshots/chunks/globe frames allocate zero heap memory across multi-hour soaks.
struct RecordEncoder {
    raw: Vec<u8>,
    compressed: Vec<u8>,
    envelope: Vec<u8>,
    codec: zstd::bulk::Compressor<'static>,
}
impl RecordEncoder {
    fn new(level: i32, cap: usize) -> Result<Self> {
        let bound = zstd::zstd_safe::compress_bound(cap);
        let mut raw = vec![0u8; cap];
        let mut compressed = vec![0u8; bound];
        let mut envelope = vec![0u8; 48 + bound];
        // Pre-fault pages cleanly at startup before steady-state RSS measurement begins.
        raw.clear();
        compressed.clear();
        envelope.clear();
        Ok(Self {
            raw,
            compressed,
            envelope,
            codec: zstd::bulk::Compressor::new(level)?,
        })
    }
    fn encode<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<&[u8]> {
        self.raw.clear();
        codec().serialize_into(&mut self.raw, value)?;
        self.compressed.clear();
        let bound = zstd::zstd_safe::compress_bound(self.raw.len());
        if self.compressed.capacity() < bound {
            self.compressed.reserve(bound - self.compressed.capacity());
        }
        self.codec
            .compress_to_buffer(&self.raw, &mut self.compressed)?;
        Ok(&self.compressed)
    }
    fn snapshot_ref(&mut self, w: &World) -> Result<(String, &[u8])> {
        ensure!(
            !w.patho.legacy_truncating_salvage,
            "cannot pack diagnostic legacy_truncating_salvage world"
        );
        w.audit().map_err(anyhow::Error::msg)?;
        self.encode(w)?;
        let hash = blake3::hash(&self.raw);
        self.envelope.clear();
        let need = 48 + self.compressed.len();
        if self.envelope.capacity() < need {
            self.envelope.reserve(need - self.envelope.capacity());
        }
        self.envelope.extend_from_slice(b"GNSC");
        self.envelope.extend_from_slice(&FORMAT.to_le_bytes());
        self.envelope
            .extend_from_slice(&(self.raw.len() as u64).to_le_bytes());
        self.envelope.extend_from_slice(hash.as_bytes());
        self.envelope.extend_from_slice(&self.compressed);
        Ok((hash.to_hex().to_string(), &self.envelope))
    }
    fn snapshot(&mut self, w: &World) -> Result<(String, Vec<u8>)> {
        let (h, slice) = self.snapshot_ref(w)?;
        Ok((h, slice.to_vec()))
    }
}

struct WriteBuffers {
    snapshot: RecordEncoder,
    trace: RecordEncoder,
    globe: RecordEncoder,
    last_phylogeny_id: std::collections::BTreeMap<u32, u64>,
    commits_since_checkpoint: u64,
}
impl WriteBuffers {
    fn new() -> Result<Self> {
        Ok(Self {
            snapshot: RecordEncoder::new(3, 12 << 20)?,
            trace: RecordEncoder::new(1, 256 << 10)?,
            globe: RecordEncoder::new(1, 128 << 10)?,
            last_phylogeny_id: std::collections::BTreeMap::new(),
            commits_since_checkpoint: 0,
        })
    }
}

/// The form of a file with a full copy, from its first bytes.
pub fn format_of(file: &Path) -> Result<u32> {
    let mut head = [0; 8];
    std::fs::File::open(file)?.read_exact(&mut head)?;
    ensure!(&head[..4] == b"GNSC", "not a full copy");
    Ok(u32::from_le_bytes(head[4..].try_into()?))
}

/// Whether this server can load a full copy of that form.
pub fn opens(version: u32) -> bool {
    const LEGACY: [u32; 11] = [
        LEGACY_FORMAT_V14,
        LEGACY_FORMAT_V13,
        LEGACY_FORMAT_V12,
        LEGACY_FORMAT_V11,
        LEGACY_FORMAT_V9,
        LEGACY_FORMAT_V8,
        LEGACY_FORMAT_V7,
        LEGACY_FORMAT_V6,
        LEGACY_FORMAT_V5,
        LEGACY_FORMAT_V4,
        LEGACY_FORMAT_V3,
    ];
    version == FORMAT || LEGACY.contains(&version)
}

pub fn pack(w: &World) -> Result<(String, Vec<u8>)> {
    RecordEncoder::new(3, 1 << 20)?.snapshot(w)
}

pub fn unpack_with_provenance(data: &[u8]) -> Result<UnpackedWorld> {
    ensure!(
        data.len() >= 48 && &data[..4] == b"GNSC",
        "invalid checkpoint"
    );
    let version = u32::from_le_bytes(data[4..8].try_into()?);
    ensure!(opens(version), "unsupported checkpoint version");
    let n = u64::from_le_bytes(data[8..16].try_into()?);
    ensure!(n <= MAX_STATE, "checkpoint exceeds allocation limit");
    let mut raw = Vec::with_capacity(n as usize);
    zstd::stream::read::Decoder::new(&data[48..])?
        .take(n + 1)
        .read_to_end(&mut raw)?;
    let raw_hash = blake3::hash(&raw);
    ensure!(
        raw.len() == n as usize && raw_hash.as_bytes() == &data[16..48],
        "checkpoint length or digest mismatch"
    );
    let (mut world, mut provenance_notes) = match version {
        FORMAT => (codec().deserialize::<World>(&raw)?, Vec::new()),
        LEGACY_FORMAT_V14 => {
            let legacy: sim_world::legacy_v14::WorldV14 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V13 => {
            let legacy: sim_world::legacy_v13::WorldV13 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V12 => {
            let legacy: sim_world::legacy_v12::WorldV12 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V11 => {
            let legacy: sim_world::legacy_v11::WorldV11 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V9 => {
            let legacy: sim_world::legacy_v9::WorldV9 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V8 => {
            let legacy: sim_world::legacy_v8::WorldV8 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V7 => {
            let legacy: sim_world::legacy_v7::WorldV7 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V6 => {
            let legacy: sim_world::legacy_v6::WorldV6 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V5 => {
            let legacy: sim_world::legacy_v5::WorldV5 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V4 => {
            let legacy: sim_world::legacy_v4::WorldV4 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        LEGACY_FORMAT_V3 => {
            let legacy: sim_world::legacy_v3::WorldV3 = codec().deserialize(&raw)?;
            legacy.into_world_with_provenance()
        }
        _ => unreachable!(),
    };
    if version != FORMAT {
        let stripped_modal = world.life.sanitize_modal_ownership();
        if stripped_modal > 0 {
            provenance_notes.push(format!(
                "sanitized {stripped_modal} unanchored modal_sway record(s) on load"
            ));
        }
    }
    world.audit().map_err(anyhow::Error::msg)?;
    Ok(UnpackedWorld {
        world,
        format_version: version,
        provenance_notes,
        source_blake3: raw_hash.to_hex().to_string(),
    })
}

pub fn unpack(data: &[u8]) -> Result<World> {
    Ok(unpack_with_provenance(data)?.world)
}

pub struct History {
    db: Connection,
    writer: Option<WriteBuffers>,
}
impl History {
    pub fn open(path: &Path) -> Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(10))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON; PRAGMA cache_size=-256; PRAGMA mmap_size=0; PRAGMA wal_autocheckpoint=256;
 CREATE TABLE IF NOT EXISTS worlds(id INTEGER PRIMARY KEY,head INTEGER NOT NULL,origin INTEGER NOT NULL,name TEXT UNIQUE NOT NULL,quarantined TEXT);
 CREATE TABLE IF NOT EXISTS snapshots(world INTEGER NOT NULL REFERENCES worlds(id),tick INTEGER NOT NULL,digest TEXT NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,tick));
 CREATE TABLE IF NOT EXISTS chunks(world INTEGER NOT NULL REFERENCES worlds(id),first INTEGER NOT NULL,last INTEGER NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,first));
 CREATE TABLE IF NOT EXISTS globe_frames(world INTEGER NOT NULL REFERENCES worlds(id),tick INTEGER NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,tick));
 CREATE TABLE IF NOT EXISTS phylogeny(world INTEGER NOT NULL REFERENCES worlds(id),id INTEGER NOT NULL,parent_a INTEGER NOT NULL,parent_b INTEGER NOT NULL,birth_tick INTEGER NOT NULL,generation INTEGER NOT NULL,genome_hash TEXT NOT NULL,PRIMARY KEY(world,id));
 CREATE TABLE IF NOT EXISTS changes(world INTEGER NOT NULL REFERENCES worlds(id),tick INTEGER NOT NULL,n INTEGER NOT NULL,kind TEXT NOT NULL,cell INTEGER NOT NULL,magnitude REAL NOT NULL,PRIMARY KEY(world,tick,n));
 CREATE INDEX IF NOT EXISTS chunks_last ON chunks(world,last);
 CREATE INDEX IF NOT EXISTS phylo_tick ON phylogeny(world,birth_tick);",
        )?;
        Ok(Self {
            db,
            writer: Some(WriteBuffers::new()?),
        })
    }

    pub fn reader(path: &Path) -> Result<Self> {
        let db = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.busy_timeout(Duration::from_secs(10))?;
        db.execute_batch("PRAGMA cache_size=-128; PRAGMA mmap_size=0;")?;
        Ok(Self { db, writer: None })
    }

    pub fn create(&mut self, id: u32, name: &str, w: &World) -> Result<()> {
        let writer = self.writer.as_mut().context("read-only database")?;
        let (h, b) = writer.snapshot.snapshot_ref(w)?;
        let globe_bytes = writer.globe.encode(&crate::globe::Globe::capture(w))?;
        let t = self.db.transaction()?;
        t.execute(
            "INSERT INTO worlds(id,head,origin,name) VALUES(?1,?2,?2,?3)",
            params![id, w.tick, name],
        )?;
        t.execute(
            "INSERT INTO snapshots VALUES(?1,?2,?3,?4)",
            params![id, w.tick, h, b],
        )?;
        t.execute(
            "INSERT INTO globe_frames VALUES(?1,?2,?3)",
            params![id, w.tick, globe_bytes],
        )?;
        {
            let mut stmt = t.prepare(
                "INSERT OR IGNORE INTO phylogeny(world,id,parent_a,parent_b,birth_tick,generation,genome_hash) VALUES(?1,?2,?3,?4,?5,?6,?7)",
            )?;
            let mut max_id = 0u64;
            for o in &w.life.organisms {
                stmt.execute(params![
                    id,
                    o.id as i64,
                    o.parent as i64,
                    o.second_parent as i64,
                    o.birth_tick as i64,
                    o.generation,
                    format!("{:016x}", o.genome_hash()),
                ])?;
                max_id = max_id.max(o.id);
            }
            for rec in &w.life.lineage_log {
                stmt.execute(params![
                    id,
                    rec.child_id as i64,
                    rec.parent_a as i64,
                    rec.parent_b as i64,
                    rec.birth_tick as i64,
                    rec.generation,
                    format!("{:016x}", rec.genome_hash),
                ])?;
                max_id = max_id.max(rec.child_id);
            }
            writer.last_phylogeny_id.insert(id, max_id);
        }
        t.commit()?;
        Ok(())
    }

    /// Prepares a reopened database for more commits to world `id` and returns its head.
    /// Restores the highest phylogeny id, which `commit` otherwise knows only from memory, so
    /// the rows written from here on are those an uninterrupted writer would have written.
    pub fn resume(&mut self, id: u32) -> Result<u64> {
        let head = self.head(id)?;
        let last: i64 = self.db.query_row(
            "SELECT COALESCE(MAX(id),0) FROM phylogeny WHERE world=?1",
            [id],
            |r| r.get(0),
        )?;
        let writer = self.writer.as_mut().context("read-only database")?;
        writer.last_phylogeny_id.insert(id, last as u64);
        Ok(head)
    }

    /// Digest of every row of every table in key order. Equal for two databases with the same
    /// contents, however their pages are laid out. Changes made by people count once there are any,
    /// so a history without them keeps the digest it had before they were stored.
    pub fn content_blake3(&self) -> Result<String> {
        let mut h = blake3::Hasher::new();
        for (table, key) in [
            ("worlds", "id"),
            ("snapshots", "world,tick"),
            ("chunks", "world,first"),
            ("globe_frames", "world,tick"),
            ("phylogeny", "world,id"),
            ("changes", "world,tick,n"),
        ] {
            if table == "changes" && !self.has_changes()? {
                continue;
            }
            h.update(table.as_bytes());
            let mut s = self
                .db
                .prepare(&format!("SELECT * FROM {table} ORDER BY {key}"))?;
            let columns = s.column_count();
            let mut rows = s.query([])?;
            while let Some(row) = rows.next()? {
                for c in 0..columns {
                    use rusqlite::types::ValueRef;
                    let mut put = |kind: u8, bytes: &[u8]| {
                        h.update(&[kind]);
                        h.update(&(bytes.len() as u64).to_le_bytes());
                        h.update(bytes);
                    };
                    match row.get_ref(c)? {
                        ValueRef::Null => put(0, &[]),
                        ValueRef::Integer(v) => put(1, &v.to_le_bytes()),
                        ValueRef::Real(v) => put(2, &v.to_le_bytes()),
                        ValueRef::Text(v) => put(3, v),
                        ValueRef::Blob(v) => put(4, v),
                    }
                }
            }
        }
        Ok(h.finalize().to_hex().to_string())
    }

    pub fn ids(&self) -> Result<Vec<(u32, String, u64, Option<String>)>> {
        let mut s = self
            .db
            .prepare("SELECT id,name,head,quarantined FROM worlds ORDER BY id")?;
        let r = s.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
        Ok(r.collect::<rusqlite::Result<_>>()?)
    }

    pub fn quarantine(&mut self, id: u32, reason: &str) -> Result<()> {
        ensure!(id != 0, "canonical world cannot be quarantined");
        self.db.execute(
            "UPDATE worlds SET quarantined=?2 WHERE id=?1",
            params![id, reason],
        )?;
        Ok(())
    }

    pub fn commit(&mut self, id: u32, w: &World, trace: &[Trace], snapshot: bool) -> Result<()> {
        ensure!(
            !w.patho.legacy_truncating_salvage,
            "cannot commit diagnostic legacy_truncating_salvage world"
        );
        let first = trace.first().context("empty tick batch")?.tick;
        ensure!(
            first > 0
                && trace.last().unwrap().tick == w.tick
                && trace.windows(2).all(|x| x[0].tick + 1 == x[1].tick),
            "discontinuous tick batch"
        );
        let writer = self.writer.as_mut().context("read-only database")?;
        let compressed = writer.trace.encode(trace)?;
        let snap = if snapshot {
            Some(writer.snapshot.snapshot_ref(w)?)
        } else {
            None
        };
        let need_globe = snapshot || first.saturating_sub(1) / 2048 != w.tick / 2048;
        let globe_bytes = if need_globe {
            Some(writer.globe.encode(&crate::globe::Globe::capture(w))?)
        } else {
            None
        };
        let prev_phylo = writer.last_phylogeny_id.get(&id).copied().unwrap_or(0);
        let mut new_max_phylo = prev_phylo;

        let tx = self.db.transaction()?;
        ensure!(
            tx.execute(
                "UPDATE worlds SET head=?2 WHERE id=?1 AND head=?3 AND quarantined IS NULL",
                params![id, w.tick, first - 1]
            )? == 1,
            "stale batch or quarantined world"
        );
        tx.execute(
            "INSERT INTO chunks VALUES(?1,?2,?3,?4)",
            params![id, first, w.tick, compressed],
        )?;
        if let Some((ref h, b)) = snap {
            tx.execute(
                "INSERT INTO snapshots VALUES(?1,?2,?3,?4)",
                params![id, w.tick, h, b],
            )?;
        }
        if let Some(gb) = globe_bytes {
            tx.execute(
                "INSERT INTO globe_frames VALUES(?1,?2,?3)",
                params![id, w.tick, gb],
            )?;
        }
        if !w.life.lineage_log.is_empty() {
            let mut stmt = tx.prepare_cached(
                "INSERT OR IGNORE INTO phylogeny(world,id,parent_a,parent_b,birth_tick,generation,genome_hash) VALUES(?1,?2,?3,?4,?5,?6,?7)",
            )?;
            for rec in &w.life.lineage_log {
                if rec.child_id > prev_phylo {
                    stmt.execute(params![
                        id,
                        rec.child_id as i64,
                        rec.parent_a as i64,
                        rec.parent_b as i64,
                        rec.birth_tick as i64,
                        rec.generation,
                        format!("{:016x}", rec.genome_hash),
                    ])?;
                    if rec.child_id > new_max_phylo {
                        new_max_phylo = rec.child_id;
                    }
                }
            }
        }
        tx.commit()?;
        writer.last_phylogeny_id.insert(id, new_max_phylo);
        writer.commits_since_checkpoint += 1;
        if writer.commits_since_checkpoint % 64 == 0 {
            let _ = self.db.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        }
        Ok(())
    }

    pub fn head(&self, id: u32) -> Result<u64> {
        Ok(self
            .db
            .query_row("SELECT head FROM worlds WHERE id=?1", [id], |r| r.get(0))?)
    }

    /// First stored copy of a world: its tick and digest.
    pub fn start(&self, id: u32) -> Result<(u64, String)> {
        Ok(self.db.query_row(
            "SELECT tick,digest FROM snapshots WHERE world=?1 ORDER BY tick LIMIT 1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?)
    }

    /// State hash of the copy stored at `tick`.
    pub fn digest(&self, id: u32, tick: u64) -> Result<String> {
        Ok(self.db.query_row(
            "SELECT digest FROM snapshots WHERE world=?1 AND tick=?2",
            params![id, tick],
            |r| r.get(0),
        )?)
    }

    /// Tick of the newest stored copy that is not later than `tick`.
    pub fn copy_before(&self, id: u32, tick: u64) -> Result<u64> {
        Ok(self.db.query_row(
            "SELECT tick FROM snapshots WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1",
            params![id, tick],
            |r| r.get(0),
        )?)
    }

    /// Ticks of all stored copies of a world, oldest first.
    pub fn copies(&self, id: u32) -> Result<Vec<u64>> {
        let mut s = self
            .db
            .prepare("SELECT tick FROM snapshots WHERE world=?1 ORDER BY tick")?;
        let r = s.query_map([id], |r| r.get(0))?;
        Ok(r.collect::<rusqlite::Result<_>>()?)
    }

    /// Stores a change at the head of a world and then makes it. A change that the world refuses, or
    /// that breaks it, is taken out again.
    pub fn change(&mut self, id: u32, w: &mut World, mut change: Change) -> Result<()> {
        change.tick = w.tick;
        let name = PROBES.iter().find(|p| p.0 == change.kind).expect("every kind has a name").1;
        let t = self.db.transaction()?;
        let stored = t.execute(
            "INSERT INTO changes SELECT id,head,(SELECT COUNT(*) FROM changes WHERE world=?1 AND tick=?2),?3,?4,?5
             FROM worlds WHERE id=?1 AND head=?2",
            params![id, w.tick, name, change.cell as i64, change.magnitude],
        )?;
        ensure!(stored == 1, "the world is not at the head of its history");
        t.commit()?;
        change.apply(w).inspect_err(|_| {
            let _ = self.db.execute(
                "DELETE FROM changes WHERE world=?1 AND tick=?2 AND n=(SELECT MAX(n) FROM changes WHERE world=?1 AND tick=?2)",
                params![id, w.tick],
            );
        })
    }

    /// Changes made at the ticks from `first` to `last`, in the order they were made.
    pub fn changes(&self, id: u32, first: u64, last: u64) -> Result<Vec<Change>> {
        if !self.has_changes()? {
            return Ok(vec![]);
        }
        let mut s = self.db.prepare(
            "SELECT tick,kind,cell,magnitude FROM changes WHERE world=?1 AND tick BETWEEN ?2 AND ?3 ORDER BY tick,n",
        )?;
        let rows = s.query_map(params![id, first, last], |r| {
            Ok((r.get(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?, r.get(3)?))
        })?;
        rows.map(|r| {
            let (tick, name, cell, magnitude) = r?;
            let kind = PROBES.iter().find(|p| p.1 == name).context("unknown change")?.0;
            Ok(Change {
                tick,
                kind,
                cell: cell as usize,
                magnitude,
            })
        })
        .collect()
    }

    /// A database written before changes were stored, and opened only for reading, has no table.
    fn has_changes(&self) -> Result<bool> {
        let table: bool = self.db.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='changes')",
            [],
            |r| r.get(0),
        )?;
        Ok(table
            && self
                .db
                .query_row("SELECT EXISTS(SELECT 1 FROM changes)", [], |r| r.get(0))?)
    }

    pub fn restore_with_provenance(&self, id: u32, tick: u64) -> Result<UnpackedWorld> {
        self.replay(id, tick, &Stop::default(), &mut |_| ())
    }

    /// State at `tick`, with the changes made at that tick: the one the next tick is computed from.
    /// `seen` gets the stored copy the replay starts from, and the world after each tick.
    fn replay(
        &self,
        id: u32,
        tick: u64,
        stop: &Stop,
        seen: &mut dyn FnMut(&World),
    ) -> Result<UnpackedWorld> {
        ensure!(tick <= self.head(id)?, "tick is beyond committed history");
        let (t, hash, body): (u64, String, Vec<u8>) = self.db.query_row(
            "SELECT tick,digest,body FROM snapshots WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1",
            params![id, tick],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let mut unpacked = unpack_with_provenance(&body)?;
        ensure!(
            unpacked.world.tick == t && unpacked.source_blake3 == hash,
            "indexed snapshot mismatch"
        );
        let world = &mut unpacked.world;
        seen(world);
        let mut changes = self.changes(id, t, tick)?.into_iter().peekable();
        loop {
            while let Some(c) = changes.next_if(|c| c.tick == world.tick) {
                c.apply(world).context("a stored change cannot be made again")?;
            }
            if world.tick == tick {
                break;
            }
            stop.check()?;
            world.step().map_err(anyhow::Error::msg)?;
            seen(world);
        }
        if tick > t {
            world.audit().map_err(anyhow::Error::msg)?;
            if unpacked.format_version < FORMAT {
                unpacked.provenance_notes.push(format!(
                    "Migrated legacy v{} snapshot from tick {} and replayed ticks {}..={} under v{} semantics",
                    unpacked.format_version,
                    t,
                    t + 1,
                    tick,
                    FORMAT
                ));
            }
        }
        Ok(unpacked)
    }

    pub fn restore(&self, id: u32, tick: u64) -> Result<World> {
        Ok(self.restore_with_provenance(id, tick)?.world)
    }

    /// Like `restore`, but the replay ends early when `stop` is set.
    pub fn restore_unless(&self, id: u32, tick: u64, stop: &Stop) -> Result<World> {
        Ok(self.replay(id, tick, stop, &mut |_| ())?.world)
    }

    /// Like `restore_unless`, and shows `seen` the stored copy it starts from and every tick after it.
    pub fn restore_seen(
        &self,
        id: u32,
        tick: u64,
        stop: &Stop,
        seen: &mut dyn FnMut(&World),
    ) -> Result<World> {
        Ok(self.replay(id, tick, stop, seen)?.world)
    }

    pub fn trace(&self, id: u32, tick: u64) -> Result<Trace> {
        match self.stored_trace(id, tick)? {
            Some(t) => Ok(t),
            None => Ok(Trace::observe(&self.restore(id, tick)?)),
        }
    }

    /// The stored observation of a tick. Only the tick a world was created at has none.
    pub fn stored_trace(&self, id: u32, tick: u64) -> Result<Option<Trace>> {
        ensure!(tick <= self.head(id)?, "tick is beyond committed history");
        let bytes: Option<Vec<u8>> = self
            .db
            .query_row(
                "SELECT body FROM chunks WHERE world=?1 AND last>=?2 AND first<=?2 ORDER BY last LIMIT 1",
                params![id, tick],
                |r| r.get(0),
            )
            .optional()?;
        let Some(bytes) = bytes else {
            return Ok(None);
        };
        let raw = zstd::bulk::decompress(&bytes, 1024 * 1024)?;
        let frames: Vec<Trace> = codec().deserialize(&raw)?;
        frames
            .into_iter()
            .find(|t| t.tick == tick)
            .context("tick absent from chunk")
            .map(Some)
    }

    pub fn globe(&self, id: u32, tick: u64) -> Result<crate::globe::Globe> {
        ensure!(tick <= self.head(id)?, "future globe frame");
        let r: Option<(u64, Vec<u8>)> = self
            .db
            .query_row(
                "SELECT tick,body FROM globe_frames WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1",
                params![id, tick],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        if let Some((t, b)) = r {
            crate::globe::Globe::read(t, &b)
        } else {
            Ok(crate::globe::Globe::capture(&self.restore(id, tick)?))
        }
    }

    pub fn phylogeny(&self, id: u32, limit: usize) -> Result<Vec<PhylogenyRow>> {
        let mut stmt = self.db.prepare(
            "SELECT id,parent_a,parent_b,birth_tick,generation,genome_hash FROM phylogeny WHERE world=?1 ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![id, limit.min(4096) as i64], |r| {
            Ok(PhylogenyRow {
                id: r.get::<_, i64>(0)? as u64,
                parent_a: r.get::<_, i64>(1)? as u64,
                parent_b: r.get::<_, i64>(2)? as u64,
                birth_tick: r.get::<_, i64>(3)? as u64,
                generation: r.get(4)?,
                genome_hash: r.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn birth(&self, id: u32, organism: u64) -> Result<Option<PhylogenyRow>> {
        let mut found = None;
        self.births_after(id, organism - 1, i64::MAX as u64, 1, |r| {
            found = Some(r).filter(|r| r.id == organism);
            Ok(())
        })?;
        Ok(found)
    }

    /// At most `most` births with an id above `after`, up to `last_tick`, in the order of their ids.
    pub fn births_after(
        &self,
        id: u32,
        after: u64,
        last_tick: u64,
        most: u64,
        mut row: impl FnMut(PhylogenyRow) -> Result<()>,
    ) -> Result<()> {
        // The plus keeps SQLite on the primary key, in whose order the rows are wanted.
        let mut s = self.db.prepare(
            "SELECT id,parent_a,parent_b,birth_tick,generation,genome_hash FROM phylogeny
             WHERE world=?1 AND id>?2 AND +birth_tick<=?3 ORDER BY id LIMIT ?4",
        )?;
        let most = most.min(i64::MAX as u64) as i64;
        let mut rows = s.query(params![id, after as i64, last_tick as i64, most])?;
        while let Some(r) = rows.next()? {
            row(PhylogenyRow {
                id: r.get::<_, i64>(0)? as u64,
                parent_a: r.get::<_, i64>(1)? as u64,
                parent_b: r.get::<_, i64>(2)? as u64,
                birth_tick: r.get::<_, i64>(3)? as u64,
                generation: r.get(4)?,
                genome_hash: r.get(5)?,
            })?;
        }
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        self.db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_tier_atomic_history() {
        let path =
            std::env::temp_dir().join(format!("genesis-history-{}.sqlite", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut db = History::open(&path).unwrap();
        let mut w = World::new(811).unwrap();
        db.create(0, "canonical", &w).unwrap();
        let mut batch = vec![];
        for _ in 0..2048 {
            w.step().unwrap();
            batch.push(Trace::observe(&w));
        }
        db.commit(0, &w, &batch, true).unwrap();
        assert!(db.commit(0, &w, &batch, true).is_err());
        assert_eq!(db.head(0).unwrap(), 2048);
        assert_eq!(db.globe(0, 2047).unwrap().tick, 0);
        let globe = db.globe(0, 2048).unwrap();
        let site = w.geo.site(4, w.tick).unwrap();
        assert!((globe.elevation_mm[4] as f64 / 1000.0 - site.elevation_m).abs() <= 0.000501);
        assert!(
            (globe.temperature_centikelvin[4] as f64 / 100.0 - site.temperature_k).abs() <= 0.00501
        );
        assert_eq!(db.trace(0, 1955).unwrap(), batch[1954]);
        assert_eq!(db.restore(0, 2048).unwrap().hash(), w.hash());
        assert!(db.restore(0, 2049).is_err());
        assert!(!db.phylogeny(0, 128).unwrap().is_empty());
        db.flush().unwrap();
        drop(db);
        let _ = std::fs::remove_file(&path);
    }

    /// A database reopened between batches ends with the rows of one written in one go.
    #[test]
    fn resumed_history_holds_the_rows_of_an_uninterrupted_one() {
        let dir = std::env::temp_dir().join(format!("genesis-resume-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (one, two) = (dir.join("one.sqlite"), dir.join("two.sqlite"));
        let mut w = World::new(811).unwrap();
        let mut whole = History::open(&one).unwrap();
        whole.create(0, "canonical", &w).unwrap();
        History::open(&two).unwrap().create(0, "canonical", &w).unwrap();
        for batch in 1..=6u64 {
            let mut trace = vec![];
            for _ in 0..512 {
                w.step().unwrap();
                trace.push(Trace::observe(&w));
            }
            whole.commit(0, &w, &trace, batch % 3 == 0).unwrap();
            let mut cut = History::open(&two).unwrap();
            assert_eq!(cut.resume(0).unwrap(), w.tick - 512);
            let mark = cut.writer.as_ref().unwrap().last_phylogeny_id[&0];
            cut.commit(0, &w, &trace, batch % 3 == 0).unwrap();
            let marks = [&whole, &cut].map(|h| h.writer.as_ref().unwrap().last_phylogeny_id[&0]);
            assert_eq!(marks[0], marks[1]);
            assert!(batch < 6 || marks[1] > mark, "births are part of the test");
        }
        let cut = History::reader(&two).unwrap();
        assert_eq!(whole.content_blake3().unwrap(), cut.content_blake3().unwrap());
        whole.quarantine(0, "x").unwrap_err();
        whole.db.execute("UPDATE worlds SET name='other'", []).unwrap();
        assert_ne!(whole.content_blake3().unwrap(), cut.content_blake3().unwrap());
        assert!(whole.resume(1).is_err());
        drop((whole, cut));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v1_checkpoint_header_is_rejected_with_unsupported_version() {
        for bad_ver in [1u32, 2u32, 10u32, 16u32] {
            let mut bad = Vec::with_capacity(64);
            bad.extend_from_slice(b"GNSC");
            bad.extend_from_slice(&bad_ver.to_le_bytes());
            bad.extend_from_slice(&0u64.to_le_bytes());
            bad.extend_from_slice(&[0u8; 32]);
            let err = match unpack(&bad) {
                Ok(_) => panic!("expected v{bad_ver} checkpoint rejection"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("unsupported checkpoint version"),
                "unexpected error for v{bad_ver}: {err}"
            );
        }
    }

    fn encode_envelope_for_test(version: u32, raw: &[u8]) -> Vec<u8> {
        let compressed = zstd::bulk::compress(raw, 3).unwrap();
        let hash = blake3::hash(raw);
        let mut env = Vec::with_capacity(48 + compressed.len());
        env.extend_from_slice(b"GNSC");
        env.extend_from_slice(&version.to_le_bytes());
        env.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        env.extend_from_slice(hash.as_bytes());
        env.extend_from_slice(&compressed);
        env
    }

    #[test]
    fn v8_pack_and_unpack_roundtrip_has_empty_provenance() {
        let mut w = World::new(811).unwrap();
        w.advance(32).unwrap();
        let (h, packed) = pack(&w).unwrap();
        assert_eq!(&packed[0..4], b"GNSC");
        assert_eq!(u32::from_le_bytes(packed[4..8].try_into().unwrap()), FORMAT);
        let unpacked = unpack_with_provenance(&packed).unwrap();
        assert_eq!(unpacked.format_version, FORMAT);
        assert!(unpacked.provenance_notes.is_empty());
        assert_eq!(unpacked.world.hash().unwrap(), w.hash().unwrap());
        assert_eq!(unpacked.world.audit(), Ok(()));
        assert!(!h.is_empty());
    }

    #[test]
    fn v6_legacy_checkpoint_unpacks_audits_and_advances_matching_v7() {
        let mut w = World::new(811).unwrap();
        w.advance(32).unwrap();
        w.seed_viral_strains(2).unwrap();
        w.advance(64).unwrap();
        assert!(!w.patho.hosts.is_empty());
        assert!(w.patho.arena.active_count() > 0);
        assert!(!w.faulted);

        let raw_v8 = codec()
            .serialize(&sim_world::legacy_v8::WorldV8::from_world(&w))
            .unwrap();
        let raw_v7 = codec()
            .serialize(&sim_world::legacy_v7::WorldV7::from_world(&w))
            .unwrap();
        let raw_v6 = codec()
            .serialize(&sim_world::legacy_v6::WorldV6::from_world(&w))
            .unwrap();
        assert_eq!(
            raw_v6.as_slice(),
            &raw_v7[..raw_v7.len() - 1],
            "only trailing faulted byte should differ between GNSC v6 and v7"
        );
        let env6 = encode_envelope_for_test(6, &raw_v6);
        let mut u6 = unpack_with_provenance(&env6).unwrap();
        assert_eq!(u6.format_version, 6);
        assert!(
            u6.provenance_notes.join("\n").contains("faulted"),
            "missing faulted provenance note: {:?}",
            u6.provenance_notes
        );
        assert!(!u6.world.faulted);
        assert_eq!(u6.world.audit(), Ok(()));

        let env7 = encode_envelope_for_test(7, &raw_v7);
        let mut u7 = unpack_with_provenance(&env7).unwrap();
        assert_eq!(u7.format_version, 7);
        assert!(
            u7.provenance_notes.join("\n").contains("GNSC v7"),
            "missing v7 provenance note: {:?}",
            u7.provenance_notes
        );
        assert_eq!(u7.world.audit(), Ok(()));
        assert_eq!(u6.world.hash().unwrap(), u7.world.hash().unwrap());

        let env8 = encode_envelope_for_test(8, &raw_v8);
        let mut u8 = unpack_with_provenance(&env8).unwrap();
        assert_eq!(u8.format_version, 8);
        assert!(
            u8.provenance_notes.join("\n").contains("GNSC v8"),
            "missing v8 provenance note: {:?}",
            u8.provenance_notes
        );
        assert_eq!(u8.world.audit(), Ok(()));
        assert_eq!(u8.world.hash().unwrap(), u7.world.hash().unwrap());

        let target_tick = w.tick + 16;
        u6.world.advance(target_tick).unwrap();
        u7.world.advance(target_tick).unwrap();
        u8.world.advance(target_tick).unwrap();
        assert_eq!(u6.world.audit(), Ok(()));
        assert_eq!(u7.world.audit(), Ok(()));
        assert_eq!(u8.world.audit(), Ok(()));
        assert_eq!(u6.world.hash().unwrap(), u7.world.hash().unwrap());
        assert_eq!(u8.world.hash().unwrap(), u7.world.hash().unwrap());
    }

    #[test]
    fn v7_faulted_world_round_trip_preserves_latch_and_fails_audit() {
        let mut w = World::new(811).unwrap();
        w.advance(16).unwrap();
        let (_, packed_ok) = pack(&w).unwrap();
        assert_eq!(u32::from_le_bytes(packed_ok[4..8].try_into().unwrap()), FORMAT);
        assert!(unpack_with_provenance(&packed_ok).unwrap().provenance_notes.is_empty());

        w.faulted = true;
        let raw = codec().serialize(&w).unwrap();
        let decoded: World = codec().deserialize(&raw).unwrap();
        assert!(decoded.faulted);

        let env_faulted = encode_envelope_for_test(FORMAT, &raw);
        let err = unpack_with_provenance(&env_faulted)
            .err()
            .expect("faulted v8 checkpoint must fail audit on unpack")
            .to_string();
        assert!(
            err.contains("world halted after prior failed step"),
            "unexpected v8 faulted error: {err}"
        );

        let raw_v7 = codec()
            .serialize(&sim_world::legacy_v7::WorldV7::from_world(&w))
            .unwrap();
        let env7_faulted = encode_envelope_for_test(7, &raw_v7);
        let err7 = unpack_with_provenance(&env7_faulted)
            .err()
            .expect("faulted v7 checkpoint must fail audit on unpack")
            .to_string();
        assert!(
            err7.contains("world halted after prior failed step"),
            "unexpected v7 faulted error: {err7}"
        );
    }

    #[test]
    #[ignore = "requires GENESIS_VERIFY_V6_DIR containing archived Wave 15 pilot_20261126..30_40000.gnsz files"]
    fn archived_v6_pilot_checkpoints_unpack_audit_and_advance() {
        let dir = std::env::var("GENESIS_VERIFY_V6_DIR")
            .expect("GENESIS_VERIFY_V6_DIR must point to archived Wave 15 v6 checkpoints");
        let files = [
            "pilot_20261126_40000.gnsz",
            "pilot_20261127_40000.gnsz",
            "pilot_20261128_40000.gnsz",
            "pilot_20261129_40000.gnsz",
            "pilot_20261130_40000.gnsz",
        ];
        for name in files {
            let p = Path::new(&dir).join(name);
            let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            let mut u = unpack_with_provenance(&bytes)
                .unwrap_or_else(|e| panic!("unpack {}: {e}", p.display()));
            assert_eq!(u.format_version, 6, "{name}");
            assert_eq!(u.world.tick, 40_000, "{name}");
            assert!(!u.world.faulted, "{name}");
            assert_eq!(u.world.audit(), Ok(()), "{name} audit at 40000");
            let h_before = u.world.hash().unwrap();
            u.world.advance(40_016).unwrap();
            assert_eq!(u.world.tick, 40_016, "{name}");
            assert_eq!(u.world.audit(), Ok(()), "{name} audit at 40016");
            let h_after = u.world.hash().unwrap();
            println!(
                "{name}: format_v={} notes={:?} tick=40000->40016 hash_before={h_before} hash_after={h_after}",
                u.format_version, u.provenance_notes
            );
        }
    }

    #[test]
    fn v5_v4_and_v3_legacy_checkpoints_with_populated_infected_hosts_unpack_and_audit() {
        let mut w = World::new(811).unwrap();
        w.advance(32).unwrap();
        w.seed_viral_strains(2).unwrap();
        w.advance(64).unwrap();
        assert!(!w.patho.hosts.is_empty());
        assert!(w.patho.arena.active_count() > 0);

        let w8 = sim_world::legacy_v8::WorldV8::from_world(&w);
        let env8 = encode_envelope_for_test(8, &codec().serialize(&w8).unwrap());
        let u8 = unpack_with_provenance(&env8).unwrap();
        assert_eq!(u8.format_version, 8);
        assert_eq!(u8.world.audit(), Ok(()));

        let w5 = sim_world::legacy_v5::WorldV5::from_world(&w);
        let env5 = encode_envelope_for_test(5, &codec().serialize(&w5).unwrap());
        let u5 = unpack_with_provenance(&env5).unwrap();
        assert_eq!(u5.format_version, 5);
        assert!(u5.provenance_notes.join("\n").contains("cosserat"));
        assert_eq!(u5.world.audit(), Ok(()));
        assert_eq!(u5.world.hash().unwrap(), u8.world.hash().unwrap());

        let w4 = sim_world::legacy_v4::WorldV4::from_world(&w);
        let env4 = encode_envelope_for_test(4, &codec().serialize(&w4).unwrap());
        let u4 = unpack_with_provenance(&env4).unwrap();
        assert_eq!(u4.format_version, 4);
        assert_eq!(u4.world.patho.hosts.len(), w.patho.hosts.len());
        assert!(u4
            .world
            .patho
            .hosts
            .values()
            .all(|h| h.clearance_salvage_rem == 0));
        assert!(u4
            .provenance_notes
            .join("\n")
            .contains("clearance_salvage_rem"));
        assert_eq!(u4.world.audit(), Ok(()));

        let w3 = sim_world::legacy_v3::WorldV3::from_world(&w);
        let env3 = encode_envelope_for_test(3, &codec().serialize(&w3).unwrap());
        let u3 = unpack_with_provenance(&env3).unwrap();
        assert_eq!(u3.format_version, 3);
        assert_eq!(u3.world.patho.hosts.len(), w.patho.hosts.len());
        let joined = u3.provenance_notes.join("\n");
        assert!(joined.contains("oxidized"), "{joined}");
        assert!(joined.contains("pending_deaths"), "{joined}");
        assert!(joined.contains("clearance_salvage_rem"), "{joined}");
        assert_eq!(u3.world.audit(), Ok(()));
    }

    #[test]
    fn v5_resume_preserves_clearance_salvage_remainder_bit_identically_and_rejects_invalid_rem() {
        let mut w = World::new(811).unwrap();
        w.advance(16).unwrap();
        // Set nonzero active infection and remainder = 1 on first live host.
        let seeded = w.seed_viral_strains(1).unwrap();
        let sid = seeded[0];
        let hid = w.life.organisms[0].id;
        let hs = w.patho.ensure_host(hid);
        hs.clearance_salvage_rem = 1;
        if !hs.is_infected() {
            let bio = w.life.organisms[0].biomass;
            if bio > 16 {
                w.life.organisms[0].biomass -= 1;
                w.life.organisms[0].debit_autotrophic_on_external_loss(bio, 1);
                w.patho
                    .inoculate_host(hid, sid, 1, false, protocol::chemistry::Pool::Living, &mut w.ledger)
                    .unwrap();
            }
        }
        assert_eq!(w.audit(), Ok(()));

        let (_, packed) = pack(&w).unwrap();
        let mut w_resumed = unpack(&packed).unwrap();
        assert_eq!(w_resumed.patho.hosts[&hid].clearance_salvage_rem, 1);
        w.advance(32).unwrap();
        w_resumed.advance(32).unwrap();
        assert_eq!(w_resumed.hash().unwrap(), w.hash().unwrap());

        // Reject invalid clearance_salvage_rem > 1 on pack and unpack.
        let mut w_bad = w_resumed;
        if let Some(h) = w_bad.patho.hosts.values_mut().next() {
            h.clearance_salvage_rem = 2;
        }
        assert_eq!(w_bad.audit(), Err("invalid host clearance_salvage_rem"));
        let env_bad = encode_envelope_for_test(FORMAT, &codec().serialize(&w_bad).unwrap());
        let err = unpack(&env_bad).err().unwrap().to_string();
        assert!(err.contains("clearance_salvage_rem"), "unexpected err: {err}");
    }

    #[test]
    fn indexed_history_and_manifest_restore_populated_v4_and_v3_and_reject_bad_digest() {
        let mut w = World::new(813).unwrap();
        w.advance(32).unwrap();
        w.seed_viral_strains(2).unwrap();
        w.advance(64).unwrap();
        assert!(!w.patho.hosts.is_empty());
        assert!(w.patho.arena.active_count() > 0);
        let snap_tick = w.tick;

        let raw4 = codec()
            .serialize(&sim_world::legacy_v4::WorldV4::from_world(&w))
            .unwrap();
        let h4 = blake3::hash(&raw4).to_hex().to_string();
        let env4 = encode_envelope_for_test(4, &raw4);

        let raw3 = codec()
            .serialize(&sim_world::legacy_v3::WorldV3::from_world(&w))
            .unwrap();
        let h3 = blake3::hash(&raw3).to_hex().to_string();
        let env3 = encode_envelope_for_test(3, &raw3);

        let dir = std::env::temp_dir().join(format!(
            "genesis-legacy-restore-{}-{}",
            std::process::id(),
            snap_tick
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sqlite_path = dir.join("history.sqlite");
        let db = History::open(&sqlite_path).unwrap();

        db.db
            .execute(
                "INSERT INTO worlds(id,head,origin,name) VALUES(?1,?2,?3,?4)",
                params![4u32, snap_tick + 16, snap_tick, "legacy-v4"],
            )
            .unwrap();
        db.db
            .execute(
                "INSERT INTO snapshots(world,tick,digest,body) VALUES(?1,?2,?3,?4)",
                params![4u32, snap_tick, &h4, &env4],
            )
            .unwrap();
        db.db
            .execute(
                "INSERT INTO worlds(id,head,origin,name) VALUES(?1,?2,?3,?4)",
                params![3u32, snap_tick + 16, snap_tick, "legacy-v3"],
            )
            .unwrap();
        db.db
            .execute(
                "INSERT INTO snapshots(world,tick,digest,body) VALUES(?1,?2,?3,?4)",
                params![3u32, snap_tick, &h3, &env3],
            )
            .unwrap();

        let u4 = db.restore_with_provenance(4, snap_tick).unwrap();
        assert_eq!(u4.format_version, 4);
        assert_eq!(u4.source_blake3, h4);
        assert!(!u4.provenance_notes.is_empty());
        assert_eq!(u4.world.patho.hosts.len(), w.patho.hosts.len());
        assert_eq!(u4.world.audit(), Ok(()));
        assert_eq!(
            db.restore(4, snap_tick).unwrap().hash().unwrap(),
            u4.world.hash().unwrap()
        );

        let u3 = db.restore_with_provenance(3, snap_tick).unwrap();
        assert_eq!(u3.format_version, 3);
        assert_eq!(u3.source_blake3, h3);
        assert!(!u3.provenance_notes.is_empty());
        assert_eq!(u3.world.patho.hosts.len(), w.patho.hosts.len());
        assert_eq!(u3.world.audit(), Ok(()));
        assert_eq!(
            db.restore(3, snap_tick).unwrap().hash().unwrap(),
            u3.world.hash().unwrap()
        );

        let u4_adv = db.restore_with_provenance(4, snap_tick + 16).unwrap();
        assert_eq!(u4_adv.world.tick, snap_tick + 16);
        assert_eq!(u4_adv.world.audit(), Ok(()));
        assert!(u4_adv.provenance_notes.join("\n").contains("Migrated legacy v4"));

        let u3_adv = db.restore_with_provenance(3, snap_tick + 16).unwrap();
        assert_eq!(u3_adv.world.tick, snap_tick + 16);
        assert_eq!(u3_adv.world.audit(), Ok(()));
        assert!(u3_adv.provenance_notes.join("\n").contains("Migrated legacy v3"));

        // Corrupt SQLite indexed digest -> must fail closed.
        db.db
            .execute(
                "UPDATE snapshots SET digest=?1 WHERE world=4 AND tick=?2",
                params!["0000000000000000000000000000000000000000000000000000000000000000", snap_tick],
            )
            .unwrap();
        let err_sql = db.restore(4, snap_tick).err().unwrap().to_string();
        assert!(
            err_sql.contains("indexed snapshot mismatch"),
            "unexpected SQLite restore err: {err_sql}"
        );

        // Manifest checkpoint loads (`checkpoints::load` & `load_with_provenance`) for v4 & v3.
        std::fs::write(dir.join("legacy-v4.gnsz"), &env4).unwrap();
        std::fs::write(dir.join("legacy-v3.gnsz"), &env3).unwrap();
        let e4 = crate::checkpoints::Entry {
            name: "legacy-v4".into(),
            file: "legacy-v4.gnsz".into(),
            tick: snap_tick,
            seed: w.seed,
            state_blake3: h4.clone(),
            file_blake3: blake3::hash(&env4).to_hex().to_string(),
            provenance: "test v4".into(),
            certified: false,
        };
        let e3 = crate::checkpoints::Entry {
            name: "legacy-v3".into(),
            file: "legacy-v3.gnsz".into(),
            tick: snap_tick,
            seed: w.seed,
            state_blake3: h3.clone(),
            file_blake3: blake3::hash(&env3).to_hex().to_string(),
            provenance: "test v3".into(),
            certified: false,
        };
        let m4 = crate::checkpoints::load_with_provenance(&dir, &e4).unwrap();
        assert_eq!(m4.format_version, 4);
        assert_eq!(m4.source_blake3, h4);
        assert_eq!(m4.world.audit(), Ok(()));
        assert_eq!(
            crate::checkpoints::load(&dir, &e4).unwrap().hash().unwrap(),
            m4.world.hash().unwrap()
        );
        let m3 = crate::checkpoints::load_with_provenance(&dir, &e3).unwrap();
        assert_eq!(m3.format_version, 3);
        assert_eq!(m3.source_blake3, h3);
        assert_eq!(m3.world.audit(), Ok(()));
        assert_eq!(
            crate::checkpoints::load(&dir, &e3).unwrap().hash().unwrap(),
            m3.world.hash().unwrap()
        );

        let mut bad_e4 = e4;
        bad_e4.state_blake3 = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".into();
        let err_man = crate::checkpoints::load(&dir, &bad_e4).err().unwrap().to_string();
        assert!(
            err_man.contains("manifest state mismatch"),
            "unexpected manifest err: {err_man}"
        );

        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_rejects_diagnostic_legacy_truncating_salvage_mode() {
        let mut w = World::new(814).unwrap();
        w.patho.legacy_truncating_salvage = true;
        let err_pack = pack(&w).err().unwrap().to_string();
        assert!(
            err_pack.contains("legacy_truncating_salvage"),
            "unexpected pack err: {err_pack}"
        );

        let path = std::env::temp_dir().join(format!(
            "genesis-reject-trunc-{}.sqlite",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let mut db = History::open(&path).unwrap();
        let err_create = db.create(0, "diag", &w).err().unwrap().to_string();
        assert!(
            err_create.contains("legacy_truncating_salvage"),
            "unexpected create err: {err_create}"
        );

        let mut w_ok = World::new(814).unwrap();
        db.create(0, "ok", &w_ok).unwrap();
        w_ok.step().unwrap();
        let batch = vec![Trace::observe(&w_ok)];
        w_ok.patho.legacy_truncating_salvage = true;
        for snap_flag in [false, true] {
            let err_commit = db
                .commit(0, &w_ok, &batch, snap_flag)
                .err()
                .unwrap()
                .to_string();
            assert!(
                err_commit.contains("legacy_truncating_salvage"),
                "unexpected commit(snapshot={snap_flag}) err: {err_commit}"
            );
        }
        assert_eq!(db.head(0).unwrap(), 0);
        let n_chunks: i64 = db
            .db
            .query_row("SELECT COUNT(*) FROM chunks WHERE world=0", [], |r| r.get(0))
            .unwrap();
        let n_snaps: i64 = db
            .db
            .query_row("SELECT COUNT(*) FROM snapshots WHERE world=0", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n_chunks, 0);
        assert_eq!(n_snaps, 1);

        drop(db);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn golden_disk_gnsz_v3_v4_v5_unpack_audit_and_step_and_v1_rejected_cleanly() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        // A real version 1 file, kept here because gate runs rewrite the ones in `artifacts/`.
        let v1_bytes = include_bytes!("../tests/fixtures/real_v1_recovery_origin.gnsz");
        assert_eq!(v1_bytes[..8], *b"GNSC\x01\0\0\0");
        let err = match unpack_with_provenance(v1_bytes) {
            Ok(_) => panic!("expected rejection of a GNSC v1 checkpoint"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("unsupported checkpoint version"),
            "unexpected v1 error: {err}"
        );

        let golden = [
            (
                "verification/report/pilot_40k_step1rd2/pilot_20261126_40000.gnsz",
                3u32,
            ),
            (
                "verification/report/pilot_40k_step1rd4/pilot_20261126_40000.gnsz",
                4u32,
            ),
            (
                "verification/report/pilot_40k_step1rd5a/pilot_20261126_40000.gnsz",
                5u32,
            ),
        ];
        let mut tested = Vec::new();
        for (rel, expected_ver) in golden {
            let path = root.join(rel);
            if !path.exists() {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let mut u = unpack_with_provenance(&bytes).unwrap_or_else(|e| {
                panic!("failed to unpack {} (expected v{expected_ver}): {e}", path.display())
            });
            assert_eq!(u.format_version, expected_ver, "{}", path.display());
            assert_eq!(u.world.tick, 40_000, "{}", path.display());
            assert!(
                !u.world.life.organisms.is_empty(),
                "empty organisms in {}",
                path.display()
            );
            assert_eq!(u.world.audit(), Ok(()), "initial audit {}", path.display());
            u.world.step().unwrap();
            u.world.step().unwrap();
            assert_eq!(u.world.audit(), Ok(()), "post-step audit {}", path.display());
            let expected_hash = u.world.hash().unwrap();
            let (_snap_h, packed) = pack(&u.world).unwrap();
            let rt = unpack_with_provenance(&packed).unwrap();
            assert_eq!(rt.format_version, FORMAT);
            assert_eq!(rt.world.hash().unwrap(), expected_hash);
            tested.push((rel, expected_ver, u.world.life.organisms.len()));
        }
        eprintln!("golden_disk_gnsz verified: {tested:?}");
    }

    #[test]
    fn organism_wire_matches_b3dbcb4_positional_bincode_layout() {
        let w = World::new(77).unwrap();
        let mut org = w.life.organisms[0].clone();
        org.id = 0x0102_0304_0506_0708;
        org.parent = 0x1112_1314_1516_1718;
        org.second_parent = 0x2122_2324_2526_2728;
        org.birth_tick = 0x3132_3334_3536_3738;
        org.generation = 0x4142_4344;
        org.cpg.phase = 1.2345;
        // Modify `action_vec` directly without calling `forebrain.set_action_vec`
        org.action_vec = [0.75, -0.25, 0.5, 0.125];
        org.contact_force = 3.25;
        org.strain = -0.375;
        org.bed_disp_acc = 0.875;
        org.bed_patch_mask = 0x5A3C;
        org.body_water_umol = 123_456;
        org.terrestrial_ticks = 99;
        org.holdfast_bond_area_m2 = 2.5e-5;
        org.holdfast_legacy_retention = true;
        org.set_senescence_load_ppm(0x5152_5354_5556_5758);
        org.set_senescence_rem(0x6162);
        org.set_last_senescence_tick(0x7172_7374_7576_7778);
        org.dismantled_struct_c = 0x0102_0304_0506_0708i64;
        org.unactivated_settling = true;
        org.ingest_residue_unified = 0.625;
        org.graph_matches_genome = true;

        let encoded_v7 = bincode::serialize(&sim_life::OrganismV7::from_organism(&org)).unwrap();
        let mut expected_prefix = Vec::with_capacity(36);
        expected_prefix.extend_from_slice(&org.id.to_le_bytes());
        expected_prefix.extend_from_slice(&org.parent.to_le_bytes());
        expected_prefix.extend_from_slice(&org.second_parent.to_le_bytes());
        expected_prefix.extend_from_slice(&org.birth_tick.to_le_bytes());
        expected_prefix.extend_from_slice(&org.generation.to_le_bytes());
        assert_eq!(&encoded_v7[..36], &expected_prefix[..]);
        assert_eq!(&encoded_v7[encoded_v7.len() - 2..], &org.bed_patch_mask.to_le_bytes());

        let mut expected_v9_tail = Vec::with_capacity(11);
        expected_v9_tail.extend_from_slice(&org.bed_patch_mask.to_le_bytes());
        expected_v9_tail.extend_from_slice(&org.holdfast_bond_area_m2.to_le_bytes());
        expected_v9_tail.push(1u8);
        let encoded_v9 = bincode::serialize(&sim_life::OrganismV9::from_organism(&org)).unwrap();
        assert_eq!(&encoded_v9[..36], &expected_prefix[..]);
        assert_eq!(&encoded_v9[encoded_v9.len() - 11..], &expected_v9_tail[..]);

        let mut expected_v11_tail = Vec::with_capacity(29);
        expected_v11_tail.extend_from_slice(&expected_v9_tail);
        expected_v11_tail.extend_from_slice(&org.senescence_load_ppm().to_le_bytes());
        expected_v11_tail.extend_from_slice(&org.senescence_rem().to_le_bytes());
        expected_v11_tail.extend_from_slice(&org.last_senescence_tick().to_le_bytes());
        let encoded_v11 = bincode::serialize(&sim_life::OrganismV11::from_organism(&org)).unwrap();
        assert_eq!(&encoded_v11[..36], &expected_prefix[..]);
        assert_eq!(&encoded_v11[encoded_v11.len() - 29..], &expected_v11_tail[..]);

        org.set_stroke_prepaid_uj(0.375);
        let mut expected_v12_tail = Vec::with_capacity(46);
        expected_v12_tail.extend_from_slice(&expected_v11_tail);
        expected_v12_tail.extend_from_slice(&org.dismantled_struct_c.to_le_bytes());
        expected_v12_tail.push(1u8);
        expected_v12_tail.extend_from_slice(&org.ingest_residue_unified.to_le_bytes());
        let encoded_v12 = bincode::serialize(&sim_life::OrganismV12::from_organism(&org)).unwrap();
        assert_eq!(&encoded_v12[..36], &expected_prefix[..]);
        assert_eq!(&encoded_v12[encoded_v12.len() - 46..], &expected_v12_tail[..]);

        let mut expected_v13_tail = Vec::with_capacity(54);
        expected_v13_tail.extend_from_slice(&expected_v12_tail);
        expected_v13_tail.extend_from_slice(&org.stroke_prepaid_uj().to_le_bytes());
        let encoded_v14 = bincode::serialize(&sim_life::OrganismV14(org.clone())).unwrap();
        assert_eq!(&encoded_v14[..36], &expected_prefix[..]);
        assert_eq!(&encoded_v14[encoded_v14.len() - 54..], &expected_v13_tail[..]);

        let mut expected_v15_tail = Vec::with_capacity(59);
        expected_v15_tail.extend_from_slice(&expected_v13_tail);
        expected_v15_tail.extend_from_slice(&org.graph.revision.to_le_bytes());
        expected_v15_tail.push(0u8);
        let encoded = bincode::serialize(&org).unwrap();
        assert_eq!(&encoded[..36], &expected_prefix[..]);
        assert_eq!(&encoded[encoded.len() - 59..], &expected_v15_tail[..]);

        let decoded: sim_life::Organism = bincode::deserialize(&encoded).unwrap();
        assert_eq!(decoded.stroke_prepaid_uj().to_bits(), 0.375f64.to_bits());
        assert_eq!(decoded.id, org.id);
        assert_eq!(decoded.parent, org.parent);
        assert_eq!(decoded.second_parent, org.second_parent);
        assert_eq!(decoded.birth_tick, org.birth_tick);
        assert_eq!(decoded.generation, org.generation);
        assert_eq!(decoded.cpg.phase, org.cpg.phase);
        assert_eq!(decoded.action_vec, org.action_vec);
        assert_eq!(decoded.brain.forebrain.action_vec(), org.action_vec);
        assert_eq!(decoded.contact_force, org.contact_force);
        assert_eq!(decoded.brain.last_sense.contact_force, org.contact_force);
        assert_eq!(decoded.strain, org.strain);
        assert_eq!(decoded.brain.last_sense.strain, org.strain);
        assert_eq!(decoded.bed_disp_acc, org.bed_disp_acc);
        assert_eq!(decoded.bed_patch_mask, org.bed_patch_mask);
        assert_eq!(decoded.body_water_umol, org.body_water_umol);
        assert_eq!(decoded.terrestrial_ticks, org.terrestrial_ticks);
        assert_eq!(decoded.holdfast_bond_area_m2, org.holdfast_bond_area_m2);
        assert_eq!(decoded.holdfast_legacy_retention, org.holdfast_legacy_retention);
        assert_eq!(decoded.senescence_load_ppm(), org.senescence_load_ppm());
        assert_eq!(decoded.senescence_rem(), org.senescence_rem());
        assert_eq!(decoded.last_senescence_tick(), org.last_senescence_tick());
        assert_eq!(decoded.dismantled_struct_c, org.dismantled_struct_c);
        assert_eq!(decoded.unactivated_settling, org.unactivated_settling);
        assert_eq!(
            decoded.ingest_residue_unified.to_bits(),
            org.ingest_residue_unified.to_bits()
        );
        assert!(!decoded.graph_matches_genome);

        let val = serde_json::to_value(&org).unwrap();
        let obj = val.as_object().unwrap();
        let ls = obj.get("last_sense").unwrap().as_object().unwrap();
        assert_eq!(ls.get("contact_force").and_then(|v| v.as_f64()), Some(3.25));
        assert_eq!(ls.get("strain").and_then(|v| v.as_f64()), Some(-0.375));
        let br = obj.get("brain").unwrap().as_object().unwrap();
        assert!(br.contains_key("cpg"));
        assert!(br.contains_key("action_vec"));
        let decoded_json: sim_life::Organism = serde_json::from_value(val).unwrap();
        assert_eq!(decoded_json.action_vec, org.action_vec);
        assert_eq!(decoded_json.cpg.phase, org.cpg.phase);
    }

    #[test]
    fn v8_unpack_sanitizes_unanchored_modal_sway_and_records_provenance() {
        let mut w = World::new(811).unwrap();
        assert!(!w.life.organisms.is_empty());
        {
            let org = &mut w.life.organisms[0];
            org.sessile_anchored = false;
            let flora = sim_life::modal::ModalFlora::from_graph(
                1,
                org.cell as u16,
                org.position,
                &org.graph,
                1.2e3,
                0,
            );
            org.modal_sway = Some(Box::new(flora));
        }
        // Current FORMAT (v12) must strictly reject unanchored modal_sway on BOTH pack and unpack.
        let pack_err = pack(&w).expect_err("v11 pack must reject unanchored modal_sway");
        assert!(
            pack_err.to_string().contains("unanchored organism carries modal_sway"),
            "unexpected pack error: {pack_err}"
        );
        let raw_v11 = codec().serialize(&w).unwrap();
        let packed_v11 = encode_envelope_for_test(FORMAT, &raw_v11);
        let unpack_err = unpack_with_provenance(&packed_v11)
            .err()
            .expect("v11 unpack must reject unanchored modal_sway instead of mutating hash");
        assert!(
            unpack_err
                .to_string()
                .contains("unanchored organism carries modal_sway"),
            "unexpected v11 unpack error: {unpack_err}"
        );

        // Legacy v9 unpack continues to sanitize unanchored modal_sway and log provenance.
        let raw_v9 = codec()
            .serialize(&sim_world::legacy_v9::WorldV9::from_world(&w))
            .unwrap();
        let packed_v9 = encode_envelope_for_test(LEGACY_FORMAT_V9, &raw_v9);
        let unpacked = unpack_with_provenance(&packed_v9).unwrap();
        assert_eq!(unpacked.format_version, LEGACY_FORMAT_V9);
        assert!(
            unpacked
                .world
                .life
                .organisms
                .iter()
                .all(|o| o.sessile_anchored || o.modal_sway.is_none()),
            "all unanchored organisms must have modal_sway stripped on legacy unpack"
        );
        assert!(
            unpacked
                .provenance_notes
                .iter()
                .any(|n| n.contains("sanitized 1 unanchored modal_sway")),
            "expected modal sanitization provenance note, got {:?}",
            unpacked.provenance_notes
        );
        assert_eq!(unpacked.world.audit(), Ok(()));
    }

    #[test]
    fn v7_legacy_checkpoint_unpacks_including_anchored_unloaded_fixture() {
        let mut w = World::new(811).unwrap();
        let sea = w.geo.sea_level_m(w.tick);
        let wet_cell = (0..sim_geo::mesh::CELLS)
            .find(|&c| w.geo.elevation_m(c, w.tick) < sea - 0.5)
            .expect("wet benthic cell");
        let elev = w.geo.elevation_m(wet_cell, w.tick);
        let mut idx_pair = Vec::new();
        for (i, o) in w.life.organisms.iter_mut().enumerate() {
            if o.land.is_none() {
                idx_pair.push(i);
                if idx_pair.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(idx_pair.len(), 2);

        // First fixture: seated dense wet anchored host -> backfills positive holdfast_bond_area_m2.
        {
            let o = &mut w.life.organisms[idx_pair[0]];
            o.cell = wet_cell;
            o.sessile_anchored = true;
            o.holdfast_bond_area_m2 = 0.0;
            o.holdfast_legacy_retention = false;
            o.last_vz_ms = 0.0;
            o.mechanics.pos.clear();
            o.expr.adhesion = 0.60;
            o.expr.mineral = 0.55;
            o.expr.lipid = 0.0;
            o.expr.muscle = 0.0;
            for nd in &mut o.graph.nodes {
                nd.mineral = 0.55;
                nd.tissue = [0.0; sim_life::development::TISSUE_COUNT];
                nd.tissue[sim_life::development::tissue::ADH] = 0.60;
                nd.tissue[sim_life::development::tissue::STRUCTURE] = 0.40;
            }
            o.graph.revision = o.graph.revision.wrapping_add(1);
            o.refresh_biomech_cache();
            o.position = [0.0, 0.0, elev + o.root_r_p_fast()];
        }

        // Second fixture: legacy 2 mm hovering wet anchored host (`root_clr > 1 um`) -> retains legacy anchor.
        {
            let o = &mut w.life.organisms[idx_pair[1]];
            o.cell = wet_cell;
            o.sessile_anchored = true;
            o.holdfast_bond_area_m2 = 0.0;
            o.holdfast_legacy_retention = false;
            o.nodes = 2.min(o.graph.nodes.len());
            o.expr.adhesion = 0.60;
            o.expr.mineral = 0.55;
            o.expr.lipid = 0.0;
            o.expr.muscle = 0.15;
            for nd in &mut o.graph.nodes {
                nd.mineral = 0.55;
                nd.tissue = [0.0; sim_life::development::TISSUE_COUNT];
                nd.tissue[sim_life::development::tissue::ADH] = 0.60;
                nd.tissue[sim_life::development::tissue::STRUCTURE] = 0.40;
            }
            o.graph.revision = o.graph.revision.wrapping_add(1);
            o.refresh_biomech_cache();
            o.mechanics.pos.clear();
            o.position = [0.0, 0.0, elev + o.root_r_p_fast() + 0.002];
        }
        let seated_id = w.life.organisms[idx_pair[0]].id;
        let legacy_id = w.life.organisms[idx_pair[1]].id;

        let raw_v7 = codec()
            .serialize(&sim_world::legacy_v7::WorldV7::from_world(&w))
            .unwrap();
        let env7 = encode_envelope_for_test(LEGACY_FORMAT_V7, &raw_v7);
        let mut unpacked = unpack_with_provenance(&env7).unwrap();
        assert_eq!(unpacked.format_version, 7);
        assert!(unpacked.provenance_notes.join("\n").contains("GNSC v7"));
        assert_eq!(unpacked.world.audit(), Ok(()));

        let s_org = unpacked.world.life.organisms.iter().find(|o| o.id == seated_id).unwrap();
        assert!(s_org.sessile_anchored && s_org.holdfast_bond_area_m2 > 0.0 && !s_org.holdfast_legacy_retention);
        let l_org = unpacked.world.life.organisms.iter().find(|o| o.id == legacy_id).unwrap();
        assert!(l_org.sessile_anchored && l_org.holdfast_legacy_retention && l_org.holdfast_bond_area_m2 == 0.0);

        unpacked.world.step().unwrap();
        assert_eq!(unpacked.world.audit(), Ok(()));
    }

    #[test]
    fn v8_uninterrupted_matches_save_resume_through_detachment_tick() {
        let mut w_ref = World::new(811).unwrap();
        let sea = w_ref.geo.sea_level_m(w_ref.tick);
        let fast_cell = (0..sim_geo::mesh::CELLS)
            .filter(|&c| w_ref.geo.elevation_m(c, w_ref.tick) < sea - 0.5)
            .max_by(|&a, &b| {
                let uva = w_ref.geo.ocean_current_uv(a);
                let uvb = w_ref.geo.ocean_current_uv(b);
                let sa = uva[0] * uva[0] + uva[1] * uva[1];
                let sb = uvb[0] * uvb[0] + uvb[1] * uvb[1];
                sa.total_cmp(&sb)
            })
            .expect("wet flowing benthic cell");
        let uv_fast = w_ref.geo.ocean_current_uv(fast_cell);
        assert!(uv_fast[0] * uv_fast[0] + uv_fast[1] * uv_fast[1] > 0.0004);
        let elev = w_ref.geo.elevation_m(fast_cell, w_ref.tick);
        let drained: Vec<_> = w_ref.life.organisms.drain(1..).collect();
        for d in drained {
            if d.biomass > 0 {
                w_ref
                    .ledger
                    .transfer(
                        protocol::chemistry::Pool::Living,
                        protocol::chemistry::Pool::Detritus,
                        protocol::chemistry::Species::Organic,
                        d.biomass,
                    )
                    .unwrap();
                w_ref.life.deposit_bed_detritus(fast_cell, d.biomass);
            }
            if d.body_water_umol > 0 {
                w_ref
                    .ledger
                    .transfer(
                        protocol::chemistry::Pool::Living,
                        protocol::chemistry::Pool::Fresh,
                        protocol::chemistry::Species::Water,
                        d.body_water_umol,
                    )
                    .unwrap();
            }
        }
        {
            let g_stalk = sim_life::development::eight_form_fixtures()[7].1.clone();
            let o = &mut w_ref.life.organisms[0];
            *o.genome = g_stalk.clone();
            o.graph = sim_life::development::develop(&g_stalk, 1.0, 0.0);
            o.nodes = o.graph.nodes.len();
            o.cell = fast_cell;
            o.atp_uj = 800_000;
            o.sessile_anchored = false;
            o.expr.adhesion = 0.05;
            o.expr.mineral = 0.0;
            o.expr.lipid = 0.55;
            o.expr.muscle = 0.0;
            o.expr.neural = 0.0;
            for nd in &mut o.graph.nodes {
                nd.mineral = 0.0;
                nd.tissue = [0.0; sim_life::development::TISSUE_COUNT];
                nd.tissue[sim_life::development::tissue::ADH] = 0.05;
                nd.tissue[sim_life::development::tissue::LIPID] = 0.55;
                nd.tissue[sim_life::development::tissue::STRUCTURE] = 0.40;
            }
            o.graph.revision = o.graph.revision.wrapping_add(1);
            o.mechanics.pos.clear();
            o.mechanics.radii.clear();
            o.mechanics.mass.clear();
            o.refresh_biomech_cache();
            o.position = [0.0, 0.0, elev + o.root_r_p_fast()];
            o.sessile_anchored = true;
            o.holdfast_bond_area_m2 = 1.0e-11;
            o.holdfast_legacy_retention = false;
        }

        let (_, packed_pre) = pack(&w_ref).unwrap();
        let mut w_sr = unpack(&packed_pre).unwrap();
        assert_eq!(w_ref.hash().unwrap(), w_sr.hash().unwrap());

        let target = w_ref.tick + 4;
        w_ref.advance(target).unwrap();
        w_sr.advance(target).unwrap();
        assert!(!w_ref.life.organisms.is_empty());
        assert!(!w_ref.life.organisms[0].sessile_anchored, "expected holdfast detachment");
        assert_eq!(w_ref.life.organisms[0].holdfast_bond_area_m2, 0.0);
        assert_eq!(w_ref.hash().unwrap(), w_sr.hash().unwrap());
    }

    #[test]
    fn v9_pack_and_unpack_roundtrip_bit_exact_mid_l1_with_p2_active() {
        let mut uninterrupted = World::new(811).unwrap();
        assert!((uninterrupted.life.p2_spatial_eps - sim_life::DEFAULT_P2_SPATIAL_EPS).abs() < 1e-12);
        uninterrupted.advance(99).unwrap();
        assert_eq!(uninterrupted.tick % 8, 3);

        let (_h, packed) = pack(&uninterrupted).unwrap();
        assert_eq!(u32::from_le_bytes(packed[4..8].try_into().unwrap()), FORMAT);
        let unpacked = unpack_with_provenance(&packed).unwrap();
        assert_eq!(unpacked.format_version, FORMAT);
        assert!(unpacked.provenance_notes.is_empty());
        let mut resumed = unpacked.world;
        assert!(!resumed.life.disable_p1_interface_mix);
        assert!((resumed.life.p2_spatial_eps - sim_life::DEFAULT_P2_SPATIAL_EPS).abs() < 1e-12);
        assert!(!resumed.life.disable_p3_mass_action_bed);
        assert_eq!(uninterrupted.hash().unwrap(), resumed.hash().unwrap());

        uninterrupted.advance(128).unwrap();
        resumed.advance(128).unwrap();
        assert_eq!(
            uninterrupted.hash().unwrap(),
            resumed.hash().unwrap(),
            "GNSC v9 mid-L1 resume with P2 active diverged from uninterrupted run"
        );
    }

    #[test]
    fn v9_pack_and_unpack_roundtrip_preserves_non_default_treatment_flags() {
        let mut uninterrupted = World::new(811).unwrap();
        uninterrupted.life.enable_intralocus_recomb = false;
        uninterrupted.life.disable_p1_interface_mix = true;
        uninterrupted.life.p2_spatial_eps = 0.0;
        uninterrupted.life.disable_p3_mass_action_bed = true;
        uninterrupted.life.set_optical_modes(true, true, true);
        uninterrupted.life.set_v21_biophysical_modes(false, false);
        uninterrupted.advance(99).unwrap();
        assert_eq!(uninterrupted.tick % 8, 3);

        let (_h, packed) = pack(&uninterrupted).unwrap();
        assert_eq!(u32::from_le_bytes(packed[4..8].try_into().unwrap()), FORMAT);
        let unpacked = unpack_with_provenance(&packed).unwrap();
        assert_eq!(unpacked.format_version, FORMAT);
        assert!(unpacked.provenance_notes.is_empty());
        let mut resumed = unpacked.world;
        assert!(!resumed.life.enable_intralocus_recomb);
        assert!(resumed.life.disable_p1_interface_mix);
        assert_eq!(resumed.life.p2_spatial_eps.to_bits(), 0.0f64.to_bits());
        assert!(resumed.life.disable_p3_mass_action_bed);
        assert!(!resumed.life.use_unified_feeding_kernel);
        assert!(!resumed.life.use_energetic_germination);
        assert_eq!(uninterrupted.hash().unwrap(), resumed.hash().unwrap());

        uninterrupted.advance(128).unwrap();
        resumed.advance(128).unwrap();
        assert_eq!(
            uninterrupted.hash().unwrap(),
            resumed.hash().unwrap(),
            "GNSC v9 non-default treatment flags resume diverged from uninterrupted run"
        );
    }

    /// The lasting velocities of `v21-r3` are part of the state: a run cut between two ecology
    /// steps goes on exactly as the uncut one, on every path and number of threads.
    #[test]
    fn water_renewal_resumes_exactly_on_every_path() {
        use sim_life::{PhysicsProfile, SimdMode};
        let mut w =
            World::new_saturated_benchmark_with_profile(831, 600, 64, PhysicsProfile::V21R3)
                .unwrap();
        w.advance(99).unwrap();
        assert_eq!(w.audit(), Ok(()));
        let means = w.life.renewal_means().to_vec();
        assert!(means.len() > 200, "{} entries", means.len());
        assert!(means.iter().any(|m| m.speed_ms() > 1e-3) && means.iter().any(|m| m.n > 90));

        let (hash, packed) = pack(&w).unwrap();
        let unpacked = unpack_with_provenance(&packed).unwrap();
        assert_eq!(unpacked.format_version, FORMAT);
        let cut = unpacked.world;
        assert_eq!(cut.life.renewal_means(), &means[..]);
        assert_eq!(cut.matching_physics_profile(), Some(PhysicsProfile::V21R3));
        assert_eq!(cut.hash().unwrap(), hash);

        let run = |mut w: World, threads: usize, simd: SimdMode, serial: bool| -> String {
            w.life.simd_mode = simd;
            w.life.set_force_serial_p6_fallback(serial);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            pool.install(|| w.advance(256)).unwrap();
            assert_eq!(w.audit(), Ok(()));
            w.hash().unwrap()
        };
        let uncut = run(w, 1, SimdMode::Auto, false);
        assert_eq!(run(cut.clone(), 1, SimdMode::Auto, false), uncut, "resumed");
        assert_eq!(run(cut.clone(), 4, SimdMode::Auto, false), uncut, "4 threads");
        assert_eq!(run(cut.clone(), 1, SimdMode::Scalar, false), uncut, "scalar");
        assert_eq!(run(cut.clone(), 1, SimdMode::Auto, true), uncut, "serial");

        // A damaged entry is refused on load.
        let mut bad = cut;
        if let sim_life::ShTransport::WaterRenewal(m) = &mut bad.life.sh_transport {
            m[0].v[0] = f64::NAN;
        }
        assert!(bad.audit().unwrap_err().contains("lasting velocity"));
    }

    /// Records of worlds without water renewal are unchanged, and older ones still read.
    #[test]
    fn water_renewal_leaves_older_json_alone() {
        use sim_life::{PhysicsProfile, PhysicsSwitches, ShTransport};
        let r2 = serde_json::to_value(PhysicsProfile::V21R2.switches()).unwrap();
        assert!(r2.get("use_water_renewal").is_none());
        let read: PhysicsSwitches = serde_json::from_value(r2).unwrap();
        assert_eq!(read, PhysicsProfile::V21R2.switches());
        let r3 = serde_json::to_value(PhysicsProfile::V21R3.switches()).unwrap();
        assert_eq!(r3["use_water_renewal"], serde_json::json!(true));
        let read: PhysicsSwitches = serde_json::from_value(r3).unwrap();
        assert_eq!(read, PhysicsProfile::V21R3.switches());

        assert_eq!(serde_json::to_string(&ShTransport::NoFlow).unwrap(), "true");
        assert_eq!(serde_json::from_str::<ShTransport>("false").unwrap(), ShTransport::LinearSlip);
        let on = ShTransport::WaterRenewal(vec![sim_life::RenewalMean {
            id: 9,
            cell: 3,
            n: 128,
            v: [1e-3, -0.0, 3e-3],
        }]);
        let text = serde_json::to_string(&on).unwrap();
        assert_eq!(serde_json::from_str::<ShTransport>(&text).unwrap(), on);
        assert!(serde_json::from_str::<ShTransport>("[3, []]").is_err());
    }

    #[test]
    fn gnsc_v12_roundtrip_and_v11_v9_legacy_compat() {
        let mut w = World::new(830).unwrap();
        w.life.set_optical_modes(true, false, true);
        w.life.set_predation_birth_modes(true, true);
        w.life.set_stage_c_modes(true, true);
        w.life.set_v21_biophysical_modes(true, true);
        w.life.set_prepaid_stroke_escrow(true);
        w.life.set_r2_modes(true, true, true, true, true);
        w.advance(99).unwrap();
        let org0_id = w.life.organisms[0].id;
        w.life.organisms[0].ingest_residue_unified = 0.375;
        w.life.organisms[0].set_stroke_prepaid_uj(0.25);
        w.life.pending_bed_contacts.push(sim_life::BedContactClaim {
            org_id: org0_id,
            cell: w.life.organisms[0].cell as u16,
            patch: 3,
            exposure: 0.42,
        });

        let (_h, packed_v15) = pack(&w).unwrap();
        assert_eq!(u32::from_le_bytes(packed_v15[4..8].try_into().unwrap()), 15);
        let unpacked_v15 = unpack_with_provenance(&packed_v15).unwrap();
        assert_eq!(unpacked_v15.format_version, 15);
        assert!(unpacked_v15.provenance_notes.is_empty());
        let mut w_resumed = unpacked_v15.world;
        assert!(w_resumed.patho.arena.telemetry_available());
        assert!(w_resumed.life.disable_optical_relief);
        assert!(!w_resumed.life.use_projected_area_optical);
        assert!(w_resumed.life.enable_f2_same_layer_par);
        assert!(w_resumed.life.use_swept_contact_predation);
        assert!(w_resumed.life.use_non_interpenetrating_birth);
        assert!(w_resumed.life.use_age_expenditure_senescence);
        assert!(w_resumed.life.use_stock_dependent_sediment);
        assert!(w_resumed.life.use_unified_feeding_kernel);
        assert!(w_resumed.life.use_energetic_germination);
        assert!(w_resumed.life.use_prepaid_stroke_escrow);
        assert!(w_resumed.life.use_settled_interoception);
        assert!(w_resumed.life.disable_sh_linear_slip());
        assert!(w_resumed.life.use_physical_modal_admission);
        assert!(w_resumed.life.disable_fixed_rollout_candidates);
        assert!(w_resumed.life.use_funded_target_slew);
        assert_eq!(w_resumed.life.pending_bed_contacts.len(), 1);
        assert_eq!(
            w_resumed.life.organisms[0].ingest_residue_unified.to_bits(),
            0.375f64.to_bits()
        );
        assert_eq!(
            w_resumed.life.organisms[0].stroke_prepaid_uj().to_bits(),
            0.25f64.to_bits()
        );
        assert_eq!(w_resumed.audit(), Ok(()));
        assert_eq!(w_resumed.hash().unwrap(), w.hash().unwrap());

        let mut w_ref = w.clone();
        w_ref.advance(128).unwrap();
        w_resumed.advance(128).unwrap();
        assert_eq!(w_ref.hash().unwrap(), w_resumed.hash().unwrap());

        // Legacy GNSC v14 frame packed from WorldV14 must unpack cleanly, add v14 provenance note +
        // mark viral refusal telemetry unavailable, preserve R2 flags, and maintain zero atomic drift.
        let raw_v14 = codec()
            .serialize(&sim_world::legacy_v14::WorldV14::from_world(&w))
            .unwrap();
        let env14 = encode_envelope_for_test(LEGACY_FORMAT_V14, &raw_v14);
        let unpacked_v14 = unpack_with_provenance(&env14).unwrap();
        assert_eq!(unpacked_v14.format_version, 14);
        let notes14 = unpacked_v14.provenance_notes.join("\n");
        assert!(notes14.contains("GNSC v14"));
        assert!(notes14.contains("pre-v15 viral refusal telemetry unavailable"));
        let w14 = unpacked_v14.world;
        assert!(!w14.patho.arena.telemetry_available());
        assert!(w14.life.use_settled_interoception);
        assert!(w14.life.use_funded_target_slew);
        assert_eq!(w14.audit(), Ok(()));

        // Legacy GNSC v13 frame packed from WorldV13 must unpack cleanly, add provenance note,
        // preserve prepaid escrow and v13 flags, initialize all R2 flags to false, and maintain zero atomic drift.
        let raw_v13 = codec()
            .serialize(&sim_world::legacy_v13::WorldV13::from_world(&w))
            .unwrap();
        let env13 = encode_envelope_for_test(LEGACY_FORMAT_V13, &raw_v13);
        let unpacked_v13 = unpack_with_provenance(&env13).unwrap();
        assert_eq!(unpacked_v13.format_version, 13);
        assert!(unpacked_v13.provenance_notes.join("\n").contains("GNSC v13"));
        let w13 = unpacked_v13.world;
        assert!(w13.life.use_prepaid_stroke_escrow);
        assert_eq!(w13.life.organisms[0].stroke_prepaid_uj().to_bits(), 0.25f64.to_bits());
        assert!(!w13.life.use_settled_interoception);
        assert!(!w13.life.disable_sh_linear_slip());
        assert!(!w13.life.use_physical_modal_admission);
        assert!(!w13.life.disable_fixed_rollout_candidates);
        assert!(!w13.life.use_funded_target_slew);
        assert_eq!(w13.audit(), Ok(()));

        // Legacy GNSC v12 frame packed from WorldV12 must unpack cleanly, add provenance note,
        // preserve unified feeding / energetic germination / bed contacts, initialize prepaid escrow
        // flag and balances to false/0.0, and maintain zero atomic drift.
        let raw_v12 = codec()
            .serialize(&sim_world::legacy_v12::WorldV12::from_world(&w))
            .unwrap();
        let env12 = encode_envelope_for_test(LEGACY_FORMAT_V12, &raw_v12);
        let unpacked_v12 = unpack_with_provenance(&env12).unwrap();
        assert_eq!(unpacked_v12.format_version, 12);
        assert!(unpacked_v12.provenance_notes.join("\n").contains("GNSC v12"));
        let w12 = unpacked_v12.world;
        assert!(w12.life.use_unified_feeding_kernel);
        assert!(w12.life.use_energetic_germination);
        assert!(!w12.life.use_prepaid_stroke_escrow);
        assert!(!w12.life.use_settled_interoception);
        assert!(!w12.life.use_funded_target_slew);
        assert_eq!(w12.life.organisms[0].stroke_prepaid_uj(), 0.0);
        assert_eq!(w12.life.pending_bed_contacts.len(), 1);
        assert_eq!(w12.audit(), Ok(()));

        // Legacy GNSC v11 frame packed from WorldV11 must unpack cleanly, add provenance note,
        // initialize v12/v13 flags to false, and maintain zero atomic drift.
        let mut w_v11_src = World::new(830).unwrap();
        w_v11_src.life.apply_legacy_v9_defaults();
        w_v11_src.life.set_optical_modes(true, false, true);
        w_v11_src.life.set_predation_birth_modes(true, true);
        w_v11_src.life.set_stage_c_modes(true, true);
        w_v11_src.advance(99).unwrap();
        let raw_v11 = codec()
            .serialize(&sim_world::legacy_v11::WorldV11::from_world(&w_v11_src))
            .unwrap();
        let env11 = encode_envelope_for_test(LEGACY_FORMAT_V11, &raw_v11);
        let unpacked_v11 = unpack_with_provenance(&env11).unwrap();
        assert_eq!(unpacked_v11.format_version, 11);
        assert!(unpacked_v11.provenance_notes.join("\n").contains("GNSC v11"));
        let w11 = unpacked_v11.world;
        assert!(w11.life.disable_optical_relief);
        assert!(w11.life.use_swept_contact_predation);
        assert!(!w11.life.use_unified_feeding_kernel);
        assert!(!w11.life.use_energetic_germination);
        assert!(!w11.life.use_prepaid_stroke_escrow);
        assert_eq!(w11.audit(), Ok(()));

        // Version 10 header must be explicitly rejected (no silent decoding against ambiguous pre-cleanup v10).
        let mut env10 = packed_v15.clone();
        env10[4..8].copy_from_slice(&10u32.to_le_bytes());
        assert!(
            unpack_with_provenance(&env10).is_err(),
            "ambiguous version 10 checkpoint must be rejected after FORMAT bump to 15"
        );

        // Legacy GNSC v9 frame packed from WorldV9 must unpack cleanly, add provenance note,
        // initialize all post-v9 flags to false, and maintain zero atomic drift.
        let mut w_base = World::new(830).unwrap();
        w_base.life.apply_legacy_v9_defaults();
        w_base.advance(99).unwrap();
        let raw_v9 = codec()
            .serialize(&sim_world::legacy_v9::WorldV9::from_world(&w_base))
            .unwrap();
        let env9 = encode_envelope_for_test(LEGACY_FORMAT_V9, &raw_v9);
        let unpacked_v9 = unpack_with_provenance(&env9).unwrap();
        assert_eq!(unpacked_v9.format_version, 9);
        assert!(unpacked_v9.provenance_notes.join("\n").contains("GNSC v9"));
        let w9 = unpacked_v9.world;
        assert!(!w9.life.disable_optical_relief);
        assert!(!w9.life.use_projected_area_optical);
        assert!(!w9.life.enable_f2_same_layer_par);
        assert!(!w9.life.use_swept_contact_predation);
        assert!(!w9.life.use_non_interpenetrating_birth);
        assert!(!w9.life.use_age_expenditure_senescence);
        assert!(!w9.life.use_stock_dependent_sediment);
        assert!(!w9.life.use_unified_feeding_kernel);
        assert!(!w9.life.use_energetic_germination);
        assert!(!w9.life.use_prepaid_stroke_escrow);
        assert_eq!(w9.audit(), Ok(()));
    }

    #[test]
    fn stage_c_loads_real_v9_disk_checkpoint_with_senescence_alignment() {
        const PINNED_V9_HASH0: &str =
            "f6ec1a3780939cc5429ab2942799b886cb9becd25553b4a6836a2fcac6954bf4";
        const PINNED_V9_HASH16: &str =
            "fd98ed313183ad9de5688c0ee2e3bc9538de4157421232aff1f0d8a71ac12a16";
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/real_v9_fcd29af.gnsz"
        ));
        let raw = std::fs::read(path).expect("read pinned real_v9_fcd29af.gnsz fixture");
        let unpacked = unpack_with_provenance(&raw).expect("unpack pinned real v9 fixture");
        assert_eq!(unpacked.format_version, 9);
        assert_eq!(unpacked.source_blake3, PINNED_V9_HASH0);

        let mut w = unpacked.world;
        assert_eq!(w.tick, 12_928);
        assert_eq!(w.life.organisms.len(), 7_256);
        assert_eq!(w.life.spores.len(), 1);
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), w.initial);
        assert!(!w.life.disable_optical_relief);
        assert!(!w.life.use_projected_area_optical);
        assert!(!w.life.enable_f2_same_layer_par);
        assert!(!w.life.use_swept_contact_predation);
        assert!(!w.life.use_non_interpenetrating_birth);
        assert!(!w.life.use_age_expenditure_senescence);
        assert!(!w.life.use_stock_dependent_sediment);
        assert!(w
            .life
            .organisms
            .iter()
            .all(|o| o.last_senescence_tick() == 12_928));
        assert!(w
            .life
            .spores
            .iter()
            .all(|sp| sp.last_senescence_tick == sp.encyst_tick.min(12_928)));

        let v9_h0 = blake3::hash(
            &codec()
                .serialize(&sim_world::legacy_v9::WorldV9::from_world(&w))
                .unwrap(),
        )
        .to_hex()
        .to_string();
        assert_eq!(v9_h0, PINNED_V9_HASH0, "v9 fixture projection mismatch at t0");

        w.advance(12_928 + 16)
            .expect("deterministic 16-tick advance from pinned v9 fixture");
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.ledger.totals(), w.initial);
        let v9_h16 = blake3::hash(
            &codec()
                .serialize(&sim_world::legacy_v9::WorldV9::from_world(&w))
                .unwrap(),
        )
        .to_hex()
        .to_string();
        assert_eq!(v9_h16, PINNED_V9_HASH16, "v9 forward trajectory mismatch at +16t");
    }

    #[test]
    fn gnsc_v11_mid_window_replay_parity() {
        let mut w = World::new(811).unwrap();
        w.life.set_optical_modes(false, true, true);
        w.life.set_predation_birth_modes(true, true);
        w.life.set_stage_c_modes(true, true);
        // Advance to warm ecosystem state so multiple organisms, carries, and active ecology exist.
        w.advance(512).unwrap();
        w.life.cell_mobilize_rem[0] = 3_333;
        w.life.cell_remin_surf_rem[0] = 4_444;
        w.life.cell_remin_buried_rem[0] = 5_555;
        assert_eq!(w.audit(), Ok(()));

        // Ensure swept contacts actually occur cleanly if any biters coexist in same cell during window.
        let mut ref_w = w.clone();
        for offset in 0u64..8 {
            let snap_tick = 512 + offset;
            if offset > 0 {
                ref_w.advance(snap_tick).unwrap();
            }
            let (_h, packed) = pack(&ref_w).unwrap();
            let unpacked = unpack_with_provenance(&packed).unwrap();
            assert_eq!(unpacked.format_version, FORMAT);
            let mut resumed = unpacked.world;
            assert_eq!(
                resumed.hash().unwrap(),
                ref_w.hash().unwrap(),
                "pack/unpack hash mismatch at tick mod 8 == {offset}"
            );

            let mut expected = ref_w.clone();
            let target_tick = snap_tick + 64;
            expected.advance(target_tick).unwrap();
            resumed.advance(target_tick).unwrap();
            assert_eq!(resumed.audit(), Ok(()));
            assert_eq!(
                resumed.hash().unwrap(),
                expected.hash().unwrap(),
                "mid-window replay diverged from uninterrupted run for tick mod 8 == {offset}"
            );
        }

        // Telemetry switches ON vs OFF must leave authoritative World::hash() bit-identical.
        let mut w_tel = w.clone();
        let mut w_notel = w.clone();
        w_tel.life.track_predation_events = true;
        w_tel.life.track_stroke_telemetry = true;
        w_tel.life.track_mutation_stats = true;
        w_tel.life.track_ecology_ledger = true;
        w_tel.advance(512 + 64).unwrap();
        w_notel.advance(512 + 64).unwrap();
        assert_eq!(
            w_tel.hash().unwrap(),
            w_notel.hash().unwrap(),
            "telemetry toggle leaked into authoritative state hash"
        );

        // Thread-count invariance across 1 / 4 / 16 Rayon threads.
        let mut thread_hashes = Vec::new();
        for &n_threads in &[1usize, 4, 16] {
            let mut wt = w.clone();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .expect("build rayon thread pool");
            pool.install(|| {
                wt.advance(512 + 64).unwrap();
            });
            thread_hashes.push((n_threads, wt.hash().unwrap()));
        }
        assert_eq!(
            thread_hashes[0].1, thread_hashes[1].1,
            "1T vs 4T hash mismatch"
        );
        assert_eq!(
            thread_hashes[0].1, thread_hashes[2].1,
            "1T vs 16T hash mismatch"
        );
    }

    #[test]
    fn gnsc_v11_post_phase6_optical_birth_and_pending_pred_exact_replay() {
        let mut w = World::new(811).unwrap();
        w.life.mutations_enabled = false;
        w.life.set_optical_modes(false, true, true);
        w.life.set_p2_spatial_eps(0.15);
        w.life.set_predation_birth_modes(true, true);
        w.life.set_stage_c_modes(true, true);

        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let elev_s = w.geo.elevation_m(shelf_c, 0);
        let sea_s = w.geo.sea_level_m(0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let prey_pos = [0.1, 0.1, sea_s - 0.55 * depth_s];
        let next_oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 100;
        let template = w.life.organisms[0].clone();

        // Seed a mature sunlit canopy phototroph at t = 0, advance to tick 512 (pre-Phase-6),
        // then ensure a real production birth fires inside t = 512 (Phase 6b AFTER Phase 6a radiative
        // canopy populates `scratch_canopy_f2_dtau`, marking `canopy_cache_valid = false` cleanly).
        let g_photo = sim_life::development::anguilliform_swimmer_fixture();
        let m_can = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 200)
            .unwrap();
        let mut canopy_org = template.clone();
        canopy_org.id = next_oid + 2;
        canopy_org.parent = 0;
        canopy_org.second_parent = 0;
        canopy_org.birth_tick = 0;
        canopy_org.generation = 1;
        canopy_org.cell = shelf_c;
        canopy_org.position = [0.0, 0.0, sea_s - 0.25 * depth_s];
        canopy_org.biomass = m_can;
        canopy_org.atp_uj = 2_000_000;
        canopy_org.graph = sim_life::development::develop(&g_photo, 1.0, 0.0);
        canopy_org.expr = sim_life::development::express(&g_photo);
        *canopy_org.genome = g_photo.clone();
        canopy_org.nodes = canopy_org.graph.nodes.len();
        canopy_org.expr.photo = 0.9;
        canopy_org.graph_matches_genome = false;
        canopy_org.refresh_biomech_cache();
        w.life.organisms.push(canopy_org);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));

        // Run up to pre-Phase-6 tick 512 (`w.tick == 512`, before t = 512 runs in advance(513)? Wait: step() runs t = tick + 1 -> advance(511) puts w.tick = 511 so t = 512 runs on advance(512)!).
        w.advance(511).unwrap();
        let canopy_id = next_oid + 2;
        if let Some(can) = w.life.organisms.iter_mut().find(|o| o.id == canopy_id) {
            if can.biomass < 320 {
                can.biomass += sim_life::reactions::Reaction::Photosynthesis
                    .react(&mut w.ledger, 320 - can.biomass)
                    .unwrap();
            }
            can.atp_uj = 3_000_000;
            can.refresh_biomech_cache();
        }
        w.advance(512).unwrap();
        assert!(
            w.life
                .organisms
                .iter()
                .any(|o| o.parent == canopy_id && o.birth_tick == 512),
            "expected genuine production child born directly from canopy_org ({canopy_id}) during Phase 6b at tick 512"
        );
        assert!(
            !w.life.scratch_canopy_f2_dtau.is_empty(),
            "expected populated F2 dtau snapshot at Phase 6 tick 512"
        );

        // Post-Phase-6 (after t = 512): introduce colocated predator+prey so non-empty
        // pending_pred_contacts accumulates cleanly mid-window (`tick = 515`, `515 % 8 == 3`).
        let m_pred = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 80)
            .unwrap();
        let m_prey = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 48)
            .unwrap();
        let mut pred = template.clone();
        pred.id = next_oid;
        pred.parent = 0;
        pred.second_parent = 0;
        pred.birth_tick = 512;
        pred.generation = 1;
        pred.cell = shelf_c;
        pred.position = prey_pos;
        pred.biomass = m_pred;
        pred.atp_uj = 2_000_000;
        pred.expr.gut = 0.75;
        pred.expr.muscle = 0.45;
        pred.expr.neural = 0.65;
        pred.brain.w_act[2][0] = 4.0;
        pred.brain.forebrain.w_reflex[2].fill(4.0);
        pred.action_vec = [0.0, 0.0, 0.95, 0.0];
        pred.set_last_senescence_tick(512);
        pred.graph_matches_genome = false;
        pred.refresh_biomech_cache();
        w.life.organisms.push(pred);

        let mut prey = template;
        prey.id = next_oid + 1;
        prey.parent = 0;
        prey.second_parent = 0;
        prey.birth_tick = 512;
        prey.generation = 1;
        prey.cell = shelf_c;
        prey.position = prey_pos;
        prey.biomass = m_prey;
        prey.atp_uj = 500_000;
        prey.expr.mineral = 0.0;
        prey.expr.structure = 0.0;
        prey.graph.nodes[0].mineral = 0.0;
        prey.set_last_senescence_tick(512);
        prey.graph_matches_genome = false;
        prey.refresh_biomech_cache();
        w.life.organisms.push(prey);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));

        // Advance mid-window to tick 515 (`515 % 8 == 3`) and verify non-empty pending_pred_contacts.
        w.advance(515).unwrap();
        assert!(
            !w.life.pending_pred_contacts.is_empty(),
            "expected non-empty pending_pred_contacts during mid-window tick 515"
        );
        assert_eq!(w.audit(), Ok(()));

        let (_h, packed) = pack(&w).unwrap();
        let unpacked = unpack_with_provenance(&packed).unwrap();
        assert_eq!(unpacked.format_version, FORMAT);
        let mut expected = w;
        let mut resumed = unpacked.world;
        assert_eq!(resumed.audit(), Ok(()));
        assert_eq!(
            resumed.hash().unwrap(),
            expected.hash().unwrap(),
            "v11 cold unpack hash mismatch at tick 515"
        );

        for target in 516u64..=576 {
            expected.advance(target).unwrap();
            resumed.advance(target).unwrap();
            assert_eq!(
                resumed.hash().unwrap(),
                expected.hash().unwrap(),
                "post-Phase-6 optical + F2 + non-empty pending_pred_contacts replay diverged at tick {target}"
            );
        }
        assert_eq!(resumed.audit(), Ok(()));
    }

    fn make_seeded_org(
        template: &sim_life::Organism,
        id: u64,
        genome: protocol::Genome,
        cell: usize,
        pos: [f64; 3],
        biomass: i64,
        atp_uj: i64,
    ) -> sim_life::Organism {
        let mut org = template.clone();
        org.id = id;
        org.parent = 0;
        org.second_parent = 0;
        org.birth_tick = 0;
        org.generation = 1;
        org.cell = cell;
        org.position = pos;
        org.biomass = biomass;
        org.atp_uj = atp_uj;
        org.body_water_umol = 0;
        *org.autotrophic_stock_mut() = 0.0;
        org.set_last_senescence_tick(0);
        org.set_stroke_prepaid_uj(0.0);
        org.graph = sim_life::development::develop(&genome, 1.0, 0.0);
        org.expr = sim_life::development::express(&genome);
        *org.genome = genome;
        org.nodes = org.graph.nodes.len();
        org.mechanics = sim_life::mechanics::Mechanics::from_graph(&org.graph, pos);
        org.graph_matches_genome = false;
        org.refresh_biomech_cache();
        org
    }

    #[test]
    fn gnsc_v15_preloaded_actuator_continuity_and_revision_roundtrip() {
        let mut w = World::new(815).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_funded_target_slew = true;
        w.life.use_prepaid_stroke_escrow = true;

        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let elev_s = w.geo.elevation_m(shelf_c, 0);
        let sea_s = w.geo.sea_level_m(0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let g_hydro = sim_life::development::eight_form_fixtures()[6].1.clone();
        let m_org = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 240)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        let next_oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 10;
        let template = w.life.organisms[0].clone();
        let mut org = make_seeded_org(
            &template,
            next_oid,
            g_hydro,
            shelf_c,
            [0.0, 0.0, sea_s - 0.45 * depth_s],
            m_org,
            500_000,
        );
        org.graph.revision = 3;
        org.expr.neural = 0.7;
        org.expr.muscle = 0.6;
        org.expr.photo = 0.0;
        org.brain.w_act[0].fill(2.5);
        org.brain.forebrain.w_reflex[0].fill(2.5);
        org.refresh_biomech_cache();
        w.life.organisms.push(org);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));

        w.advance(16).unwrap();
        {
            let target = w
                .life
                .organisms
                .iter_mut()
                .find(|o| o.id == next_oid)
                .expect("seeded hydro organism alive");
            assert_eq!(target.graph.revision, 3);
            w.life.spent_uj += i128::from(target.atp_uj);
            target.atp_uj = 0;
            target.set_stroke_prepaid_uj(0.375);
        }
        assert_eq!(w.audit(), Ok(()));

        let (_h, packed) = pack(&w).unwrap();
        assert_eq!(u32::from_le_bytes(packed[4..8].try_into().unwrap()), 15);
        let unpacked = unpack_with_provenance(&packed).unwrap();
        assert_eq!(unpacked.format_version, 15);
        assert!(unpacked.provenance_notes.is_empty());

        let mut expected = w;
        let mut resumed = unpacked.world;
        assert_eq!(resumed.audit(), Ok(()));
        assert_eq!(resumed.hash().unwrap(), expected.hash().unwrap());
        let r_org = resumed
            .life
            .organisms
            .iter()
            .find(|o| o.id == next_oid)
            .unwrap();
        assert_eq!(r_org.graph.revision, 3);
        assert_eq!(r_org.atp_uj, 0);
        assert_eq!(r_org.stroke_prepaid_uj().to_bits(), 0.375f64.to_bits());

        for t in (expected.tick + 1)..=(expected.tick + 16) {
            expected.advance(t).unwrap();
            resumed.advance(t).unwrap();
            assert_eq!(resumed.hash().unwrap(), expected.hash().unwrap(), "tick {t}");
        }
        assert_eq!(resumed.life.stroke_work_closure_violations, 0);
        assert_eq!(resumed.audit(), Ok(()));
        for (a, b) in expected.life.organisms.iter().zip(resumed.life.organisms.iter()) {
            assert_eq!(a.id, b.id);
            for k in 0..3 {
                assert_eq!(a.position[k].to_bits(), b.position[k].to_bits());
            }
        }
    }

    #[test]
    fn gnsc_v15_post_topology_edit_roundtrip() {
        let mut w = World::new(816).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_funded_target_slew = true;
        w.life.use_prepaid_stroke_escrow = true;

        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let elev_s = w.geo.elevation_m(shelf_c, 0);
        let sea_s = w.geo.sea_level_m(0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let g_swim = sim_life::development::anguilliform_swimmer_fixture();
        let m_org = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 320)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        let next_oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 10;
        let template = w.life.organisms[0].clone();
        let mut org = make_seeded_org(
            &template,
            next_oid,
            g_swim,
            shelf_c,
            [0.0, 0.0, sea_s - 0.5 * depth_s],
            m_org,
            1_000_000,
        );
        org.nodes = 3;
        org.expr.neural = 0.7;
        org.expr.muscle = 0.6;
        org.brain.w_act[0].fill(2.0);
        org.brain.forebrain.w_reflex[0].fill(2.0);
        org.refresh_biomech_cache();
        w.life.organisms.push(org);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));
        w.advance(8).unwrap();

        // 1. Growth edit.
        {
            let o = w.life.organisms.iter_mut().find(|o| o.id == next_oid).unwrap();
            o.nodes += 1;
            o.mechanics.sync_node_masses(&o.graph);
            o.refresh_biomech_cache();
        }
        let (_h1, p1) = pack(&w).unwrap();
        let mut r1 = unpack_with_provenance(&p1).unwrap().world;
        let mut e1 = w.clone();
        e1.advance(e1.tick + 8).unwrap();
        r1.advance(r1.tick + 8).unwrap();
        assert_eq!(e1.hash().unwrap(), r1.hash().unwrap());

        // 2. Regeneration revision bump.
        w = e1;
        {
            let o = w.life.organisms.iter_mut().find(|o| o.id == next_oid).unwrap();
            o.graph.revision = o.graph.revision.saturating_add(1);
            o.refresh_biomech_cache();
        }
        let (_h2, p2) = pack(&w).unwrap();
        let mut r2 = unpack_with_provenance(&p2).unwrap().world;
        let mut e2 = w.clone();
        e2.advance(e2.tick + 8).unwrap();
        r2.advance(r2.tick + 8).unwrap();
        assert_eq!(e2.hash().unwrap(), r2.hash().unwrap());

        // 3. Limb severing (from canonical 4+ node state).
        let mut w_sev = World::new(816).unwrap();
        w_sev.life.mutations_enabled = false;
        w_sev.life.use_funded_target_slew = true;
        w_sev.life.use_prepaid_stroke_escrow = true;
        let m_sev = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w_sev.ledger, 320)
            .unwrap();
        w_sev
            .ocean_chem
            .reconcile_with_ledger(&w_sev.geo, w_sev.tick, &w_sev.ledger);
        let sev_oid = w_sev.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 10;
        let tmpl_sev = w_sev.life.organisms[0].clone();
        let mut org_sev = make_seeded_org(
            &tmpl_sev,
            sev_oid,
            sim_life::development::anguilliform_swimmer_fixture(),
            shelf_c,
            [0.0, 0.0, sea_s - 0.5 * depth_s],
            m_sev,
            1_000_000,
        );
        org_sev.expr.neural = 0.7;
        org_sev.expr.muscle = 0.6;
        org_sev.brain.w_act[0].fill(2.0);
        org_sev.brain.forebrain.w_reflex[0].fill(2.0);
        org_sev.refresh_biomech_cache();
        w_sev.life.organisms.push(org_sev);
        w_sev.life.organisms.sort_by_key(|o| (o.cell, o.id));
        w_sev.advance(4).unwrap();
        let (sev_cell, sev_bio) = {
            let idx = w_sev.life.organisms.iter().position(|o| o.id == sev_oid).unwrap();
            let v_last = w_sev.life.organisms[idx].nodes.saturating_sub(1);
            let (_, lost, _) = w_sev.life.organisms[idx]
                .sever_limb_with_map(v_last, &mut w_sev.ledger)
                .unwrap();
            (w_sev.life.organisms[idx].cell, lost)
        };
        w_sev.life.deposit_bed_detritus(sev_cell, sev_bio);
        let (_h3, p3) = pack(&w_sev).unwrap();
        let mut r3 = unpack_with_provenance(&p3).unwrap().world;
        let mut e3 = w_sev;
        assert_eq!(e3.audit(), Ok(()));
        assert_eq!(r3.audit(), Ok(()));
        e3.advance(e3.tick + 8).unwrap();
        r3.advance(r3.tick + 8).unwrap();
        assert_eq!(e3.hash().unwrap(), r3.hash().unwrap());
        assert_eq!(r3.audit(), Ok(()));
    }

    #[test]
    fn gnsc_v15_track_strokes_observer_invariance() {
        let mut w_off = World::new(817).unwrap();
        w_off.life.mutations_enabled = false;
        w_off.life.use_funded_target_slew = false;
        w_off.life.use_prepaid_stroke_escrow = false;

        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let sea_s = w_off.geo.sea_level_m(0);
        let elev_s = w_off.geo.elevation_m(shelf_c, 0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let g_swim = sim_life::development::anguilliform_swimmer_fixture();
        let m_org = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w_off.ledger, 260)
            .unwrap();
        w_off.ocean_chem.reconcile_with_ledger(&w_off.geo, w_off.tick, &w_off.ledger);
        let oid = w_off.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 10;
        let template = w_off.life.organisms[0].clone();
        let mut org = make_seeded_org(
            &template,
            oid,
            g_swim,
            shelf_c,
            [0.0, 0.0, sea_s - 0.5 * depth_s],
            m_org,
            1_000_000,
        );
        org.expr.neural = 0.7;
        org.expr.muscle = 0.6;
        org.brain.w_act[0].fill(2.5);
        org.brain.forebrain.w_reflex[0].fill(2.5);
        org.refresh_biomech_cache();
        w_off.life.organisms.push(org);
        w_off.life.organisms.sort_by_key(|o| (o.cell, o.id));

        let mut w_on = w_off.clone();
        w_off.life.track_stroke_telemetry = false;
        w_on.life.track_stroke_telemetry = true;

        w_off.advance(16).unwrap();
        w_on.advance(16).unwrap();
        assert_eq!(w_off.hash().unwrap(), w_on.hash().unwrap());
        let (_h_off, p_off) = pack(&w_off).unwrap();
        let (_h_on, p_on) = pack(&w_on).unwrap();
        assert_eq!(p_off, p_on, "track_strokes must not leak into GNSC v15 wire");
    }

    #[test]
    fn gnsc_v15_rejects_malformed_actuator_energy_wire() {
        let mut w = World::new(818).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_funded_target_slew = true;
        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let sea_s = w.geo.sea_level_m(0);
        let elev_s = w.geo.elevation_m(shelf_c, 0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let g_swim = sim_life::development::anguilliform_swimmer_fixture();
        let m_org = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 260)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        let oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 10;
        let template = w.life.organisms[0].clone();
        let mut org = make_seeded_org(
            &template,
            oid,
            g_swim,
            shelf_c,
            [0.0, 0.0, sea_s - 0.5 * depth_s],
            m_org,
            1_000_000,
        );
        org.graph.revision = 7;
        org.expr.neural = 0.7;
        org.expr.muscle = 0.6;
        org.brain.w_act[0].fill(2.5);
        org.brain.forebrain.w_reflex[0].fill(2.5);
        org.refresh_biomech_cache();
        w.life.organisms.push(org);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));
        w.advance(4).unwrap();

        let target = w.life.organisms.iter().find(|o| o.id == oid).unwrap();
        let raw = codec().serialize(target).unwrap();
        assert!(codec().deserialize::<sim_life::Organism>(&raw).is_ok());

        let hdr = [
            target.graph.revision.to_le_bytes()[0],
            target.graph.revision.to_le_bytes()[1],
            target.graph.revision.to_le_bytes()[2],
            target.graph.revision.to_le_bytes()[3],
            1u8,
            target.nodes as u8,
            u8::from(target.mechanics.swim_pitched),
        ];
        let search_start = raw.len().saturating_sub(4096);
        let pos = raw[search_start..]
            .windows(hdr.len())
            .rposition(|win| win == hdr)
            .map(|rel| search_start + rel)
            .expect("locate v15 ActuatorEnergyWire header in serialized Organism");

        let mut bad_sig = raw.clone();
        bad_sig[pos + 7] ^= 1;
        assert!(
            codec().deserialize::<sim_life::Organism>(&bad_sig).is_err(),
            "corrupt struct_sig must fail Organism::deserialize"
        );

        let nh = u64::from_le_bytes(raw[pos + 15..pos + 23].try_into().unwrap()) as usize;
        let hydro_len_off = pos + 23 + nh * 8;
        assert_eq!(
            u64::from_le_bytes(raw[hydro_len_off..hydro_len_off + 8].try_into().unwrap()),
            target.nodes as u64
        );
        let mut bad_nan = raw.clone();
        bad_nan[hydro_len_off + 8..hydro_len_off + 16].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(
            codec().deserialize::<sim_life::Organism>(&bad_nan).is_err(),
            "NaN actuator target must fail Organism::deserialize"
        );

        let mut bad_neg = raw.clone();
        bad_neg[hydro_len_off + 8..hydro_len_off + 16].copy_from_slice(&(-0.5f64).to_le_bytes());
        assert!(
            codec().deserialize::<sim_life::Organism>(&bad_neg).is_err(),
            "negative hydro target must fail Organism::deserialize"
        );

        let mut bad_wire_org = target.clone();
        bad_wire_org.mechanics.set_pending_valid_for_test(true);
        assert!(
            codec().serialize(&bad_wire_org).is_err(),
            "uncommitted pending actuator state must fail Organism::serialize"
        );
    }

    #[test]
    fn gnsc_v14_legacy_provenance_and_v15_refusal_telemetry_roundtrip() {
        use protocol::chemistry::{Pool, Species};
        let mut w = World::new(819).unwrap();
        let org0_id = w.life.organisms[0].id;
        let org0_cell = w.life.organisms[0].cell;
        let g0 = w.life.organisms[0].genome.as_ref().clone();
        w.patho.ensure_host(org0_id);
        let extra = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, protocol::STRAIN_CAP as i64 + 64)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        w.life.organisms[0].biomass += extra;

        w.patho.arena.reset_refusal_telemetry_at(12);
        let r = w
            .patho
            .arena
            .try_insert_excised(12, 0x1111, 0x2222, [None, None])
            .unwrap()
            .unwrap();
        w.life.organisms[0].biomass -= 1;
        w.patho
            .inoculate_host(org0_id, r, 1, false, Pool::Living, &mut w.ledger)
            .unwrap();
        let mut g1 = g0.clone();
        g1.loci[0].weights[0] ^= 7;
        let d = w
            .patho
            .arena
            .try_mutate_daughter(5, 13, 1, r, &g1, true, 1.0, 1)
            .unwrap();
        assert_ne!(d, r);
        w.life.organisms[0].biomass -= 1;
        w.ledger
            .transfer(Pool::Living, Pool::Particles, Species::Organic, 1)
            .unwrap();
        w.patho
            .field
            .deposit_particles(org0_cell, d, 1, &mut w.ledger, Some(&mut w.patho.arena))
            .unwrap();
        let cells_n = w.patho.field.cells.len();
        let mut k = 0u64;
        while w.patho.arena.active_count() < protocol::STRAIN_CAP {
            let s = w
                .patho
                .arena
                .try_insert_excised(20 + k, 0xA000 ^ k, 0xB000 ^ k, [None, None])
                .unwrap()
                .unwrap();
            let c = (k as usize) % cells_n;
            w.life.organisms[0].biomass -= 1;
            w.ledger
                .transfer(Pool::Living, Pool::Particles, Species::Organic, 1)
                .unwrap();
            let ov = w
                .patho
                .field
                .deposit_particles(c, s, 1, &mut w.ledger, Some(&mut w.patho.arena))
                .unwrap();
            assert_eq!(ov, 0, "expected cell capacity across {cells_n} cells for STRAIN_CAP");
            k += 1;
        }
        assert_eq!(w.audit(), Ok(()));
        assert_eq!(w.patho.arena.try_insert_excised(900, 1, 2, [None, None]).unwrap(), None);
        w.patho.arena.record_refused_mass(9);
        assert_eq!(
            w.patho
                .arena
                .try_mutate_daughter(5, 901, 2, r, &g1, true, 1.0, 99)
                .unwrap(),
            r
        );
        w.patho.arena.record_refused_mass(11);

        let snap = w.patho.arena.refusal_telemetry_snapshot().expect("telemetry available");
        assert!(snap.excision_capacity_refusals > 0);
        assert!(snap.mutation_capacity_refusals > 0);
        assert!(snap.accepted_changed_daughters > 0);
        assert!(snap.refused_changed_daughters > 0);
        assert!(snap.saturated_ticks > 0);
        assert_eq!(snap.affected_mass_umol, 20);
        assert_eq!(snap.peak_arena_occupancy, protocol::STRAIN_CAP);

        let (_h15, env15) = pack(&w).unwrap();
        let u15 = unpack_with_provenance(&env15).unwrap();
        assert_eq!(u15.format_version, 15);
        assert!(u15.world.patho.arena.telemetry_available());
        assert_eq!(u15.world.patho.arena.refusal_telemetry_snapshot(), Some(snap));

        let raw14 = codec()
            .serialize(&sim_world::legacy_v14::WorldV14::from_world(&w))
            .unwrap();
        let env14 = encode_envelope_for_test(LEGACY_FORMAT_V14, &raw14);
        let u14 = unpack_with_provenance(&env14).unwrap();
        assert_eq!(u14.format_version, 14);
        assert!(!u14.world.patho.arena.telemetry_available());
        assert_eq!(u14.world.patho.arena.refusal_telemetry_snapshot(), None);
        let joined = u14.provenance_notes.join("\n");
        assert!(joined.contains("GNSC v14"));
        assert!(joined.contains("pre-v15 viral refusal telemetry unavailable"));
        assert_eq!(u14.world.audit(), Ok(()));
    }

    #[test]
    fn gnsc_v15_active_legged_walker_history_replay_roundtrip() {
        let mut w = World::new(819).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_funded_target_slew = true;
        w.life.use_prepaid_stroke_escrow = true;

        let sp = sim_life::sphere::sphere();
        let n_cells = sp.neighbors.len();
        let sea0 = w.geo.sea_level_m(0);
        let dry_c = (0..n_cells)
            .find(|&c| {
                let z = w.geo.elevation_m(c, 0);
                z.is_finite() && z > sea0 + 0.5
            })
            .expect("need finite dry land cell in World::new");
        let dry_elev = w.geo.elevation_m(dry_c, 0);
        let shelf_c = sp.default_shelf_cells[0];
        let shelf_elev = w.geo.elevation_m(shelf_c, 0);
        let depth_s = (sea0 - shelf_elev).max(1.0);

        let m_walk = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 320)
            .unwrap();
        let m_swim = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 280)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);

        let next_oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 10;
        let template = w.life.organisms[0].clone();

        // Active articulated legged walker (`o.land = None`, `nodes = 7` from walker fixture).
        let walk_genome = sim_life::development::eight_form_fixtures()[5].1.clone();
        let mut walker = make_seeded_org(
            &template,
            next_oid,
            walk_genome,
            dry_c,
            [0.0, 0.0, dry_elev + 0.02],
            m_walk,
            1_000_000,
        );
        walker.nodes = 7.min(walker.graph.nodes.len());
        walker.expr.photo = 0.0;
        walker.expr.muscle = 0.45;
        walker.expr.neural = 0.25;
        walker.sessile_anchored = false;
        walker.mechanics = sim_life::mechanics::Mechanics::from_graph(&walker.graph, walker.position);
        walker.mechanics.align_legged_upright(&walker.graph, 0.25);
        walker.action_vec = [0.85, 0.05, 0.0, 0.0];
        walker.cpg.amplitude = 0.85;
        walker.refresh_biomech_cache();

        // Active pelagic swimmer.
        let swim_genome = sim_life::development::anguilliform_swimmer_fixture();
        let mut swimmer = make_seeded_org(
            &template,
            next_oid + 1,
            swim_genome,
            shelf_c,
            [0.1, -0.1, sea0 - 0.5 * depth_s],
            m_swim,
            1_000_000,
        );
        swimmer.expr.photo = 0.0;
        swimmer.expr.muscle = 0.55;
        swimmer.expr.neural = 0.40;
        swimmer.action_vec = [1.0, 0.1, 0.0, 0.0];
        swimmer.cpg.amplitude = 0.85;
        swimmer.brain.forebrain.w_reflex[0].fill(2.0);
        swimmer.refresh_biomech_cache();

        w.life.organisms.push(walker);
        w.life.organisms.push(swimmer);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));

        let path = std::env::temp_dir().join(format!(
            "genesis-v15-walker-replay-{}.sqlite",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let mut db = History::open(&path).unwrap();
        db.create(0, "canonical", &w).unwrap();

        let mut traces_1 = Vec::new();
        for t in 1..=8u64 {
            w.advance(t).unwrap();
            traces_1.push(Trace::observe(&w));
        }
        assert!(
            w.life
                .organisms
                .iter()
                .find(|o| o.id == next_oid)
                .expect("walker alive at t=8")
                .mechanics
                .has_legged_actuator_history(),
            "walker must have active legged actuator history before snapshot"
        );
        db.commit(0, &w, &traces_1, true).unwrap();

        let snap_r = db.restore_with_provenance(0, 8).unwrap();
        assert_eq!(snap_r.world.hash().unwrap(), w.hash().unwrap());
        assert_eq!(snap_r.world.audit(), Ok(()));

        let mut traces_2 = Vec::new();
        let mut expected_12_hash = None;
        for t in 9..=16u64 {
            w.advance(t).unwrap();
            traces_2.push(Trace::observe(&w));
            if t == 12 {
                expected_12_hash = Some(w.hash().unwrap());
            }
        }
        db.commit(0, &w, &traces_2, false).unwrap();

        let mid_r = db.restore_with_provenance(0, 12).unwrap();
        assert_eq!(mid_r.world.tick, 12);
        assert_eq!(mid_r.world.audit(), Ok(()));
        assert_eq!(
            mid_r.world.hash().unwrap(),
            expected_12_hash.unwrap(),
            "indexed History replay at t=12 diverged with active walker+swimmer"
        );

        let end_r = db.restore_with_provenance(0, 16).unwrap();
        assert_eq!(end_r.world.tick, 16);
        assert_eq!(end_r.world.audit(), Ok(()));
        assert_eq!(
            end_r.world.hash().unwrap(),
            w.hash().unwrap(),
            "indexed History replay at t=16 diverged with active walker+swimmer"
        );
        drop(db);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gnsc_v15_diagnostic_viral_policy_roundtrip_and_v14_defaults() {
        use protocol::chemistry::{Pool, Species};
        let mut w = World::new(820).unwrap();
        w.life.mutations_enabled = false;
        w.patho
            .arena
            .try_set_diagnostic_cap_overrides(16_384, 8_192)
            .unwrap();
        let cells_n = sim_life::sphere::sphere().neighbors.len();
        let extra = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 5_000)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        w.life.organisms[0].biomass += extra;
        assert!(w.life.organisms[0].biomass >= 5_000);
        for k in 0..4_150usize {
            let sid = w
                .patho
                .arena
                .try_insert_excised(10 + (k as u64), 0xC000 ^ (k as u64), 0xD000 ^ (k as u64), [None, None])
                .unwrap()
                .expect("16384 diagnostic cap must admit 4150 strains");
            let c = k % cells_n;
            w.life.organisms[0].biomass -= 1;
            w.ledger
                .transfer(Pool::Living, Pool::Particles, Species::Organic, 1)
                .unwrap();
            let ov = w
                .patho
                .field
                .deposit_particles(c, sid, 1, &mut w.ledger, Some(&mut w.patho.arena))
                .unwrap();
            assert_eq!(ov, 0);
        }
        assert!(w.patho.arena.active_count() > protocol::STRAIN_CAP);
        assert_eq!(w.audit(), Ok(()));

        let (_h15, packed15) = pack(&w).unwrap();
        let u15 = unpack_with_provenance(&packed15).unwrap();
        assert_eq!(u15.format_version, 15);
        let mut r15 = u15.world;
        assert_eq!(r15.patho.arena.effective_cap(), 16_384);
        assert_eq!(r15.patho.arena.effective_phase2_threshold(), 8_192);
        assert_eq!(r15.audit(), Ok(()));
        assert_eq!(r15.hash().unwrap(), w.hash().unwrap());

        w.advance(w.tick + 8).unwrap();
        r15.advance(r15.tick + 8).unwrap();
        assert_eq!(r15.hash().unwrap(), w.hash().unwrap());
        assert_eq!(r15.audit(), Ok(()));

        // Legacy GNSC v14 default policy check (`4096 / 2048` on clean <=4096 world).
        let mut w_small = World::new(821).unwrap();
        let raw14 = codec()
            .serialize(&sim_world::legacy_v14::WorldV14::from_world(&w_small))
            .unwrap();
        let env14 = encode_envelope_for_test(LEGACY_FORMAT_V14, &raw14);
        let u14 = unpack_with_provenance(&env14).unwrap();
        assert_eq!(u14.world.patho.arena.effective_cap(), protocol::STRAIN_CAP);
        assert_eq!(
            u14.world.patho.arena.effective_phase2_threshold(),
            protocol::STRAIN_CAP / 2
        );
        w_small.advance(w_small.tick + 4).unwrap();
        assert_eq!(w_small.audit(), Ok(()));
    }

    #[test]
    fn gnsc_v15_cache_invalidation_and_restore_post_severance_bit_exact_parity() {
        let assert_populated_hinge_wire = |org: &sim_life::Organism| {
            let raw = codec().serialize(org).unwrap();
            let hdr = [
                org.graph.revision.to_le_bytes()[0],
                org.graph.revision.to_le_bytes()[1],
                org.graph.revision.to_le_bytes()[2],
                org.graph.revision.to_le_bytes()[3],
                1u8,
                org.nodes as u8,
                u8::from(org.mechanics.swim_pitched),
            ];
            let search_start = raw.len().saturating_sub(8192);
            let pos = raw[search_start..]
                .windows(hdr.len())
                .rposition(|win| win == hdr)
                .map(|rel| search_start + rel)
                .expect("seeded swimmer must carry non-null v15 ActuatorEnergyWire");
            let nh = u64::from_le_bytes(raw[pos + 15..pos + 23].try_into().unwrap()) as usize;
            assert!(nh >= 4, "expected >= 4 active hinges, got {nh}");
            let hydro_len_off = pos + 23 + nh * 8;
            let n_wire = u64::from_le_bytes(
                raw[hydro_len_off..hydro_len_off + 8].try_into().unwrap(),
            ) as usize;
            assert_eq!(n_wire, org.nodes);
            let hu_off = hydro_len_off + 8 + n_wire * 8;
            assert_eq!(
                u64::from_le_bytes(raw[hu_off..hu_off + 8].try_into().unwrap()) as usize,
                nh
            );
            let any_pos_hinge_u = (0..nh).any(|k| {
                let s = hu_off + 8 + k * 8;
                f64::from_le_bytes(raw[s..s + 8].try_into().unwrap()) > 0.0
            });
            assert!(
                any_pos_hinge_u,
                "seeded swimmer must have positive prev_hinge_u_j before cut"
            );
        };

        let assert_warm_inval_restored_cut_parity =
            |w: &mut World, idx: usize, sea_s: f64, elev_s: f64, label: &str| {
                let warm_pre = w.life.organisms[idx].clone();
                let (h0, s0) = pack(w).unwrap();
                w.life.organisms[idx].mechanics.invalidate_cache();
                let (h1, s1) = pack(w).unwrap();
                assert_eq!(h0, h1, "{label} pre-cut GNSC hash mismatch");
                assert_eq!(s0, s1, "{label} pre-cut GNSC bytes mismatch");

                let restored = unpack_with_provenance(&s1).unwrap();
                assert_eq!(restored.format_version, 15);
                let mut o_warm = warm_pre;
                let mut o_inval = w.life.organisms[idx].clone();
                let mut o_rest = restored.world.life.organisms[idx].clone();

                let mut led_w = w.ledger.clone();
                let mut led_i = w.ledger.clone();
                let mut led_r = restored.world.ledger.clone();
                let tail_idx = o_warm.nodes - 1;
                let (rw, lw) = o_warm.sever_limb_with_loss(tail_idx, &mut led_w).unwrap();
                let (ri, li) = o_inval.sever_limb_with_loss(tail_idx, &mut led_i).unwrap();
                let (rr, lr) = o_rest.sever_limb_with_loss(tail_idx, &mut led_r).unwrap();
                assert_eq!(rw, ri, "{label} removed count");
                assert_eq!(rw, rr, "{label} restored removed count");
                assert_eq!(lw, li, "{label} lost biomass");
                assert_eq!(lw, lr, "{label} restored lost biomass");

                let bytes_w = codec().serialize(&o_warm).unwrap();
                let bytes_i = codec().serialize(&o_inval).unwrap();
                let bytes_r = codec().serialize(&o_rest).unwrap();
                assert_eq!(
                    bytes_w, bytes_i,
                    "{label}: cache-invalidated post-severance Organism bytes diverged from warm"
                );
                assert_eq!(
                    bytes_w, bytes_r,
                    "{label}: GNSC-restored post-severance Organism bytes diverged from warm"
                );

                let env = sim_life::mechanics::StepEnv {
                    water: sim_life::mechanics::MediumProps::water(),
                    air: sim_life::mechanics::MediumProps::vacuum(),
                    sea_level_m: sea_s,
                    ground_z_m: elev_s,
                    ground_mu: 0.0,
                    gravity_ms2: 0.0,
                    current: [0.15, -0.08, 0.0],
                    wind: [0.0; 3],
                };
                let drive = [0.85, -0.7, 0.75, -0.6, 0.5, -0.45, 0.3, -0.25];
                for budget in [0.0f64, 1.0f64] {
                    let (_, _, _, aw) = o_warm
                        .mechanics
                        .step_3d_driven_cpg_with_work_audit_budget(
                            &o_warm.graph, &drive, 0.5, 0.05, &env, Some(budget), true,
                        );
                    let (_, _, _, ai) = o_inval
                        .mechanics
                        .step_3d_driven_cpg_with_work_audit_budget(
                            &o_inval.graph, &drive, 0.5, 0.05, &env, Some(budget), true,
                        );
                    let (_, _, _, ar) = o_rest
                        .mechanics
                        .step_3d_driven_cpg_with_work_audit_budget(
                            &o_rest.graph, &drive, 0.5, 0.05, &env, Some(budget), true,
                        );
                    assert_eq!(
                        aw.act_work_pos_j.to_bits(),
                        ai.act_work_pos_j.to_bits(),
                        "{label} budget={budget} inval work"
                    );
                    assert_eq!(
                        aw.act_work_pos_j.to_bits(),
                        ar.act_work_pos_j.to_bits(),
                        "{label} budget={budget} restored work"
                    );
                    assert_eq!(aw.balance.balance_violation_substeps, 0);
                    assert_eq!(ai.balance.balance_violation_substeps, 0);
                    assert_eq!(ar.balance.balance_violation_substeps, 0);
                    for ni in 0..o_warm.mechanics.pos.len() {
                        assert_eq!(
                            o_warm.mechanics.pos[ni].map(f64::to_bits),
                            o_inval.mechanics.pos[ni].map(f64::to_bits),
                            "{label} budget={budget} inval pos[{ni}]"
                        );
                        assert_eq!(
                            o_warm.mechanics.pos[ni].map(f64::to_bits),
                            o_rest.mechanics.pos[ni].map(f64::to_bits),
                            "{label} budget={budget} restored pos[{ni}]"
                        );
                        assert_eq!(
                            o_warm.mechanics.velocity[ni].map(f64::to_bits),
                            o_inval.mechanics.velocity[ni].map(f64::to_bits),
                            "{label} budget={budget} inval vel[{ni}]"
                        );
                        assert_eq!(
                            o_warm.mechanics.velocity[ni].map(f64::to_bits),
                            o_rest.mechanics.velocity[ni].map(f64::to_bits),
                            "{label} budget={budget} restored vel[{ni}]"
                        );
                    }
                }
            };

        let mut w = World::new(822).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_funded_target_slew = true;
        w.life.use_prepaid_stroke_escrow = true;
        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let sea_s = w.geo.sea_level_m(0);
        let elev_s = w.geo.elevation_m(shelf_c, 0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let g_swim = sim_life::development::anguilliform_swimmer_fixture();
        let m_org = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 260)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        let oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 20;
        let template = w.life.organisms[0].clone();
        let mut org = make_seeded_org(
            &template,
            oid,
            g_swim.clone(),
            shelf_c,
            [0.0, 0.0, sea_s - 0.5 * depth_s],
            m_org,
            1_000_000,
        );
        org.expr.neural = 0.7;
        org.expr.muscle = 0.6;
        org.brain.w_act[0].fill(2.5);
        org.brain.forebrain.w_reflex[0].fill(2.5);
        org.refresh_biomech_cache();
        w.life.organisms.push(org);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));
        w.advance(4).unwrap();

        let idx = w
            .life
            .organisms
            .iter()
            .position(|o| o.id == oid)
            .expect("seeded swimmer present");
        assert_populated_hinge_wire(&w.life.organisms[idx]);

        // 1. Aligned swimmer: warm vs invalidated vs GNSC-restored.
        let mut w_aligned = w.clone();
        assert_warm_inval_restored_cut_parity(&mut w_aligned, idx, sea_s, elev_s, "aligned");

        // 2. Pending revision edit: must reject unreconciled pack(&w), then pass bit-exactly after reconcile.
        let mut w_rev = w;
        {
            let o = &mut w_rev.life.organisms[idx];
            o.graph.revision = o.graph.revision.wrapping_add(1);
        }
        assert!(
            pack(&w_rev).is_err(),
            "unreconciled pending revision bump must fail GNSC pack(&w)"
        );
        w_rev.life.organisms[idx].refresh_biomech_cache();
        assert_populated_hinge_wire(&w_rev.life.organisms[idx]);
        assert_warm_inval_restored_cut_parity(&mut w_rev, idx, sea_s, elev_s, "pending_revision");

        // 3. Pending growth (7 -> 8 nodes): must reject unreconciled pack(&w), then pass bit-exactly after reconcile.
        let mut w_grow = World::new(823).unwrap();
        w_grow.life.mutations_enabled = false;
        w_grow.life.use_funded_target_slew = true;
        w_grow.life.use_prepaid_stroke_escrow = true;
        let sea_g = w_grow.geo.sea_level_m(0);
        let elev_g = w_grow.geo.elevation_m(shelf_c, 0);
        let depth_g = (sea_g - elev_g).max(1.0);
        let m_grow = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w_grow.ledger, 260)
            .unwrap();
        w_grow
            .ocean_chem
            .reconcile_with_ledger(&w_grow.geo, w_grow.tick, &w_grow.ledger);
        let oid_g = w_grow.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 30;
        let tmpl_g = w_grow.life.organisms[0].clone();
        let mut org_g = make_seeded_org(
            &tmpl_g,
            oid_g,
            g_swim,
            shelf_c,
            [0.0, 0.0, sea_g - 0.5 * depth_g],
            m_grow,
            1_000_000,
        );
        org_g.nodes = 7;
        org_g.mechanics = sim_life::mechanics::Mechanics::default();
        org_g.mechanics.swim_pitched =
            sim_life::mechanics::rest_body_axis(&org_g.graph, 8)[2].abs() > 0.5;
        for _ in 0..7 {
            org_g.mechanics.append_with_yaw(&org_g.graph, [0.0; 3], 0.0);
        }
        let cg = org_g.mechanics.center();
        org_g
            .mechanics
            .translate([-cg[0], -cg[1], (sea_g - 0.5 * depth_g) - cg[2]]);
        org_g.position = org_g.mechanics.center();
        org_g.expr.neural = 0.7;
        org_g.expr.muscle = 0.6;
        org_g.brain.w_act[0].fill(2.5);
        org_g.brain.forebrain.w_reflex[0].fill(2.5);
        org_g.refresh_biomech_cache();
        w_grow.life.organisms.push(org_g);
        w_grow.life.organisms.sort_by_key(|o| (o.cell, o.id));
        w_grow.advance(4).unwrap();

        let idx_g = w_grow
            .life
            .organisms
            .iter()
            .position(|o| o.id == oid_g)
            .expect("seeded 7-node swimmer present");
        {
            let o = &mut w_grow.life.organisms[idx_g];
            o.nodes = 8;
            o.mechanics.append_with_yaw(&o.graph, [0.0; 3], 0.0);
            o.position = o.mechanics.center();
        }
        assert!(
            pack(&w_grow).is_err(),
            "unreconciled 7->8 growth edit must fail GNSC pack(&w)"
        );
        w_grow.life.organisms[idx_g].refresh_biomech_cache();
        assert_populated_hinge_wire(&w_grow.life.organisms[idx_g]);
        assert_warm_inval_restored_cut_parity(&mut w_grow, idx_g, sea_g, elev_g, "pending_growth_7_to_8");
    }

    #[test]
    fn gnsc_v15_root_branching_growth_preserves_chain_hinge_key_and_cut_parity() {
        let mut w = World::new(824).unwrap();
        w.life.mutations_enabled = false;
        w.life.use_funded_target_slew = true;
        w.life.use_prepaid_stroke_escrow = true;
        let shelf_c = sim_life::sphere::sphere().default_shelf_cells[0];
        let sea_s = w.geo.sea_level_m(0);
        let elev_s = w.geo.elevation_m(shelf_c, 0);
        let depth_s = (sea_s - elev_s).max(1.0);
        let m_org = sim_life::reactions::Reaction::Photosynthesis
            .react(&mut w.ledger, 260)
            .unwrap();
        w.ocean_chem.reconcile_with_ledger(&w.geo, w.tick, &w.ledger);
        let oid = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0) + 40;
        let template = w.life.organisms[0].clone();

        let rests = [
            [0.0, 0.0, 0.0],
            [0.15, 0.0, 0.0],
            [0.27, 0.05, 0.0],
            [0.05, 0.12, 0.0],
        ];
        let axes = [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [12.0 / 13.0, 5.0 / 13.0, 0.0],
            [5.0 / 13.0, 12.0 / 13.0, 0.0],
        ];
        let parents = [None, Some(0u8), Some(1u8), Some(0u8)];
        let edges = vec![[0, 1], [1, 2], [0, 3]];
        let mut tis = [0.0; sim_life::development::TISSUE_COUNT];
        tis[sim_life::development::tissue::STRUCTURE] = 0.4;
        tis[sim_life::development::tissue::MUSCLE] = 0.6;
        let nodes: Vec<sim_life::development::Node> = (0..4)
            .map(|i| sim_life::development::Node {
                rest: rests[i],
                axis: axes[i],
                parent: parents[i],
                radius_m: 0.035,
                level: if i == 3 { 1 } else { i as u8 },
                voltage: -0.7,
                morphogen: [0.0; 4],
                tf: [0.0; sim_life::development::K_TF],
                tissue: tis,
                mineral: 0.0,
                invagination: 0.0,
                light_bar: 0.0,
                stress_bar: 0.0,
                module_id: 0,
                severed_stump: false,
                expected_children: 0,
            })
            .collect();
        let g4 = sim_life::development::Graph {
            nodes,
            edges,
            webs: Vec::new(),
            revision: 0,
        };
        let mut org = make_seeded_org(
            &template,
            oid,
            template.genome.as_ref().clone(),
            shelf_c,
            [0.0, 0.0, sea_s - 0.5 * depth_s],
            m_org,
            1_000_000,
        );
        org.graph = g4;
        org.nodes = 3;
        org.mechanics = sim_life::mechanics::Mechanics::default();
        org.mechanics.swim_pitched =
            sim_life::mechanics::rest_body_axis(&org.graph, 3)[2].abs() > 0.5;
        for _ in 0..3 {
            org.mechanics.append_with_yaw(&org.graph, [0.0; 3], 0.0);
        }
        let cg = org.mechanics.center();
        org.mechanics
            .translate([-cg[0], -cg[1], (sea_s - 0.5 * depth_s) - cg[2]]);
        org.position = org.mechanics.center();
        org.expr.neural = 0.7;
        org.expr.muscle = 0.6;
        org.brain.w_act[0].fill(2.5);
        org.brain.forebrain.w_reflex[0].fill(2.5);
        org.refresh_biomech_cache();
        w.life.organisms.push(org);
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));
        w.advance(4).unwrap();

        let idx = w
            .life
            .organisms
            .iter()
            .position(|o| o.id == oid)
            .expect("seeded 3-node organism present");

        // Read the 1-hinge `(0, 1, 2)` v15 ActuatorEnergyWire directly from codec bytes.
        let decode_hinge_wire = |o: &sim_life::Organism| -> (usize, Vec<f64>, Vec<f64>, Vec<[f64; 3]>) {
            let raw = codec().serialize(o).unwrap();
            let hdr = [
                o.graph.revision.to_le_bytes()[0],
                o.graph.revision.to_le_bytes()[1],
                o.graph.revision.to_le_bytes()[2],
                o.graph.revision.to_le_bytes()[3],
                1u8,
                o.nodes as u8,
                u8::from(o.mechanics.swim_pitched),
            ];
            let search_start = raw.len().saturating_sub(8192);
            let pos = raw[search_start..]
                .windows(hdr.len())
                .rposition(|win| win == hdr)
                .map(|rel| search_start + rel)
                .expect("organism must carry non-null v15 ActuatorEnergyWire");
            let nh = u64::from_le_bytes(raw[pos + 15..pos + 23].try_into().unwrap()) as usize;
            let mut ht = Vec::with_capacity(nh);
            let mut off = pos + 23;
            for _ in 0..nh {
                ht.push(f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()));
                off += 8;
            }
            let nw = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            assert_eq!(nw, o.nodes);
            off += 8 + nw * 8;
            let nhu = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            assert_eq!(nhu, nh);
            off += 8;
            let mut hu = Vec::with_capacity(nh);
            for _ in 0..nh {
                hu.push(f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()));
                off += 8;
            }
            // Skip prev_hydro_u_j (Vec<f64>), prev_twist_u_j, prev_strut_u_j, legged_prev_q_anc_len,
            // legged_prev_q_node_tgt before prev_hinge_f.
            let nhyu = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            assert_eq!(nhyu, nw);
            off += 8 + nhyu * 8;
            let ntw = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            off += 8 + ntw * 8;
            let nst = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            off += 8 + nst * 8;
            let has_anc = raw[off];
            off += 1;
            if has_anc != 0 {
                off += 24;
            }
            let nql = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            off += 8 + nql * 24;
            let nhf = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
            assert_eq!(nhf, nh);
            off += 8;
            let mut hf = Vec::with_capacity(nh);
            for _ in 0..nh {
                hf.push([
                    f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()),
                    f64::from_le_bytes(raw[off + 8..off + 16].try_into().unwrap()),
                    f64::from_le_bytes(raw[off + 16..off + 24].try_into().unwrap()),
                ]);
                off += 24;
            }
            (nh, ht, hu, hf)
        };

        let (nh0, ht0, hu0, hf0) = decode_hinge_wire(&w.life.organisms[idx]);
        assert_eq!(nh0, 1);
        assert!(hu0[0] > 0.0, "chain hinge must store >0 energy before branching growth");
        assert!(
            hf0[0][0] * hf0[0][0] + hf0[0][1] * hf0[0][1] + hf0[0][2] * hf0[0][2] > 0.0,
            "chain hinge must store non-zero force before branching growth"
        );

        // Grow 2nd root child (3 -> 4) without reconciling yet -> pack must reject.
        {
            let o = &mut w.life.organisms[idx];
            o.nodes = 4;
            o.mechanics.append_with_yaw(&o.graph, [0.0; 3], 0.0);
            o.position = o.mechanics.center();
        }
        assert!(
            pack(&w).is_err(),
            "unreconciled 3->4 root-branching growth must fail GNSC pack(&w)"
        );

        w.life.organisms[idx].refresh_biomech_cache();
        let (nh1, ht1, hu1, hf1) = decode_hinge_wire(&w.life.organisms[idx]);
        assert_eq!(nh1, 2);
        assert_eq!(hu1[0], 0.0, "new root hinge at slot 0 must start with zero energy");
        assert_eq!(hf1[0], [0.0; 3], "new root hinge at slot 0 must start with zero force");
        assert_eq!(
            ht1[1].to_bits(),
            ht0[0].to_bits(),
            "surviving chain hinge target must move from slot 0 -> slot 1"
        );
        assert_eq!(
            hu1[1].to_bits(),
            hu0[0].to_bits(),
            "surviving chain hinge energy must move from slot 0 -> slot 1"
        );
        assert_eq!(
            hf1[1].map(f64::to_bits),
            hf0[0].map(f64::to_bits),
            "surviving chain hinge force must move from slot 0 -> slot 1"
        );

        // GNSC v15 roundtrip & warm vs invalidated vs restored severance parity after root growth.
        let warm_pre = w.life.organisms[idx].clone();
        let (h_a, bytes_a) = pack(&w).unwrap();
        w.life.organisms[idx].mechanics.invalidate_cache();
        let (h_b, bytes_b) = pack(&w).unwrap();
        assert_eq!(h_a, h_b);
        assert_eq!(bytes_a, bytes_b);
        let restored = unpack_with_provenance(&bytes_b).unwrap();
        assert_eq!(restored.format_version, 15);

        let mut o_w = warm_pre;
        let mut o_i = w.life.organisms[idx].clone();
        let mut o_r = restored.world.life.organisms[idx].clone();
        let mut lw = w.ledger.clone();
        let mut li = w.ledger.clone();
        let mut lr = restored.world.ledger.clone();
        assert_eq!(o_w.sever_limb_with_loss(3, &mut lw).unwrap(), o_i.sever_limb_with_loss(3, &mut li).unwrap());
        assert_eq!(codec().serialize(&o_w).unwrap(), codec().serialize(&o_i).unwrap());
        let _ = o_r.sever_limb_with_loss(3, &mut lr).unwrap();
        assert_eq!(codec().serialize(&o_w).unwrap(), codec().serialize(&o_r).unwrap());

        let env = sim_life::mechanics::StepEnv {
            water: sim_life::mechanics::MediumProps::water(),
            air: sim_life::mechanics::MediumProps::vacuum(),
            sea_level_m: sea_s,
            ground_z_m: elev_s,
            ground_mu: 0.0,
            gravity_ms2: 0.0,
            current: [0.15, -0.08, 0.0],
            wind: [0.0; 3],
        };
        let drive = [0.85, -0.7, 0.75, -0.6, 0.5, -0.45, 0.3, -0.25];
        for budget in [0.0f64, 1.0f64] {
            let (_, _, _, aw) = o_w
                .mechanics
                .step_3d_driven_cpg_with_work_audit_budget(&o_w.graph, &drive, 0.5, 0.05, &env, Some(budget), true);
            let (_, _, _, ai) = o_i
                .mechanics
                .step_3d_driven_cpg_with_work_audit_budget(&o_i.graph, &drive, 0.5, 0.05, &env, Some(budget), true);
            let (_, _, _, ar) = o_r
                .mechanics
                .step_3d_driven_cpg_with_work_audit_budget(&o_r.graph, &drive, 0.5, 0.05, &env, Some(budget), true);
            assert_eq!(aw.balance.balance_violation_substeps, 0);
            assert_eq!(aw.act_work_pos_j.to_bits(), ai.act_work_pos_j.to_bits());
            assert_eq!(aw.act_work_pos_j.to_bits(), ar.act_work_pos_j.to_bits());
            for ni in 0..o_w.mechanics.pos.len() {
                assert_eq!(o_w.mechanics.pos[ni].map(f64::to_bits), o_i.mechanics.pos[ni].map(f64::to_bits));
                assert_eq!(o_w.mechanics.pos[ni].map(f64::to_bits), o_r.mechanics.pos[ni].map(f64::to_bits));
            }
        }
    }
}
