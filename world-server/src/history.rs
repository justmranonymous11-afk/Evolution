//! Immutable snapshots plus transactional tick batches, Tier-1 globe frames,
//! and coalescent SQLite phylogeny persistence. The advertised head advances
//! only after the time series and its replay information reach WAL.
use anyhow::{ensure, Context, Result};
use bincode::Options;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sim_world::World;
use std::{io::Read, path::Path, time::Duration};

const FORMAT: u32 = 14;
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

pub fn pack(w: &World) -> Result<(String, Vec<u8>)> {
    RecordEncoder::new(3, 1 << 20)?.snapshot(w)
}

pub fn unpack_with_provenance(data: &[u8]) -> Result<UnpackedWorld> {
    ensure!(
        data.len() >= 48 && &data[..4] == b"GNSC",
        "invalid checkpoint"
    );
    let version = u32::from_le_bytes(data[4..8].try_into()?);
    ensure!(
        version == FORMAT
            || version == LEGACY_FORMAT_V13
            || version == LEGACY_FORMAT_V12
            || version == LEGACY_FORMAT_V11
            || version == LEGACY_FORMAT_V9
            || version == LEGACY_FORMAT_V8
            || version == LEGACY_FORMAT_V7
            || version == LEGACY_FORMAT_V6
            || version == LEGACY_FORMAT_V5
            || version == LEGACY_FORMAT_V4
            || version == LEGACY_FORMAT_V3,
        "unsupported checkpoint version"
    );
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

    pub fn restore_with_provenance(&self, id: u32, tick: u64) -> Result<UnpackedWorld> {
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
        if tick > t {
            unpacked.world.advance(tick).map_err(anyhow::Error::msg)?;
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

    pub fn trace(&self, id: u32, tick: u64) -> Result<Trace> {
        let bytes: Option<Vec<u8>> = self
            .db
            .query_row(
                "SELECT body FROM chunks WHERE world=?1 AND last>=?2 AND first<=?2 ORDER BY last LIMIT 1",
                params![id, tick],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(bytes) = bytes {
            let raw = zstd::bulk::decompress(&bytes, 1024 * 1024)?;
            let frames: Vec<Trace> = codec().deserialize(&raw)?;
            frames
                .into_iter()
                .find(|t| t.tick == tick)
                .context("tick absent from chunk")
        } else {
            let w = self.restore(id, tick)?;
            Ok(Trace::observe(&w))
        }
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

    #[test]
    fn v1_checkpoint_header_is_rejected_with_unsupported_version() {
        for bad_ver in [1u32, 2u32, 10u32, 15u32] {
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
        let v1_path = root.join("artifacts/qa_checkpoints/canonical-200k.gnsz");
        if v1_path.exists() {
            let v1_bytes = std::fs::read(&v1_path).unwrap();
            let err = match unpack_with_provenance(&v1_bytes) {
                Ok(_) => panic!("expected GNSC v1 canonical-200k.gnsz rejection"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains("unsupported checkpoint version"),
                "unexpected v1 error for {}: {err}",
                v1_path.display()
            );
        }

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

        let encoded = bincode::serialize(&org).unwrap();
        assert_eq!(&encoded[..36], &expected_prefix[..]);
        let mut expected_v13_tail = Vec::with_capacity(54);
        expected_v13_tail.extend_from_slice(&expected_v12_tail);
        expected_v13_tail.extend_from_slice(&org.stroke_prepaid_uj().to_le_bytes());
        assert_eq!(&encoded[encoded.len() - 54..], &expected_v13_tail[..]);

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

        let (_h, packed_v14) = pack(&w).unwrap();
        assert_eq!(u32::from_le_bytes(packed_v14[4..8].try_into().unwrap()), 14);
        let unpacked_v14 = unpack_with_provenance(&packed_v14).unwrap();
        assert_eq!(unpacked_v14.format_version, 14);
        assert!(unpacked_v14.provenance_notes.is_empty());
        let mut w_resumed = unpacked_v14.world;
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
        assert!(w_resumed.life.disable_sh_linear_slip);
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
        assert!(!w13.life.disable_sh_linear_slip);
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
        let mut env10 = packed_v14.clone();
        env10[4..8].copy_from_slice(&10u32.to_le_bytes());
        assert!(
            unpack_with_provenance(&env10).is_err(),
            "ambiguous version 10 checkpoint must be rejected after FORMAT bump to 14"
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
}
