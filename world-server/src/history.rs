//! Immutable snapshots plus transactional tick batches. The advertised head
//! advances only after the time series and its replay information reach WAL.
use anyhow::{ensure, Context, Result};
use bincode::Options;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sim_world::World;
use std::{io::Read, path::Path, time::Duration};
const FORMAT: u32 = 1;
const MAX_STATE: u64 = 256 * 1024 * 1024;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Trace {
    pub tick: u64,
    pub par: f64,
    pub temperature_k: f64,
    pub sea_level_m: f64,
}
impl Trace {
    pub fn observe(w: &World) -> Self {
        Self {
            tick: w.tick,
            par: w.geo.par(w.tick),
            temperature_k: w.geo.temperature_k(),
            sea_level_m: w.geo.sea_level_m(w.tick),
        }
    }
}
fn codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(MAX_STATE)
        .reject_trailing_bytes()
}
/// Each writer owns one compressor and a pair of buffers per record shape.
struct RecordEncoder {
    raw: Vec<u8>,
    compressed: Vec<u8>,
    codec: zstd::bulk::Compressor<'static>,
}
impl RecordEncoder {
    fn new(level: i32) -> Result<Self> {
        Ok(Self {
            raw: vec![],
            compressed: vec![],
            codec: zstd::bulk::Compressor::new(level)?,
        })
    }
    fn encode<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<&[u8]> {
        self.raw.clear();
        codec().serialize_into(&mut self.raw, value)?;
        self.compressed.clear();
        self.compressed
            .reserve(zstd::zstd_safe::compress_bound(self.raw.len()));
        self.codec
            .compress_to_buffer(&self.raw, &mut self.compressed)?;
        Ok(&self.compressed)
    }
    fn snapshot(&mut self, w: &World) -> Result<(String, Vec<u8>)> {
        w.audit().map_err(anyhow::Error::msg)?;
        self.encode(w)?;
        let hash = blake3::hash(&self.raw);
        let mut data = Vec::with_capacity(48 + self.compressed.len());
        data.extend(*b"GNSC");
        data.extend(FORMAT.to_le_bytes());
        data.extend((self.raw.len() as u64).to_le_bytes());
        data.extend(hash.as_bytes());
        data.extend_from_slice(&self.compressed);
        Ok((hash.to_hex().to_string(), data))
    }
}
struct WriteBuffers {
    snapshot: RecordEncoder,
    trace: RecordEncoder,
    globe: RecordEncoder,
}
impl WriteBuffers {
    fn new() -> Result<Self> {
        Ok(Self {
            snapshot: RecordEncoder::new(3)?,
            trace: RecordEncoder::new(1)?,
            globe: RecordEncoder::new(1)?,
        })
    }
}
pub fn pack(w: &World) -> Result<(String, Vec<u8>)> {
    RecordEncoder::new(3)?.snapshot(w)
}
pub fn unpack(data: &[u8]) -> Result<World> {
    ensure!(
        data.len() >= 48 && &data[..4] == b"GNSC",
        "invalid checkpoint"
    );
    ensure!(
        u32::from_le_bytes(data[4..8].try_into()?) == FORMAT,
        "unsupported checkpoint version"
    );
    let n = u64::from_le_bytes(data[8..16].try_into()?);
    ensure!(n <= MAX_STATE, "checkpoint exceeds allocation limit");
    let mut raw = Vec::new();
    zstd::stream::read::Decoder::new(&data[48..])?
        .take(n + 1)
        .read_to_end(&mut raw)?;
    ensure!(
        raw.len() == n as usize && blake3::hash(&raw).as_bytes() == &data[16..48],
        "checkpoint length or digest mismatch"
    );
    let w: World = codec().deserialize(&raw)?;
    w.audit().map_err(anyhow::Error::msg)?;
    Ok(w)
}
pub struct History {
    db: Connection,
    writer: Option<WriteBuffers>,
}
impl History {
    pub fn open(path: &Path) -> Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(10))?;
        db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON; PRAGMA cache_size=-256; PRAGMA mmap_size=0; PRAGMA wal_autocheckpoint=256;
 CREATE TABLE IF NOT EXISTS worlds(id INTEGER PRIMARY KEY,head INTEGER NOT NULL,origin INTEGER NOT NULL,name TEXT UNIQUE NOT NULL,quarantined TEXT);
 CREATE TABLE IF NOT EXISTS snapshots(world INTEGER NOT NULL REFERENCES worlds(id),tick INTEGER NOT NULL,digest TEXT NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,tick));
 CREATE TABLE IF NOT EXISTS chunks(world INTEGER NOT NULL REFERENCES worlds(id),first INTEGER NOT NULL,last INTEGER NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,first));
 CREATE TABLE IF NOT EXISTS globe_frames(world INTEGER NOT NULL REFERENCES worlds(id),tick INTEGER NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,tick));
 CREATE INDEX IF NOT EXISTS chunks_last ON chunks(world,last);")?;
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
        let (h, b) = writer.snapshot.snapshot(w)?;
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
            params![
                id,
                w.tick,
                writer.globe.encode(&crate::globe::Globe::capture(w))?
            ],
        )?;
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
            Some(writer.snapshot.snapshot(w)?)
        } else {
            None
        };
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
        if let Some((h, b)) = snap {
            tx.execute(
                "INSERT INTO snapshots VALUES(?1,?2,?3,?4)",
                params![id, w.tick, h, b],
            )?;
        }
        if snapshot || first.saturating_sub(1) / 2048 != w.tick / 2048 {
            tx.execute(
                "INSERT INTO globe_frames VALUES(?1,?2,?3)",
                params![
                    id,
                    w.tick,
                    writer.globe.encode(&crate::globe::Globe::capture(w))?
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }
    pub fn head(&self, id: u32) -> Result<u64> {
        Ok(self
            .db
            .query_row("SELECT head FROM worlds WHERE id=?1", [id], |r| r.get(0))?)
    }
    pub fn restore(&self, id: u32, tick: u64) -> Result<World> {
        ensure!(tick <= self.head(id)?, "tick is beyond committed history");
        let (t,hash,body):(u64,String,Vec<u8>)=self.db.query_row("SELECT tick,digest,body FROM snapshots WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1",params![id,tick],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?)))?;
        let mut w = unpack(&body)?;
        ensure!(
            w.tick == t && w.hash().map_err(anyhow::Error::msg)? == hash,
            "indexed snapshot mismatch"
        );
        w.advance(tick).map_err(anyhow::Error::msg)?;
        Ok(w)
    }
    pub fn trace(&self, id: u32, tick: u64) -> Result<Trace> {
        let bytes:Option<Vec<u8>>=self.db.query_row("SELECT body FROM chunks WHERE world=?1 AND last>=?2 AND first<=?2 ORDER BY last LIMIT 1",params![id,tick],|r|r.get(0)).optional()?;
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
        let r:Option<(u64,Vec<u8>)>=self.db.query_row("SELECT tick,body FROM globe_frames WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1",params![id,tick],|r|Ok((r.get(0)?,r.get(1)?))).optional()?;
        if let Some((t, b)) = r {
            crate::globe::Globe::read(t, &b)
        } else {
            Ok(crate::globe::Globe::capture(&self.restore(id, tick)?))
        }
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
        assert!((globe.elevation_mm[4] as f64 / 1000. - site.elevation_m).abs() <= 0.000501);
        assert!(
            (globe.temperature_centikelvin[4] as f64 / 100. - site.temperature_k).abs() <= 0.00501
        );
        assert_eq!(db.trace(0, 1955).unwrap(), batch[1954]);
        assert_eq!(db.restore(0, 2048).unwrap().hash(), w.hash());
        assert!(db.restore(0, 2049).is_err());
        db.flush().unwrap();
        drop(db);
        std::fs::remove_file(path).unwrap();
    }
}
