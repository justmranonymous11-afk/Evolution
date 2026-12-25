//! The family record: who was born, who died and of what, and how every body looked in each stored
//! copy of its world.
//!
//! It lives in its own file next to the history (`x.sqlite` has `x.record.sqlite`) and is written by
//! its own thread. The simulation thread only copies rows that already lie in memory and hands them
//! over after the history has committed them; it never waits for this file, and the history does not
//! depend on it. Whatever is missing after a crash is computed again: ticks repeat bit for bit, so
//! the replay that a start needs anyway sees the same births and deaths.
use crate::{
    history::{self, History},
    jobs::{self, Stop},
    refusal::{Refusal, Why},
};
use anyhow::{ensure, Context, Result};
use protocol::DeathCause;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Transaction};
use serde::Serialize;
use serde_json::{json, Value};
use sim_life::{development::Node, DormantSpore, LineageRecord, Organism};
use sim_world::World;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, mpsc, Arc, Condvar, Mutex, MutexGuard},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Commit of the sources this program was built from; empty when the build did not know it.
pub const ENGINE_COMMIT: &str = env!("GENESIS_BUILD_COMMIT");
/// A hole in the deaths is computed again when at most so many ticks have to be replayed for it.
const REFILL_TICKS: u64 = 4 * 8192;
/// A count of descendants is given again for this many ticks, and so many counts are kept.
const COUNT_TICKS: u64 = 2048;
const KEPT_COUNTS: usize = 4096;
/// Longest time a reader waits for the rows of a tick that is already public.
const WAIT: Duration = Duration::from_secs(5);
const FORMAT: i64 = 1;
/// Largest id and tick a table can hold.
pub const ID_MAX: u64 = i64::MAX as u64;

const TABLES: &str = "
 CREATE TABLE IF NOT EXISTS world(id INTEGER PRIMARY KEY,key TEXT NOT NULL,seed INTEGER NOT NULL,start_digest TEXT NOT NULL,engine_commit TEXT NOT NULL,start_tick INTEGER NOT NULL,started_utc TEXT NOT NULL,start_count INTEGER NOT NULL,founders INTEGER NOT NULL,head INTEGER NOT NULL,deaths_from INTEGER NOT NULL,hole_from INTEGER,hole_to INTEGER,births INTEGER NOT NULL,births_two INTEGER NOT NULL);
 CREATE TABLE IF NOT EXISTS births(world INTEGER NOT NULL,id INTEGER NOT NULL,first_parent INTEGER,second_parent INTEGER,tick INTEGER NOT NULL,generation INTEGER NOT NULL,genes INTEGER NOT NULL,PRIMARY KEY(world,id)) WITHOUT ROWID;
 CREATE INDEX IF NOT EXISTS births_first_parent ON births(world,first_parent);
 CREATE TABLE IF NOT EXISTS deaths(world INTEGER NOT NULL,id INTEGER NOT NULL,tick INTEGER NOT NULL,cause INTEGER NOT NULL,cell INTEGER NOT NULL,PRIMARY KEY(world,id)) WITHOUT ROWID;
 CREATE INDEX IF NOT EXISTS deaths_tick ON deaths(world,tick);
 CREATE TABLE IF NOT EXISTS copies(world INTEGER NOT NULL,tick INTEGER NOT NULL,awake INTEGER NOT NULL,dormant INTEGER NOT NULL,PRIMARY KEY(world,tick)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS bodies(world INTEGER NOT NULL,tick INTEGER NOT NULL,id INTEGER NOT NULL,cell INTEGER NOT NULL,nodes INTEGER NOT NULL,pigment INTEGER NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,tick,id)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS dormant(world INTEGER NOT NULL,id INTEGER NOT NULL,since INTEGER NOT NULL,cell INTEGER NOT NULL,pigment INTEGER NOT NULL,last_copy INTEGER NOT NULL,PRIMARY KEY(world,id,since)) WITHOUT ROWID;
";

/// The file of the record that belongs to a history.
pub fn path_of(history: &Path) -> PathBuf {
    history.with_extension("record.sqlite")
}

// ------------------------------------------------------------------ what tells worlds apart

/// What tells a world from every other one that ever had its number.
#[derive(Clone, Debug, PartialEq)]
pub struct Origin {
    /// First 16 hex digits of BLAKE3 over seed, digest of the first copy and engine commit.
    pub key: String,
    pub seed: u64,
    pub digest: String,
    pub commit: String,
    pub start_tick: u64,
    pub started_utc: String,
}

impl Origin {
    pub fn new(seed: u64, digest: &str, start_tick: u64, started: SystemTime) -> Self {
        Self {
            key: world_key(seed, digest, ENGINE_COMMIT),
            seed,
            digest: digest.into(),
            commit: ENGINE_COMMIT.into(),
            start_tick,
            started_utc: utc(started),
        }
    }

    /// Refuses a question about a world that had this number before.
    pub fn same_world(&self, asked: Option<&str>) -> Result<(), Refusal> {
        match asked {
            Some(key) if key != self.key => Err(Refusal::new(Why::world_restarted)
                .with("date", long_date(&self.started_utc))
                .with("started_utc", self.started_utc.as_str())
                .with("world_key", self.key.as_str())),
            _ => Ok(()),
        }
    }
}

pub fn world_key(seed: u64, digest: &str, commit: &str) -> String {
    let hash = blake3::hash(format!("{seed}|{digest}|{commit}").as_bytes());
    hash.to_hex()[..16].to_string()
}

/// `2026-12-25T02:00:00Z`
pub fn utc(at: SystemTime) -> String {
    let s = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (day, s) = ((s / 86_400) as i64, s % 86_400);
    // Days since 1 March of year 0, so that the leap day ends a year; 400 years have 146,097 days.
    let z = day + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        s / 3600,
        s / 60 % 60,
        s % 60
    )
}

/// `25 December 2026` from a time as `utc` writes it.
fn long_date(utc: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let part = |range: std::ops::Range<usize>| utc.get(range).and_then(|p| p.parse::<usize>().ok());
    match (part(8..10), part(5..7), utc.get(..4)) {
        (Some(d), Some(m @ 1..=12), Some(y)) => format!("{d} {} {y}", MONTHS[m - 1]),
        _ => utc.into(),
    }
}

// ------------------------------------------------------------------ rows taken from a world

#[derive(Clone, Copy, Debug, PartialEq)]
struct Birth {
    id: u64,
    first: u64,
    second: u64,
    tick: u64,
    generation: u32,
    genes: u64,
}

impl Birth {
    fn logged(r: &LineageRecord) -> Self {
        Self {
            id: r.child_id,
            first: r.parent_a,
            second: r.parent_b,
            tick: r.birth_tick,
            generation: r.generation,
            genes: r.genome_hash,
        }
    }

    fn of(o: &Organism) -> Self {
        Self {
            id: o.id,
            first: o.parent,
            second: o.second_parent,
            tick: o.birth_tick,
            generation: o.generation,
            genes: o.genome_hash(),
        }
    }

    fn of_dormant(s: &DormantSpore) -> Self {
        Self {
            id: s.id,
            first: s.parent,
            second: s.second_parent,
            tick: s.orig_birth_tick,
            generation: s.generation,
            genes: s.genome_hash(),
        }
    }
}

/// Births and deaths of the ticks after `after`, up to and including `head`.
pub struct Rows {
    pub after: u64,
    pub head: u64,
    births: Vec<Birth>,
    deaths: Vec<(u64, u64, DeathCause, u16)>,
    /// Cells that formed at a vent. Their genes are hashed by the thread that writes the record.
    vent_cells: Vec<Organism>,
    /// Vent cells of the world so far, to see when one more has formed.
    formed: u64,
}

impl Rows {
    /// Adds the rows of the ticks that follow.
    fn extend(&mut self, next: Rows) {
        self.head = next.head;
        self.births.extend(next.births);
        self.deaths.extend(next.deaths);
        self.vent_cells.extend(next.vent_cells);
    }

    pub fn after(w: &World) -> Self {
        Self {
            after: w.tick,
            head: w.tick,
            births: vec![],
            deaths: vec![],
            vent_cells: vec![],
            formed: w.life.abiogenesis_events,
        }
    }

    /// For a replay: begins at the first state it gets and observes the others.
    pub fn see(rows: &mut Option<Self>, w: &World) {
        match rows {
            None => *rows = Some(Self::after(w)),
            Some(rows) => rows.observe(w),
        }
    }

    /// Call after every step. It only copies: the engine keeps the newest births at the end of its
    /// log and the complete list of the deaths of the last step.
    pub fn observe(&mut self, w: &World) {
        self.head = w.tick;
        let born = w.life.lineage_log.iter().rev();
        self.births.extend(
            born.take_while(|r| r.birth_tick == w.tick)
                .map(Birth::logged),
        );
        let died = w.last_step_deaths.iter();
        self.deaths
            .extend(died.map(|d| (d.id, d.tick, d.cause, d.cell as u16)));
        if w.life.abiogenesis_events != self.formed {
            self.formed = w.life.abiogenesis_events;
            // One forms only when nothing else is alive, so this looks at a single organism.
            let new = w
                .life
                .organisms
                .iter()
                .filter(|o| o.birth_tick == w.tick && o.parent == 0);
            self.vent_cells.extend(new.cloned());
        }
    }
}

/// A part of a body as the engine keeps it, in metres.
struct RawPart {
    at: [f32; 3],
    radius: f32,
    parent: Option<u8>,
    tissue: [f32; sim_life::development::TISSUE_COUNT],
}

impl RawPart {
    fn of(n: &Node) -> Self {
        Self {
            at: n.rest.map(|x| x as f32),
            radius: n.radius_m as f32,
            parent: n.parent,
            tissue: n.tissue.map(|x| x as f32),
        }
    }
}

struct AwakeRow {
    id: u64,
    cell: u16,
    nodes: u16,
    pigment: u16,
    /// End of its parts in the common list; they begin where those of the row before end.
    parts: u32,
}

struct DormantRow {
    id: u64,
    since: u64,
    cell: u16,
    pigment: u16,
}

/// Every body of a stored copy: what the portraits are made from.
pub struct Bodies {
    tick: u64,
    awake: Vec<AwakeRow>,
    parts: Vec<RawPart>,
    dormant: Vec<DormantRow>,
}

impl Bodies {
    pub fn of(w: &World) -> Self {
        let life = &w.life;
        let built = |o: &Organism| o.nodes.min(o.graph.nodes.len());
        let mut parts = Vec::with_capacity(life.organisms.iter().map(built).sum());
        let awake = life.organisms.iter().map(|o| {
            parts.extend(o.graph.nodes[..built(o)].iter().map(RawPart::of));
            AwakeRow {
                id: o.id,
                cell: o.cell as u16,
                nodes: o.nodes as u16,
                pigment: o.genome.pigment_nm,
                parts: parts.len() as u32,
            }
        });
        let awake = awake.collect();
        let dormant = life.spores.iter().map(|s| DormantRow {
            id: s.id,
            since: s.encyst_tick,
            cell: s.cell as u16,
            pigment: s.genome.pigment_nm,
        });
        Self {
            tick: w.tick,
            awake,
            dormant: dormant.collect(),
            parts,
        }
    }
}

// ------------------------------------------------------------------ portraits

/// A body as it grew, not as it was bent at that tick.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Body {
    pub length_mm: f64,
    pub parts: Vec<Part>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Part {
    /// From the first part: two level directions and up.
    pub at_mm: [f64; 3],
    pub radius_mm: f64,
    pub parent: Option<usize>,
    /// Eight shares in the order of `TISSUES` in web-client/src/model/types.ts.
    pub tissue: [f64; 8],
}

/// The body of an organism that is awake.
pub fn body_of(o: &Organism) -> Body {
    let nodes = &o.graph.nodes[..o.nodes.min(o.graph.nodes.len())];
    let raw: Vec<RawPart> = nodes.iter().map(RawPart::of).collect();
    read_body(&write_body(&raw)).expect("a body that was just written")
}

/// Hundredths of a millimetre and thousandths, as the answers show them, in as few bytes as they need.
/// The place of a part is stored from its parent, which makes most numbers small.
fn write_body(parts: &[RawPart]) -> Vec<u8> {
    fn put(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    let origin = parts.first().map_or([0.0; 3], |p| p.at);
    let at: Vec<[i64; 3]> = parts
        .iter()
        .map(|p| std::array::from_fn(|k| (f64::from(p.at[k] - origin[k]) * 1e5).round() as i64))
        .collect();
    let mut out = Vec::with_capacity(24 * parts.len());
    for (i, p) in parts.iter().enumerate() {
        // A parent always comes before its parts; anything else is stored from the first part.
        let from = p
            .parent
            .map(usize::from)
            .filter(|&q| q < i)
            .map_or([0; 3], |q| at[q]);
        put(&mut out, p.parent.map_or(0, |q| u64::from(q) + 1));
        for k in 0..3 {
            let d = at[i][k] - from[k];
            put(&mut out, ((d << 1) ^ (d >> 63)) as u64);
        }
        put(
            &mut out,
            (f64::from(p.radius) * 1e5).round().max(0.0) as u64,
        );
        let t = &p.tissue;
        let eight = [
            t[0],
            t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6] + t[7],
            t[8] + t[9] + t[10],
        ];
        for share in eight {
            put(
                &mut out,
                (f64::from(share) * 1e3).round().clamp(0.0, 1e3) as u64,
            );
        }
    }
    out
}

fn read_body(mut raw: &[u8]) -> Result<Body> {
    fn take(raw: &mut &[u8]) -> Result<u64> {
        let mut v = 0;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = raw.split_first().context("a stored body is cut short")?;
            *raw = rest;
            v |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                return Ok(v);
            }
        }
        anyhow::bail!("a stored body is damaged")
    }
    let mut at: Vec<[i64; 3]> = vec![];
    let mut parts: Vec<Part> = vec![];
    while !raw.is_empty() {
        let parent = (take(&mut raw)? as usize).checked_sub(1);
        let mut p = parent.and_then(|q| at.get(q).copied()).unwrap_or_default();
        for x in &mut p {
            let v = take(&mut raw)?;
            *x += (v >> 1) as i64 ^ -((v & 1) as i64);
        }
        at.push(p);
        let radius_mm = take(&mut raw)? as f64 / 100.0;
        let mut tissue = [0.0; 8];
        for t in &mut tissue {
            *t = take(&mut raw)? as f64 / 1000.0;
        }
        parts.push(Part {
            at_mm: p.map(|x| x as f64 / 100.0),
            radius_mm,
            parent,
            tissue,
        });
    }
    let mut length: f64 = 0.0;
    for a in &parts {
        for b in &parts {
            let d: f64 = (0..3).map(|k| (a.at_mm[k] - b.at_mm[k]).powi(2)).sum();
            length = length.max(d.sqrt() + a.radius_mm + b.radius_mm);
        }
    }
    Ok(Body {
        length_mm: (length * 100.0).round() / 100.0,
        parts,
    })
}

// ------------------------------------------------------------------ writing

const CAUSES: [(DeathCause, &str); 11] = [
    (DeathCause::AtpStarvation, "atp_starvation"),
    (DeathCause::Thermal, "thermal"),
    (DeathCause::Hypoxia, "hypoxia"),
    (DeathCause::Desiccation, "desiccation"),
    (DeathCause::Mechanical, "mechanical"),
    (DeathCause::Predation, "predation"),
    (DeathCause::ViralLysis, "viral_lysis"),
    (DeathCause::Senescence, "senescence"),
    (DeathCause::Toxin, "toxin"),
    (DeathCause::Radiation, "radiation"),
    (DeathCause::Autoimmune, "autoimmune"),
];

/// The name of a cause as the answers give it.
pub fn cause_name(cause: DeathCause) -> &'static str {
    CAUSES[cause as usize].1
}

/// The one connection that writes the record.
pub struct Record {
    db: Connection,
}

/// Births that were really added, and how many of them have two parents.
#[derive(Default)]
struct Added(u64, u64);

fn add_birth(tx: &Transaction, world: u32, b: &Birth, added: &mut Added) -> Result<()> {
    let known = |id: u64| (id != 0).then_some(id as i64);
    let new = tx
        .prepare_cached("INSERT OR IGNORE INTO births VALUES(?1,?2,?3,?4,?5,?6,?7)")?
        .execute(params![
            world,
            b.id as i64,
            known(b.first),
            known(b.second),
            b.tick as i64,
            b.generation,
            b.genes as i64
        ])?;
    if new == 1 && b.first != 0 {
        added.0 += 1;
        added.1 += u64::from(b.second != 0);
    }
    Ok(())
}

/// Births of the history that the record does not have, up to `last_tick`.
fn import(
    tx: &Transaction,
    world: u32,
    history: &History,
    last_tick: u64,
    added: &mut Added,
) -> Result<()> {
    let after: i64 = tx.query_row(
        "SELECT COALESCE(MAX(id),0) FROM births WHERE world=?1 AND tick>(SELECT start_tick FROM world WHERE id=?1)",
        [world],
        |r| r.get(0),
    )?;
    history.births_after(world, after as u64, last_tick, u64::MAX, |r| {
        let genes = u64::from_str_radix(&r.genome_hash, 16).context("gene hash of the history")?;
        let birth = Birth {
            id: r.id,
            first: r.parent_a,
            second: r.parent_b,
            tick: r.birth_tick,
            generation: r.generation,
            genes,
        };
        add_birth(tx, world, &birth, added)
    })
}

impl Record {
    /// Opens the record of a history, or makes an empty one. `fresh`: the history was just made, so a
    /// file that is there already is about another one. Such a file is renamed and kept.
    pub fn open(path: &Path, history: &History, fresh: bool) -> Result<Self> {
        let record = Self::open_file(path)?;
        let mut other = None;
        for (id, key, start, digest) in record.known()? {
            if fresh || !record.fits(id, (start, digest), history)? {
                other = Some(key);
            }
        }
        let Some(key) = other else {
            return Ok(record);
        };
        // Closing the last connection moves everything from the log into the file.
        drop(record);
        let mut kept = path.with_extension(format!("{key}.sqlite"));
        for n in 2.. {
            if !kept.exists() {
                break;
            }
            kept = path.with_extension(format!("{key}-{n}.sqlite"));
        }
        std::fs::rename(path, &kept)
            .with_context(|| format!("moving the record of another world to {}", kept.display()))?;
        eprintln!(
            "[world-server] {} belonged to another world; it is now {}",
            path.display(),
            kept.display()
        );
        Self::open_file(path)
    }

    fn known(&self) -> Result<Vec<(u32, String, u64, String)>> {
        let mut s = self
            .db
            .prepare("SELECT id,key,start_tick,start_digest FROM world")?;
        let rows = s.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Whether the record tells about the world that the history holds under this number: the same
    /// first copy, about the same length, and the same newest birth that both have.
    fn fits(&self, id: u32, start: (u64, String), history: &History) -> Result<bool> {
        if !history.ids()?.iter().any(|w| w.0 == id) || history.start(id)? != start {
            return Ok(false);
        }
        let head = self.head(id)?.unwrap_or(0);
        let end = history.head(id)?;
        if head > end + 8192 {
            return Ok(false);
        }
        let newest = self.db.query_row(
            "SELECT id,genes FROM births WHERE world=?1 AND first_parent IS NOT NULL AND tick>?2 AND tick<=?3
             ORDER BY id DESC LIMIT 1",
            params![id, start.0, head.min(end)],
            |r| Ok((r.get::<_, i64>(0)? as u64, r.get::<_, i64>(1)? as u64)),
        );
        let Some((newest, genes)) = newest.optional()? else {
            return Ok(true);
        };
        let same = history.birth(id, newest)?;
        Ok(same.is_some_and(|b| b.genome_hash == format!("{genes:016x}")))
    }

    fn open_file(path: &Path) -> Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(10))?;
        // A power cut may take the last rows, never the order of the file; they are computed again.
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA cache_size=-2048; PRAGMA mmap_size=0;",
        )?;
        let format: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        ensure!(
            format <= FORMAT,
            "{} was written by a newer server",
            path.display()
        );
        db.execute_batch(TABLES)?;
        db.execute_batch(&format!("PRAGMA user_version={FORMAT}"))?;
        Ok(Self { db })
    }

    pub fn origin(&self, world: u32) -> Result<Option<Origin>> {
        let found = self.db.query_row(
            "SELECT key,seed,start_digest,engine_commit,start_tick,started_utc FROM world WHERE id=?1",
            [world],
            |r| {
                Ok(Origin {
                    key: r.get(0)?,
                    seed: r.get::<_, i64>(1)? as u64,
                    digest: r.get(2)?,
                    commit: r.get(3)?,
                    start_tick: r.get(4)?,
                    started_utc: r.get(5)?,
                })
            },
        );
        Ok(found.optional()?)
    }

    pub fn head(&self, world: u32) -> Result<Option<u64>> {
        let head = self
            .db
            .query_row("SELECT head FROM world WHERE id=?1", [world], |r| r.get(0));
        Ok(head.optional()?)
    }

    /// Takes a world up at a start of the server. `rows` begin at its newest stored copy, because the
    /// server computes the ticks from there to the head again.
    fn take_up(
        &mut self,
        world: u32,
        origin: &Origin,
        rows: &Rows,
        history: &History,
    ) -> Result<()> {
        match self.head(world)? {
            None => {
                let start = history.restore(world, origin.start_tick)?;
                self.begin(world, origin, &start, history, rows.after)?;
                self.store(world, &Bodies::of(&start))?;
            }
            Some(head) if head > rows.head => self.cut(world, rows.head)?,
            Some(head) if head < rows.after => self.skip_to(world, rows.after, history)?,
            Some(_) => (),
        }
        self.append(world, rows)
    }

    /// Starts the record of a world with everybody in its first stored copy, awake or dormant. For a
    /// history from before there was a record it also takes the births of that history up to `tick`;
    /// the deaths of that time were not stored, so they begin with a hole.
    pub fn begin(
        &mut self,
        world: u32,
        origin: &Origin,
        start: &World,
        history: &History,
        tick: u64,
    ) -> Result<()> {
        ensure!(
            start.tick == origin.start_tick && tick >= start.tick,
            "not the first stored copy"
        );
        let life = &start.life;
        let count = life.organisms.len() + life.spores.len();
        // The same sum at any tick: no body comes or goes without being counted.
        let founders =
            (count as u64 + life.deaths).saturating_sub(life.births + life.abiogenesis_events);
        let tx = self.db.transaction()?;
        let mut added = Added::default();
        tx.execute(
            "INSERT INTO world VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?6,?11,?12,0,0)",
            params![
                world,
                origin.key,
                origin.seed as i64,
                origin.digest,
                origin.commit,
                origin.start_tick,
                origin.started_utc,
                count as i64,
                founders as i64,
                tick,
                (tick > start.tick).then_some(start.tick),
                (tick > start.tick).then_some(tick)
            ],
        )?;
        // The log comes first: it has the genes as they were at birth.
        let births = life.lineage_log.iter().map(Birth::logged);
        let births = births.chain(life.organisms.iter().map(Birth::of));
        for b in births.chain(life.spores.iter().map(Birth::of_dormant)) {
            add_birth(&tx, world, &b, &mut added)?;
        }
        if tick > start.tick {
            import(&tx, world, history, tick, &mut added)?;
        }
        count_births(&tx, world, &added)?;
        tx.commit()?;
        Ok(())
    }

    /// Adds births and deaths. Rows that are there already stay as they are.
    pub fn append(&mut self, world: u32, rows: &Rows) -> Result<()> {
        let tx = self.db.transaction()?;
        let head: u64 =
            tx.query_row("SELECT head FROM world WHERE id=?1", [world], |r| r.get(0))?;
        ensure!(
            rows.after <= head,
            "ticks {head} to {} are missing in the record",
            rows.after
        );
        write_rows(&tx, world, rows)?;
        tx.execute(
            "UPDATE world SET head=MAX(head,?2) WHERE id=?1",
            params![world, rows.head],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Goes on at `tick` although the ticks since the head of the record were never handed over. The
    /// births come from the history. The deaths are missing until `recompute` has found them.
    fn skip_to(&mut self, world: u32, tick: u64, history: &History) -> Result<()> {
        let tx = self.db.transaction()?;
        let mut added = Added::default();
        import(&tx, world, history, tick, &mut added)?;
        count_births(&tx, world, &added)?;
        tx.execute(
            "UPDATE world SET hole_from=COALESCE(hole_from,head),hole_to=?2,head=?2 WHERE id=?1",
            params![world, tick],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Ends a hole in the deaths with what `recompute` found. Without rows the record says from then
    /// on that its deaths begin after the hole.
    fn fill(&mut self, world: u32, rows: Option<&Rows>) -> Result<()> {
        let tx = self.db.transaction()?;
        match rows {
            Some(rows) => write_rows(&tx, world, rows)?,
            None => {
                tx.execute(
                    "UPDATE world SET deaths_from=hole_to WHERE id=?1 AND hole_to IS NOT NULL",
                    [world],
                )?;
            }
        }
        tx.execute(
            "UPDATE world SET hole_from=NULL,hole_to=NULL WHERE id=?1",
            [world],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Takes out what lies after `tick`: the history was put back to an earlier state. A hole before
    /// it stays one.
    pub fn cut(&mut self, world: u32, tick: u64) -> Result<()> {
        let tx = self.db.transaction()?;
        for table in ["births", "deaths", "bodies", "copies"] {
            tx.execute(
                &format!("DELETE FROM {table} WHERE world=?1 AND tick>?2"),
                params![world, tick],
            )?;
        }
        tx.execute(
            "DELETE FROM dormant WHERE world=?1 AND since>?2",
            params![world, tick],
        )?;
        tx.execute(
            "UPDATE dormant SET last_copy=(SELECT MAX(tick) FROM copies WHERE world=?1)
             WHERE world=?1 AND last_copy>?2",
            params![world, tick],
        )?;
        tx.execute(
            "UPDATE world SET head=?2,deaths_from=MIN(deaths_from,?2),
             hole_from=CASE WHEN hole_from<?2 THEN hole_from END,
             hole_to=CASE WHEN hole_from<?2 THEN MIN(hole_to,?2) END,
             births=(SELECT COUNT(first_parent) FROM births WHERE world=?1),
             births_two=(SELECT COUNT(second_parent) FROM births WHERE world=?1) WHERE id=?1",
            params![world, tick],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Stores every body of one stored copy.
    pub fn store(&mut self, world: u32, copy: &Bodies) -> Result<()> {
        let tx = self.db.transaction()?;
        {
            let mut awake =
                tx.prepare_cached("INSERT OR REPLACE INTO bodies VALUES(?1,?2,?3,?4,?5,?6,?7)")?;
            let mut from = 0;
            for o in &copy.awake {
                let to = o.parts as usize;
                let body = write_body(&copy.parts[from..to]);
                from = to;
                awake.execute(params![
                    world,
                    copy.tick,
                    o.id as i64,
                    o.cell,
                    o.nodes,
                    o.pigment,
                    body
                ])?;
            }
            // Copies of an old history arrive newest first, so the last copy may be known already.
            let mut dormant = tx.prepare_cached(
                "INSERT INTO dormant VALUES(?1,?2,?3,?4,?5,?6) ON CONFLICT DO UPDATE
                 SET last_copy=excluded.last_copy WHERE excluded.last_copy>last_copy",
            )?;
            for s in &copy.dormant {
                dormant.execute(params![
                    world,
                    s.id as i64,
                    s.since,
                    s.cell,
                    s.pigment,
                    copy.tick
                ])?;
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO copies VALUES(?1,?2,?3,?4)",
            params![
                world,
                copy.tick,
                copy.awake.len() as i64,
                copy.dormant.len() as i64
            ],
        )?;
        tx.commit()?;
        // Puts everything up to here on the disk. Readers may hold it back; the next one gets it.
        let _ = self.db.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        Ok(())
    }
}

fn count_births(tx: &Transaction, world: u32, added: &Added) -> Result<()> {
    if added.0 > 0 {
        tx.prepare_cached(
            "UPDATE world SET births=births+?2,births_two=births_two+?3 WHERE id=?1",
        )?
        .execute(params![world, added.0, added.1])?;
    }
    Ok(())
}

fn write_rows(tx: &Transaction, world: u32, rows: &Rows) -> Result<()> {
    let mut added = Added::default();
    // The newest birth of a tick comes first in `Rows`; the table is filled faster in order.
    let mut births: Vec<&Birth> = rows.births.iter().collect();
    births.sort_unstable_by_key(|b| b.id);
    for b in births {
        add_birth(tx, world, b, &mut added)?;
    }
    for cell in &rows.vent_cells {
        add_birth(tx, world, &Birth::of(cell), &mut added)?;
    }
    count_births(tx, world, &added)?;
    let mut s = tx.prepare_cached("INSERT OR IGNORE INTO deaths VALUES(?1,?2,?3,?4,?5)")?;
    for &(id, tick, cause, cell) in &rows.deaths {
        s.execute(params![world, id as i64, tick as i64, cause as i64, cell])?;
    }
    Ok(())
}

/// Computes the ticks of a hole again, which ends at a stored copy. `None` when they are too many or
/// do not lead to that copy.
fn recompute(
    world: u32,
    (from, to): (u64, u64),
    history: &History,
    stop: &Stop,
) -> Result<Option<Rows>> {
    // Replaying starts at the newest copy before its end, so the hole is filled copy by copy.
    let copies = history.copies(world)?;
    let Some(first) = copies.iter().rposition(|&t| t <= from) else {
        return Ok(None);
    };
    if to - copies[first] > REFILL_TICKS {
        return Ok(None);
    }
    let mut all: Option<Rows> = None;
    let inside = copies[first + 1..].iter().copied().filter(|&t| t < to);
    for end in inside.chain([to]) {
        // The tick before a copy is the last one that is reached from the copy before it.
        let mut seen = None;
        let mut w = history.restore_seen(world, end - 1, stop, &mut |w| Rows::see(&mut seen, w))?;
        let mut rows = seen.context("a replay without a tick")?;
        w.step().map_err(anyhow::Error::msg)?;
        rows.observe(&w);
        // Another version of the engine may take another way. Then these are not the deaths of the
        // world on record.
        if w.hash().map_err(anyhow::Error::msg)? != history.digest(world, end)? {
            return Ok(None);
        }
        match &mut all {
            None => all = Some(rows),
            Some(all) => all.extend(rows),
        }
    }
    Ok(all)
}

// ------------------------------------------------------------------ the thread that writes

enum Message {
    TakeUp(u32, Arc<Origin>, Rows),
    Rows(u32, Rows),
    /// Bodies of a copy; whoever reads old copies waits until they are stored.
    Bodies(u32, Bodies, Option<mpsc::SyncSender<()>>),
    Fill(u32, Option<Rows>),
    /// All worlds are known now: complete what is missing.
    Mend,
    End(mpsc::SyncSender<()>),
}

#[derive(Default)]
struct State {
    /// Last tick whose rows are on record.
    heads: BTreeMap<u32, u64>,
    origins: BTreeMap<u32, Arc<Origin>>,
    offline: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // The state is replaced in single steps, so it is whole even after a panic elsewhere.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn update(&self, f: impl FnOnce(&mut State)) {
        f(&mut self.lock());
        self.changed.notify_all();
    }
}

/// The end of the record that the simulation thread holds. None of its calls waits or fails: when
/// the record cannot be written, the world goes on and the readers are told.
pub struct Recorder {
    to_writer: mpsc::Sender<Message>,
    shared: Arc<Shared>,
}

impl Recorder {
    /// Opens the record next to `history` and starts the thread that writes it. `thin`: remove full
    /// copies whose bodies are on record, but the newest 32 and every 65,536th tick.
    pub fn start(
        path: &Path,
        history: &History,
        fresh: bool,
        thin: bool,
        halt: &Arc<AtomicBool>,
    ) -> (Self, Arc<Records>) {
        let (to_writer, messages) = mpsc::channel();
        let shared = Arc::new(Shared::default());
        let records = Arc::new(Records {
            path: path_of(path),
            history: path.into(),
            shared: shared.clone(),
            counts: Mutex::default(),
        });
        let opened = Record::open(&records.path, history, fresh).and_then(|record| {
            for (id, ..) in record.known()? {
                if let Some(origin) = record.origin(id)? {
                    shared.lock().origins.insert(id, Arc::new(origin));
                }
            }
            Ok(record)
        });
        let writer = Writer {
            records: records.clone(),
            back: to_writer.clone(),
            thin,
            stop: Stop::on(halt),
        };
        let run = move || {
            if let Err(e) = opened.and_then(|record| writer.run(record, &messages)) {
                eprintln!("[world-server] the family record is offline: {e:#}");
                writer.records.shared.update(|s| s.offline = true);
                // Whoever waits for the end is answered; everything else is dropped.
                for m in messages {
                    if let Message::End(done) = m {
                        let _ = done.send(());
                        break;
                    }
                }
            }
        };
        std::thread::spawn(run);
        (Self { to_writer, shared }, records)
    }

    /// Takes up a world of the history. Its rows begin at its newest stored copy.
    pub fn take_up(
        &self,
        world: u32,
        seed: u64,
        rows: Rows,
        history: &History,
        made: SystemTime,
    ) -> Result<()> {
        let known = self.shared.lock().origins.get(&world).cloned();
        let origin = match known {
            Some(origin) => origin,
            None => {
                let (tick, digest) = history.start(world)?;
                Arc::new(Origin::new(seed, &digest, tick, made))
            }
        };
        self.shared.update(|s| {
            s.origins.insert(world, origin.clone());
        });
        self.send(Message::TakeUp(world, origin, rows));
        Ok(())
    }

    /// Call once all worlds that were there at the start are taken up.
    pub fn mend(&self) {
        self.send(Message::Mend);
    }

    /// Rows of ticks that the history has committed.
    pub fn rows(&self, world: u32, rows: Rows) {
        self.send(Message::Rows(world, rows));
    }

    /// The bodies of a copy that the history has committed.
    pub fn bodies(&self, world: u32, copy: Bodies) {
        self.send(Message::Bodies(world, copy, None));
    }

    /// Waits until everything handed over is written, but not longer than `most`.
    pub fn finish(self, most: Duration) {
        let (done, end) = mpsc::sync_channel(1);
        self.send(Message::End(done));
        let _ = end.recv_timeout(most);
    }

    fn send(&self, m: Message) {
        let _ = self.to_writer.send(m);
    }
}

#[derive(Clone)]
struct Writer {
    records: Arc<Records>,
    /// For the thread that reads old copies.
    back: mpsc::Sender<Message>,
    thin: bool,
    stop: Stop,
}

impl Writer {
    fn run(&self, mut record: Record, messages: &mpsc::Receiver<Message>) -> Result<()> {
        let shared = &self.records.shared;
        let moved = |world: u32, head: u64| {
            shared.update(|s| {
                let h = s.heads.entry(world).or_default();
                *h = head.max(*h);
            })
        };
        for m in messages {
            match m {
                Message::TakeUp(world, origin, rows) => {
                    let history = History::reader(&self.records.history)?;
                    record.take_up(world, &origin, &rows, &history)?;
                    jobs::release_memory();
                    moved(world, rows.head);
                }
                Message::Rows(world, rows) => {
                    record.append(world, &rows)?;
                    moved(world, rows.head);
                }
                Message::Bodies(world, copy, done) => {
                    record.store(world, &copy)?;
                    if let Some(done) = done {
                        let _ = done.send(());
                    }
                    if self.thin {
                        self.thin_out(world)?;
                    }
                }
                Message::Fill(world, rows) => record.fill(world, rows.as_ref())?,
                Message::Mend => {
                    let writer = self.clone();
                    std::thread::spawn(move || {
                        if let Err(e) = writer.mend() {
                            // A stop is no fault: the next start goes on where this one ended.
                            if writer.stop.check().is_ok() {
                                eprintln!(
                                    "[world-server] the family record stays incomplete: {e:#}"
                                );
                            }
                        }
                    });
                }
                Message::End(done) => {
                    // Closing the file moves its log into it.
                    drop(record);
                    let _ = done.send(());
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Stores the bodies of copies that were made without a record, and fills holes in the deaths.
    fn mend(&self) -> Result<()> {
        let reader = Reader::open(&self.records.path)?;
        let history = History::reader(&self.records.history)?;
        for world in reader.worlds()? {
            for tick in reader.missing(world, &history)? {
                let copy = Bodies::of(&history.restore_unless(world, tick, &self.stop)?);
                jobs::release_memory();
                let (done, stored) = mpsc::sync_channel(1);
                let _ = self.back.send(Message::Bodies(world, copy, Some(done)));
                stored.recv().context("the record is closed")?;
            }
            if let Some(hole) = reader.hole(world)? {
                let rows = match recompute(world, hole, &history, &self.stop) {
                    Err(e) if self.stop.check().is_ok() => {
                        eprintln!(
                            "[world-server] older deaths of world {world} stay unknown: {e:#}"
                        );
                        None
                    }
                    rows => rows?,
                };
                jobs::release_memory();
                let _ = self.back.send(Message::Fill(world, rows));
            }
        }
        Ok(())
    }

    fn thin_out(&self, world: u32) -> Result<()> {
        let reader = Reader::open(&self.records.path)?;
        let copies = History::reader(&self.records.history)?.copies(world)?;
        let stored = reader.copies(world, u64::MAX)?;
        let spare = history::spare_copies(&copies).filter(|t| stored.contains(t));
        history::drop_copies(&self.records.history, world, &spare.collect::<Vec<_>>())
    }
}

// ------------------------------------------------------------------ reading

/// The end of the record that the answers are read from.
pub struct Records {
    path: PathBuf,
    history: PathBuf,
    shared: Arc<Shared>,
    /// Tick, living and dormant descendants by world and organism.
    counts: Mutex<BTreeMap<(u32, u64), (u64, u64, u64)>>,
}

/// What `/api/line` is asked.
pub struct LineAsk {
    pub id: u64,
    pub second: bool,
    pub from_step: u64,
    pub limit: u64,
}

/// Either the answer or a refusal. The outer error is a fault of the record itself.
pub type Reply = Result<Result<Value, Refusal>>;

impl Records {
    pub fn origin(&self, world: u32) -> Option<Arc<Origin>> {
        self.shared.lock().origins.get(&world).cloned()
    }

    /// Opens the record for reading once it has everything up to `tick`. Blocking.
    pub fn reader(&self, world: u32, tick: u64) -> Result<Reader> {
        let end = Instant::now() + WAIT;
        let mut state = self.shared.lock();
        while !state.offline && state.heads.get(&world).is_none_or(|&h| h < tick) {
            let left = end.saturating_duration_since(Instant::now());
            ensure!(
                !left.is_zero(),
                "the record of world {world} has not reached tick {tick}"
            );
            state = match self.shared.changed.wait_timeout(state, left) {
                Ok((state, _)) => state,
                Err(e) => e.into_inner().0,
            };
        }
        ensure!(!state.offline, "it is not written any more");
        drop(state);
        Reader::open(&self.path)
    }

    /// Descendants through both parents that are awake or dormant, and the tick they were counted at:
    /// at most `COUNT_TICKS` ago, and never before the death of a dead organism. Blocking: one pass
    /// over the births after this one.
    fn descendants(
        &self,
        reader: &Reader,
        world: u32,
        id: u64,
        now: &World,
        died: Option<u64>,
    ) -> Result<(u64, u64, u64)> {
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = counts.get(&(world, id)) {
            let fresh = c.0 <= now.tick && now.tick - c.0 < COUNT_TICKS;
            if fresh && died.is_none_or(|t| t <= c.0) {
                return Ok(*c);
            }
        }
        // The lock is held during the pass, so that many readers do not make many passes.
        let family = reader.family(world, id)?;
        let living = now
            .life
            .organisms
            .iter()
            .filter(|o| family.has(o.id))
            .count();
        let dormant = now.life.spores.iter().filter(|s| family.has(s.id)).count();
        let count = (now.tick, living as u64, dormant as u64);
        if counts.len() >= KEPT_COUNTS {
            counts.clear();
        }
        counts.insert((world, id), count);
        Ok(count)
    }

    /// `/api/fate`: what became of an organism, seen from the committed state `now`.
    pub fn fate(&self, world: u32, origin: &Origin, id: u64, now: &World) -> Reply {
        let reader = self.reader(world, now.tick)?;
        let Some(birth) = reader.birth(world, id)?.filter(|b| b.tick <= now.tick) else {
            return Ok(Err(not_on_record(id)));
        };
        let (state, cell, since, death) = match whereabouts(now, id) {
            Whereabouts::Awake(o) => ("awake", Some(o.cell as u64), None, None),
            Whereabouts::Dormant(cell, since) => ("dormant", Some(cell), Some(since), None),
            Whereabouts::Gone => match reader.death(world, id)? {
                Some((tick, cause, cell)) => ("dead", Some(cell), None, Some((Some(tick), cause))),
                None => ("dead", None, None, Some((None, "not_recorded"))),
            },
        };
        let died = death.map(|(tick, _)| tick.unwrap_or(now.tick));
        let (at_tick, living, dormant) = self.descendants(&reader, world, id, now, died)?;
        Ok(Ok(json!({
            "world": world,
            "world_key": origin.key,
            "tick": now.tick,
            "id": id,
            "state": state,
            "birth_tick": birth.tick,
            "generation": birth.generation,
            "genome_hash": hex(birth.genes),
            "parent": known(birth.first),
            "second_parent": known(birth.second),
            "cell": cell,
            "dormant_since_tick": since,
            "death": death.map(|(tick, cause)| json!({"tick": tick, "cause": cause})),
            "descendants": {"living": living, "dormant": dormant, "at_tick": at_tick},
            "line_ended": death.is_some() && living + dormant == 0
        })))
    }

    /// `/api/line`: the parents of an organism back to where the record ends.
    pub fn line(&self, world: u32, origin: &Origin, tick: u64, ask: &LineAsk) -> Reply {
        let reader = self.reader(world, tick)?;
        let Some(first) = reader.birth(world, ask.id)?.filter(|b| b.tick <= tick) else {
            return Ok(Err(not_on_record(ask.id)));
        };
        let (line, missing) = reader.line(world, first, ask.second)?;
        let (from, last) = (ask.from_step as usize, line.len() - 1);
        if from > last {
            return Ok(Err(Refusal::parameter(
                "from_step",
                format!("the line ends at step {last}"),
            )));
        }
        let to = (from + ask.limit as usize).min(line.len());
        let copies = reader.copies(world, tick)?;
        let mut steps = vec![];
        for (k, b) in line.iter().enumerate().take(to).skip(from) {
            // From its birth until just before the birth of the next younger step.
            let end = k
                .checked_sub(1)
                .map_or(u64::MAX, |younger| line[younger].tick);
            let mut own = vec![];
            for &t in copies.iter().rev().filter(|&&t| b.tick <= t && t < end) {
                let (state, cell, nodes) = match reader.body(world, t, b.id)? {
                    Some(Stored::Awake { cell, nodes, .. }) => ("awake", cell, Some(nodes)),
                    Some(Stored::Dormant { cell, .. }) => ("dormant", cell, None),
                    None => continue,
                };
                own.push(json!({"tick": t, "state": state, "cell": cell, "nodes": nodes, "portrait": true}));
            }
            steps.push(json!({
                "step": k,
                "id": b.id,
                "birth_tick": b.tick,
                "generation": b.generation,
                "genome_hash": hex(b.genes),
                "parent": known(b.first),
                "second_parent": known(b.second),
                "copies": own
            }));
        }
        let (births, with_two_parents, founders) = reader.totals(world)?;
        let end = (to == line.len()).then(|| {
            let b = &line[last];
            let kind = match missing {
                Some(_) => "record_cut",
                None if b.tick == 0 => "founder",
                None => "vent_cell",
            };
            json!({
                "kind": kind,
                "id": b.id,
                "tick": b.tick,
                "generation": b.generation,
                "founders": (kind == "founder").then_some(founders),
                "missing_id": missing
            })
        });
        Ok(Ok(json!({
            "world": world,
            "world_key": origin.key,
            "tick": tick,
            "id": ask.id,
            "follow": if ask.second { "second" } else { "first" },
            "record_from_tick": origin.start_tick,
            "steps_back": last,
            "generation": line[0].generation,
            "births": {"with_two_parents": with_two_parents, "total": births},
            "portraits_from_tick": copies.first(),
            "steps": steps,
            "next_step": (to < line.len()).then_some(to),
            "end": end
        })))
    }

    /// `/api/portrait`: a body as it was in the copy stored at tick `at`.
    pub fn portrait(&self, world: u32, origin: &Origin, tick: u64, at: u64, id: u64) -> Reply {
        let reader = self.reader(world, tick)?;
        let copies = reader.copies(world, tick)?;
        if copies.binary_search(&at).is_err() {
            let history = History::reader(&self.history)?.copies(world)?;
            let nearest = |list: &[u64]| list.iter().copied().min_by_key(|t| t.abs_diff(at));
            if history.binary_search(&at).is_ok() {
                let from = copies.first().copied().filter(|&from| at < from);
                let from =
                    from.with_context(|| format!("the bodies of tick {at} are not on record yet"))?;
                return Ok(Err(
                    Refusal::new(Why::body_not_stored).with("from_tick", from)
                ));
            }
            let nearest = nearest(&copies).or_else(|| nearest(&history));
            return Ok(Err(Refusal::new(Why::no_copy)
                .with("tick", at)
                .with("nearest_tick", nearest.context("a world without a copy")?)));
        }
        let (Some(stored), Some(birth)) = (reader.body(world, at, id)?, reader.birth(world, id)?)
        else {
            return Ok(Err(not_on_record(id)));
        };
        let (state, cell, pigment, nodes, body) = match stored {
            Stored::Awake {
                cell,
                nodes,
                pigment,
                body,
            } => ("awake", cell, pigment, Some(nodes), Some(read_body(&body)?)),
            Stored::Dormant { cell, pigment } => ("dormant", cell, pigment, None, None),
        };
        Ok(Ok(json!({
            "world": world,
            "world_key": origin.key,
            "tick": at,
            "id": id,
            "state": state,
            "cell": cell,
            "generation": birth.generation,
            "genome_hash": hex(birth.genes),
            "pigment_nm": pigment,
            "nodes": nodes,
            "body": body
        })))
    }

    /// Why an organism is not awake: `dormant`, `dead` or `unknown`.
    pub fn not_awake(&self, world: u32, id: u64, now: &World) -> Result<&'static str> {
        if let Whereabouts::Dormant(..) = whereabouts(now, id) {
            return Ok("dormant");
        }
        let birth = self.reader(world, now.tick)?.birth(world, id)?;
        Ok(birth
            .filter(|b| b.tick <= now.tick)
            .map_or("unknown", |_| "dead"))
    }
}

fn not_on_record(id: u64) -> Refusal {
    Refusal::new(Why::not_on_record).with("id", id)
}

fn known(id: u64) -> Option<u64> {
    (id != 0).then_some(id)
}

fn hex(genes: u64) -> String {
    format!("{genes:016x}")
}

enum Whereabouts<'a> {
    Awake(&'a Organism),
    /// Its place and the tick since when.
    Dormant(u64, u64),
    Gone,
}

fn whereabouts(w: &World, id: u64) -> Whereabouts<'_> {
    if let Some(o) = w.life.organisms.iter().find(|o| o.id == id) {
        return Whereabouts::Awake(o);
    }
    match w.life.spores.iter().find(|s| s.id == id) {
        Some(s) => Whereabouts::Dormant(s.cell as u64, s.encyst_tick),
        None => Whereabouts::Gone,
    }
}

/// An organism and everybody who descends from it, as one bit for each id from its own on.
struct Family {
    first: u64,
    bits: Vec<u64>,
}

impl Family {
    /// Descendants only, not the organism itself.
    fn has(&self, id: u64) -> bool {
        id > self.first && self.holds(id)
    }

    fn holds(&self, id: u64) -> bool {
        let Some(at) = id.checked_sub(self.first) else {
            return false;
        };
        self.bits
            .get((at / 64) as usize)
            .is_some_and(|b| b >> (at % 64) & 1 == 1)
    }

    fn add(&mut self, id: u64) {
        let at = id - self.first;
        let word = (at / 64) as usize;
        if word >= self.bits.len() {
            self.bits.resize(word + 1, 0);
        }
        self.bits[word] |= 1 << (at % 64);
    }
}

enum Stored {
    Awake {
        cell: u64,
        nodes: u64,
        pigment: u64,
        body: Vec<u8>,
    },
    Dormant {
        cell: u64,
        pigment: u64,
    },
}

/// One read-only connection to the record.
pub struct Reader {
    db: Connection,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.busy_timeout(Duration::from_secs(10))?;
        db.execute_batch("PRAGMA cache_size=-1024; PRAGMA mmap_size=0;")?;
        Ok(Self { db })
    }

    fn worlds(&self) -> Result<Vec<u32>> {
        let mut s = self.db.prepare("SELECT id FROM world ORDER BY id")?;
        let r = s.query_map([], |r| r.get(0))?;
        Ok(r.collect::<rusqlite::Result<_>>()?)
    }

    /// First tick after which every death is on record.
    pub fn deaths_from(&self, world: u32) -> Result<u64> {
        let from = "SELECT COALESCE(hole_to,deaths_from) FROM world WHERE id=?1";
        Ok(self.db.query_row(from, [world], |r| r.get(0))?)
    }

    fn hole(&self, world: u32) -> Result<Option<(u64, u64)>> {
        let hole: (Option<u64>, Option<u64>) = self.db.query_row(
            "SELECT hole_from,hole_to FROM world WHERE id=?1",
            [world],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(hole.0.zip(hole.1))
    }

    /// Stored copies whose bodies are not on record, newest first.
    fn missing(&self, world: u32, history: &History) -> Result<Vec<u64>> {
        let stored = self.copies(world, u64::MAX)?;
        let copies = history.copies(world)?.into_iter().rev();
        Ok(copies
            .filter(|t| stored.binary_search(t).is_err())
            .collect())
    }

    /// Ticks up to `last` whose bodies are on record, oldest first.
    pub fn copies(&self, world: u32, last: u64) -> Result<Vec<u64>> {
        let mut s = self
            .db
            .prepare("SELECT tick FROM copies WHERE world=?1 AND tick<=?2 ORDER BY tick")?;
        let r = s.query_map(params![world, last.min(i64::MAX as u64)], |r| r.get(0))?;
        Ok(r.collect::<rusqlite::Result<_>>()?)
    }

    fn birth(&self, world: u32, id: u64) -> Result<Option<Birth>> {
        let found = self
            .db
            .prepare_cached(
                "SELECT id,first_parent,second_parent,tick,generation,genes FROM births WHERE world=?1 AND id=?2",
            )?
            .query_row(params![world, id as i64], |r| {
                Ok(Birth {
                    id: r.get::<_, i64>(0)? as u64,
                    first: r.get::<_, Option<i64>>(1)?.unwrap_or(0) as u64,
                    second: r.get::<_, Option<i64>>(2)?.unwrap_or(0) as u64,
                    tick: r.get(3)?,
                    generation: r.get(4)?,
                    genes: r.get::<_, i64>(5)? as u64,
                })
            });
        Ok(found.optional()?)
    }

    /// Tick, cause and place of a death.
    fn death(&self, world: u32, id: u64) -> Result<Option<(u64, &'static str, u64)>> {
        let found = self.db.query_row(
            "SELECT tick,cause,cell FROM deaths WHERE world=?1 AND id=?2",
            params![world, id as i64],
            |r| Ok((r.get(0)?, r.get::<_, usize>(1)?, r.get(2)?)),
        );
        let Some((tick, cause, cell)) = found.optional()? else {
            return Ok(None);
        };
        let cause = CAUSES
            .get(cause)
            .context("a cause this server does not know")?
            .1;
        Ok(Some((tick, cause, cell)))
    }

    /// The line from `birth` on, and the id of the first parent that has no row.
    fn line(&self, world: u32, birth: Birth, second: bool) -> Result<(Vec<Birth>, Option<u64>)> {
        let mut line = vec![birth];
        loop {
            let b = line[line.len() - 1];
            let next = if second && b.second != 0 {
                b.second
            } else {
                b.first
            };
            if next == 0 {
                return Ok((line, None));
            }
            // Ids only rise, so a parent with a higher one would be a damaged row.
            ensure!(
                next < b.id,
                "organism {} has the younger parent {next}",
                b.id
            );
            match self.birth(world, next)? {
                Some(parent) => line.push(parent),
                None => return Ok((line, Some(next))),
            }
        }
    }

    fn family(&self, world: u32, id: u64) -> Result<Family> {
        let mut family = Family {
            first: id,
            bits: vec![1],
        };
        let mut s = self.db.prepare(
            "SELECT id,first_parent,second_parent FROM births WHERE world=?1 AND id>?2 ORDER BY id",
        )?;
        let mut rows = s.query(params![world, id as i64])?;
        while let Some(r) = rows.next()? {
            let parent =
                |k: usize| -> Result<u64> { Ok(r.get::<_, Option<i64>>(k)?.unwrap_or(0) as u64) };
            if family.holds(parent(1)?) || family.holds(parent(2)?) {
                family.add(r.get::<_, i64>(0)? as u64);
            }
        }
        Ok(family)
    }

    fn body(&self, world: u32, tick: u64, id: u64) -> Result<Option<Stored>> {
        let awake = self
            .db
            .prepare_cached(
                "SELECT cell,nodes,pigment,body FROM bodies WHERE world=?1 AND tick=?2 AND id=?3",
            )?
            .query_row(params![world, tick, id as i64], |r| {
                Ok(Stored::Awake {
                    cell: r.get(0)?,
                    nodes: r.get(1)?,
                    pigment: r.get(2)?,
                    body: r.get(3)?,
                })
            })
            .optional()?;
        if awake.is_some() {
            return Ok(awake);
        }
        let dormant = self
            .db
            .prepare_cached(
                "SELECT cell,pigment FROM dormant WHERE world=?1 AND id=?2 AND since<=?3 AND last_copy>=?3",
            )?
            .query_row(params![world, id as i64, tick], |r| {
                Ok(Stored::Dormant {
                    cell: r.get(0)?,
                    pigment: r.get(1)?,
                })
            });
        Ok(dormant.optional()?)
    }

    /// Births with a parent, those with two, and how many founders people placed.
    fn totals(&self, world: u32) -> Result<(u64, u64, u64)> {
        Ok(self.db.query_row(
            "SELECT births,births_two,founders FROM world WHERE id=?1",
            [world],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?)
    }
}
