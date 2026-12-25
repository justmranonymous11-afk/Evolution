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
    series::{self, Census},
};
use anyhow::{anyhow, ensure, Context, Result};
use protocol::{DeathCause, Genome};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Transaction};
use serde::Serialize;
use serde_json::{json, Value};
use sim_life::{development::Node, DormantSpore, LineageRecord, Organism};
use sim_world::World;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    mem::size_of,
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
/// Longest time a write waits for a file that somebody else has locked, before it counts as a fault.
const BUSY: Duration = Duration::from_secs(2);
/// Time from a fault to the next try; it doubles from try to try up to the second one.
const RETRY: Duration = Duration::from_secs(2);
const RETRY_MOST: Duration = Duration::from_secs(60);
/// Memory for what waits meanwhile. That is some thousand ticks of a full world.
const WAITING_BYTES: usize = 64 << 20;
const FORMAT: i64 = 2;
/// Ticks between two looks at who is awake, from which the record learns who woke. Batches end there.
pub(crate) const AWAKE_TICKS: u64 = 64;
/// Largest id and tick a table can hold.
pub const ID_MAX: u64 = i64::MAX as u64;

const TABLES: &str = "
 CREATE TABLE IF NOT EXISTS world(id INTEGER PRIMARY KEY,key TEXT NOT NULL,seed INTEGER NOT NULL,start_digest TEXT NOT NULL,engine_commit TEXT NOT NULL,start_tick INTEGER NOT NULL,started_utc TEXT NOT NULL,start_count INTEGER NOT NULL,founders INTEGER NOT NULL,head INTEGER NOT NULL,deaths_from INTEGER NOT NULL,hole_from INTEGER,hole_to INTEGER,births INTEGER NOT NULL,births_two INTEGER NOT NULL);
 CREATE TABLE IF NOT EXISTS births(world INTEGER NOT NULL,id INTEGER NOT NULL,first_parent INTEGER,second_parent INTEGER,tick INTEGER NOT NULL,generation INTEGER NOT NULL,genes INTEGER NOT NULL,root INTEGER NOT NULL,PRIMARY KEY(world,id)) WITHOUT ROWID;
 CREATE INDEX IF NOT EXISTS births_first_parent ON births(world,first_parent);
 CREATE TABLE IF NOT EXISTS deaths(world INTEGER NOT NULL,id INTEGER NOT NULL,tick INTEGER NOT NULL,cause INTEGER NOT NULL,cell INTEGER NOT NULL,PRIMARY KEY(world,id)) WITHOUT ROWID;
 CREATE INDEX IF NOT EXISTS deaths_tick ON deaths(world,tick);
 CREATE TABLE IF NOT EXISTS copies(world INTEGER NOT NULL,tick INTEGER NOT NULL,awake INTEGER NOT NULL,dormant INTEGER NOT NULL,PRIMARY KEY(world,tick)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS bodies(world INTEGER NOT NULL,tick INTEGER NOT NULL,id INTEGER NOT NULL,cell INTEGER NOT NULL,nodes INTEGER NOT NULL,pigment INTEGER NOT NULL,body BLOB NOT NULL,PRIMARY KEY(world,tick,id)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS dormant(world INTEGER NOT NULL,id INTEGER NOT NULL,since INTEGER NOT NULL,cell INTEGER NOT NULL,pigment INTEGER NOT NULL,last_copy INTEGER NOT NULL,PRIMARY KEY(world,id,since)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS woke(world INTEGER NOT NULL,id INTEGER NOT NULL,tick INTEGER NOT NULL,PRIMARY KEY(world,id,tick)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS series(world INTEGER NOT NULL,tick INTEGER NOT NULL,living INTEGER NOT NULL,dormant INTEGER NOT NULL,births INTEGER NOT NULL,deaths INTEGER NOT NULL,vent_cells INTEGER NOT NULL,nodes_max INTEGER,nodes_median REAL,temperature_k REAL NOT NULL,sea_level_m REAL NOT NULL,families BLOB NOT NULL,PRIMARY KEY(world,tick)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS events(world INTEGER NOT NULL,kind TEXT NOT NULL,tick INTEGER NOT NULL,cell INTEGER,by_people INTEGER NOT NULL,PRIMARY KEY(world,kind,tick)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS first_genes(world INTEGER NOT NULL,id INTEGER NOT NULL,changed INTEGER NOT NULL,PRIMARY KEY(world,id)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS copy_genes(world INTEGER NOT NULL,tick INTEGER NOT NULL,id INTEGER NOT NULL,genes INTEGER NOT NULL,PRIMARY KEY(world,tick,id)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS tests(world INTEGER NOT NULL,tick INTEGER NOT NULL,score TEXT NOT NULL,PRIMARY KEY(world,tick)) WITHOUT ROWID;
";

/// The file of the record that belongs to a history.
pub fn path_of(history: &Path) -> PathBuf {
    history.with_extension("record.sqlite")
}

// ------------------------------------------------------------------ what tells worlds apart

/// What tells a world from every other one that ever had its number.
#[derive(Clone, Debug, PartialEq)]
pub struct Origin {
    /// See `world_key`. Made once, when its record begins, and kept there: neither a restart nor a newer
    /// program changes it.
    pub key: String,
    pub seed: u64,
    pub digest: String,
    pub commit: String,
    pub start_tick: u64,
    pub started_utc: String,
}

impl Origin {
    pub fn new(world: u32, seed: u64, digest: &str, start_tick: u64, started: SystemTime) -> Self {
        Self {
            key: world_key(world, seed, digest, ENGINE_COMMIT),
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

/// First 16 hex digits of BLAKE3 over seed, digest of the first copy and commit of the program that began
/// the record. Two copies made at the same tick begin alike, so all worlds but the main one add their
/// number: a database gives a number to one world only.
pub fn world_key(world: u32, seed: u64, digest: &str, commit: &str) -> String {
    let copy = if world == 0 { String::new() } else { format!("|{world}") };
    let hash = blake3::hash(format!("{seed}|{digest}|{commit}{copy}").as_bytes());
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
pub(crate) struct Birth {
    pub id: u64,
    pub first: u64,
    pub second: u64,
    pub tick: u64,
    pub generation: u32,
    pub genes: u64,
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

/// What the genes in the row of a birth are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Genes {
    /// Those at birth.
    AtBirth,
    /// The birth lies before the record. They are those of the first copy, and no virus had changed the
    /// genes of this body by then.
    OfFirstCopy,
    /// The same, but a virus had changed them before: those at birth are not known.
    Changed,
}

impl Genes {
    /// As the key `birth_genes` of the answers names it.
    pub fn name(self) -> &'static str {
        match self {
            Self::AtBirth => "recorded",
            Self::OfFirstCopy => "first_copy",
            Self::Changed => "unknown",
        }
    }

    /// The genes at birth, when those of the row are.
    fn at_birth(self, of_the_row: u64) -> Option<String> {
        (self != Self::Changed).then(|| hex(of_the_row))
    }
}

/// The bodies whose genes a virus has changed at least once. Its host counts that, awake or dormant.
fn touched(w: &World) -> BTreeSet<u64> {
    let hosts = w.patho.hosts.iter();
    hosts.filter(|(_, h)| h.total_transductions > 0).map(|(&id, _)| id).collect()
}

/// The engine hashes genes only as part of a body, so this makes one around them.
fn hash_of(genome: &Genome) -> u64 {
    let body = DormantSpore {
        id: 0,
        parent: 0,
        orig_birth_tick: 0,
        generation: 0,
        cell: 0,
        position: [0.0; 3],
        genome: genome.clone(),
        biomass: 0,
        autotrophic_stock: 0.0,
        encyst_tick: 0,
        fixed: 0,
        ingested: 0,
        oxidized: 0,
        fermented: 0,
        second_parent: 0,
        damage: 0.0,
        senescence_load_ppm: 0,
        senescence_rem: 0,
        last_senescence_tick: 0,
        dismantled_struct_c: 0,
    };
    body.genome_hash()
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
    /// Ids of everybody awake, every `AWAKE_TICKS`.
    awake: Vec<(u64, Vec<u64>)>,
    /// What the rows of the series are counted from.
    censuses: Vec<Census>,
}

impl Rows {
    /// Memory they take, about.
    fn bytes(&self) -> usize {
        let ids: usize = self.awake.iter().map(|a| a.1.len()).sum();
        let censuses: usize = self.censuses.iter().map(Census::bytes).sum();
        size_of::<Self>()
            + self.births.len() * size_of::<Birth>()
            + self.deaths.len() * size_of::<(u64, u64, DeathCause, u16)>()
            + self.vent_cells.len() * size_of::<Organism>()
            + ids * size_of::<u64>()
            + censuses
    }

    /// Adds the rows of the ticks that follow.
    fn extend(&mut self, next: Rows) {
        self.head = next.head;
        self.births.extend(next.births);
        self.deaths.extend(next.deaths);
        self.vent_cells.extend(next.vent_cells);
        self.awake.extend(next.awake);
        self.censuses.extend(next.censuses);
    }

    pub fn after(w: &World) -> Self {
        Self {
            after: w.tick,
            head: w.tick,
            births: vec![],
            deaths: vec![],
            vent_cells: vec![],
            formed: w.life.abiogenesis_events,
            awake: vec![],
            censuses: vec![],
        }
    }

    /// The same with a first look at who is awake, for a world that is taken up.
    pub fn from(w: &World) -> Self {
        let mut rows = Self::after(w);
        rows.awake.push((w.tick, awake(w)));
        rows
    }

    /// For a replay: begins at the first state it gets and observes the others.
    pub fn see(rows: &mut Option<Self>, w: &World) {
        match rows {
            None => *rows = Some(Self::from(w)),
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
        if w.tick % AWAKE_TICKS == 0 {
            self.awake.push((w.tick, awake(w)));
        }
        if w.tick % series::EVERY == 0 {
            self.censuses.push(Census::of(w));
        }
    }
}

fn awake(w: &World) -> Vec<u64> {
    w.life.organisms.iter().map(|o| o.id).collect()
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
    /// Genes of the few that a virus has changed. All others have those of their birth.
    changed: Vec<(u64, Genome)>,
    census: Census,
}

impl Bodies {
    /// Memory they take, about.
    fn bytes(&self) -> usize {
        self.awake.len() * size_of::<AwakeRow>()
            + self.parts.len() * size_of::<RawPart>()
            + self.dormant.len() * size_of::<DormantRow>()
            + self.census.bytes()
    }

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
        let touched = touched(w);
        let genes = life.organisms.iter().map(|o| (o.id, &*o.genome));
        let genes = genes.chain(life.spores.iter().map(|s| (s.id, &s.genome)));
        let changed = match touched.is_empty() {
            true => vec![],
            false => genes.filter(|(id, _)| touched.contains(id)).map(|(id, g)| (id, g.clone())).collect(),
        };
        Self {
            changed,
            tick: w.tick,
            awake,
            dormant: dormant.collect(),
            parts,
            census: Census::of(w),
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

/// Adds a number to `out`, seven bits to the byte.
pub(crate) fn put(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Takes the next number that `put` wrote.
pub(crate) fn take(raw: &mut &[u8]) -> Result<u64> {
    let mut v = 0;
    for shift in (0..64).step_by(7) {
        let (&b, rest) = raw.split_first().context("a stored list is cut short")?;
        *raw = rest;
        v |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Ok(v);
        }
    }
    anyhow::bail!("a stored list is damaged")
}

fn read_body(mut raw: &[u8]) -> Result<Body> {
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

pub(crate) const CAUSES: [(DeathCause, &str); 11] = [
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
    /// By world: who was awake at the last look, and its tick.
    awake: BTreeMap<u32, (u64, Vec<u64>)>,
}

/// Adds births of one world and counts those that are really new.
struct Births<'a> {
    tx: &'a Transaction<'a>,
    world: u32,
    /// First tick of the record. Whoever was there then begins a family.
    start: u64,
    added: u64,
    with_two_parents: u64,
}

impl<'a> Births<'a> {
    fn of(tx: &'a Transaction<'a>, world: u32) -> Result<Self> {
        let start = "SELECT start_tick FROM world WHERE id=?1";
        Ok(Self {
            tx,
            world,
            start: tx.query_row(start, [world], |r| r.get(0))?,
            added: 0,
            with_two_parents: 0,
        })
    }

    /// Parents come before their children, so that the family of a newborn, that of its first parent,
    /// is one look-up.
    fn add(&mut self, b: &Birth) -> Result<()> {
        let known = |id: u64| (id != 0).then_some(id as i64);
        let root = match known(b.first).filter(|_| b.tick > self.start) {
            Some(parent) => self
                .tx
                .prepare_cached("SELECT root FROM births WHERE world=?1 AND id=?2")?
                .query_row(params![self.world, parent], |r| r.get(0))
                .optional()?,
            None => None,
        };
        let new = self
            .tx
            .prepare_cached("INSERT OR IGNORE INTO births VALUES(?1,?2,?3,?4,?5,?6,?7,?8)")?
            .execute(params![
                self.world,
                b.id as i64,
                known(b.first),
                known(b.second),
                b.tick as i64,
                b.generation,
                b.genes as i64,
                root.unwrap_or(b.id as i64)
            ])?;
        if new == 1 && b.first != 0 {
            self.added += 1;
            self.with_two_parents += u64::from(b.second != 0);
        }
        Ok(())
    }

    fn end(self) -> Result<()> {
        if self.added > 0 {
            let sql = "UPDATE world SET births=births+?2,births_two=births_two+?3 WHERE id=?1";
            self.tx.prepare_cached(sql)?.execute(params![
                self.world,
                self.added,
                self.with_two_parents
            ])?;
        }
        Ok(())
    }
}

/// Births of the history that the record does not have, up to `last_tick`.
fn import(births: &mut Births, history: &History, last_tick: u64) -> Result<()> {
    let world = births.world;
    let after: i64 = births.tx.query_row(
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
        births.add(&birth)
    })
}

impl Record {
    /// Opens the record of a history, or makes an empty one. `fresh`: the history was just made, so a
    /// file that is there already is about another one. Such a file is renamed and kept.
    pub fn open(path: &Path, history: &History, fresh: bool) -> Result<Self> {
        let (record, old) = Self::open_file(path)?;
        let mut other = None;
        for (id, key, start, digest) in record.known()? {
            if old || fresh || !record.fits(id, (start, digest), history)? {
                other = Some(key);
            }
        }
        let Some(key) = other else {
            return if old { Self::renew(record, path) } else { Ok(record) };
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
            "[world-server] {} belonged to another world or has an old form; it is now {}",
            path.display(),
            kept.display()
        );
        Ok(Self::open_file(path)?.0)
    }

    /// An old record without a world in it has nothing to keep.
    fn renew(old: Self, path: &Path) -> Result<Self> {
        drop(old);
        std::fs::remove_file(path)?;
        Ok(Self::open_file(path)?.0)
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

    /// Also says whether the file has an older form, which this server does not add to.
    fn open_file(path: &Path) -> Result<(Self, bool)> {
        let db = Connection::open(path)?;
        db.busy_timeout(BUSY)?;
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
        let old = (1..FORMAT).contains(&format);
        if !old {
            db.execute_batch(TABLES)?;
            db.execute_batch(&format!("PRAGMA user_version={FORMAT}"))?;
        }
        let awake = BTreeMap::new();
        Ok((Self { db, awake }, old))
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
        virus: bool,
    ) -> Result<()> {
        match self.head(world)? {
            None => {
                let start = history.restore(world, origin.start_tick)?;
                self.begin(world, origin, &start, history, rows.after, virus)?;
                self.store(world, &Bodies::of(&start))?;
            }
            Some(head) => {
                let known = "SELECT 1 FROM first_genes WHERE world=?1 AND id=0";
                if !self.db.prepare(known)?.exists([world])? {
                    // A record from before this table.
                    let start = history.restore(world, origin.start_tick)?;
                    let tx = self.db.transaction()?;
                    write_first_genes(&tx, world, &start)?;
                    tx.commit()?;
                }
                if head > rows.head {
                    self.cut(world, rows.head)?;
                } else if head < rows.after {
                    self.skip_to(world, rows.after, history)?;
                }
            }
        }
        self.append(world, rows)
    }

    /// Starts the record of a world with everybody in its first stored copy, awake or dormant. For a
    /// history from before there was a record it also takes the births of that history up to `tick`;
    /// the deaths of that time were not stored, so they begin with a hole. `virus`: people released one
    /// in this first copy.
    fn begin(
        &mut self,
        world: u32,
        origin: &Origin,
        start: &World,
        history: &History,
        tick: u64,
        virus: bool,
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
        let mut add = Births::of(&tx, world)?;
        for b in births.chain(life.spores.iter().map(Birth::of_dormant)) {
            add.add(&b)?;
        }
        if tick > start.tick {
            import(&mut add, history, tick)?;
        }
        add.end()?;
        write_first_genes(&tx, world, start)?;
        series::write_first_events(&tx, world, start, virus)?;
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
        // Kept only when the rows are: after a fault the same rows come again.
        let mut looked = (!rows.awake.is_empty()).then(|| self.awake.get(&world).cloned().unwrap_or_default());
        write_rows(&tx, world, rows, looked.as_mut().unwrap_or(&mut Default::default()))?;
        tx.execute(
            "UPDATE world SET head=MAX(head,?2) WHERE id=?1",
            params![world, rows.head],
        )?;
        tx.commit()?;
        if let Some(looked) = looked {
            self.awake.insert(world, looked);
        }
        Ok(())
    }

    /// Goes on at `tick` although the ticks since the head of the record were never handed over. The
    /// births come from the history. The deaths are missing until `recompute` has found them.
    fn skip_to(&mut self, world: u32, tick: u64, history: &History) -> Result<()> {
        let tx = self.db.transaction()?;
        let mut add = Births::of(&tx, world)?;
        import(&mut add, history, tick)?;
        add.end()?;
        tx.execute(
            "UPDATE world SET hole_from=COALESCE(hole_from,head),hole_to=?2,head=?2 WHERE id=?1",
            params![world, tick],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Ends a hole in the deaths with what `recompute` found. Without rows the record says from then
    /// on that its deaths begin after the hole. One that has grown meanwhile stays, and is computed
    /// again.
    fn fill(&mut self, world: u32, hole: (u64, u64), rows: Option<&Rows>) -> Result<()> {
        let tx = self.db.transaction()?;
        let this = "WHERE id=?1 AND hole_from=?2 AND hole_to=?3";
        match rows {
            Some(rows) => write_rows(&tx, world, rows, &mut Default::default())?,
            None => {
                tx.execute(
                    &format!("UPDATE world SET deaths_from=hole_to {this}"),
                    params![world, hole.0, hole.1],
                )?;
            }
        }
        tx.execute(
            &format!("UPDATE world SET hole_from=NULL,hole_to=NULL {this}"),
            params![world, hole.0, hole.1],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Takes out what lies after `tick`: the history was put back to an earlier state. A hole before
    /// it stays one.
    pub fn cut(&mut self, world: u32, tick: u64) -> Result<()> {
        let tx = self.db.transaction()?;
        for table in [
            "births", "deaths", "bodies", "copies", "copy_genes", "woke", "series", "tests",
        ] {
            tx.execute(
                &format!("DELETE FROM {table} WHERE world=?1 AND tick>?2"),
                params![world, tick],
            )?;
        }
        // What people did to a copy when they made it belongs to its first state.
        tx.execute(
            "DELETE FROM events WHERE world=?1 AND tick>?2 AND by_people=0",
            params![world, tick],
        )?;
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
        self.awake.remove(&world);
        Ok(())
    }

    /// Moves the log of the file into it. Without this the last one who has the file open does it.
    fn close(&self) {
        let _ = self.db.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
    }

    fn newest_copy(&self, world: u32) -> Result<Option<u64>> {
        let newest = "SELECT MAX(tick) FROM copies WHERE world=?1";
        Ok(self.db.query_row(newest, [world], |r| r.get(0))?)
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
            let mut genes = tx.prepare_cached("INSERT OR REPLACE INTO copy_genes VALUES(?1,?2,?3,?4)")?;
            for (id, genome) in &copy.changed {
                genes.execute(params![world, copy.tick, *id as i64, hash_of(genome) as i64])?;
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
        let start = "SELECT start_tick=?2 FROM world WHERE id=?1";
        if copy.tick % series::EVERY == 0
            || tx.query_row(start, params![world, copy.tick], |r| r.get(0))?
        {
            copy.census.count(&tx, world)?;
        }
        tx.commit()?;
        // Puts everything up to here on the disk. Readers may hold it back; the next one gets it.
        let _ = self.db.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        Ok(())
    }
}

/// Names the bodies whose birth is only known from the first copy, with 1 for those whose genes a virus
/// had changed by then. The row with id 0 says that the list is there.
fn write_first_genes(tx: &Transaction, world: u32, start: &World) -> Result<()> {
    let life = &start.life;
    let logged: BTreeSet<u64> = life.lineage_log.iter().map(|r| r.child_id).collect();
    let bodies = life.organisms.iter().map(|o| (o.id, o.birth_tick));
    let bodies = bodies.chain(life.spores.iter().map(|s| (s.id, s.orig_birth_tick)));
    let touched = touched(start);
    let mut s = tx.prepare("INSERT OR IGNORE INTO first_genes VALUES(?1,?2,?3)")?;
    for (id, _) in bodies.filter(|(id, born)| *born < start.tick && !logged.contains(id)) {
        s.execute(params![world, id as i64, touched.contains(&id)])?;
    }
    s.execute(params![world, 0, 0])?;
    Ok(())
}

fn write_rows(
    tx: &Transaction,
    world: u32,
    rows: &Rows,
    awake: &mut (u64, Vec<u64>),
) -> Result<()> {
    let mut add = Births::of(tx, world)?;
    for cell in &rows.vent_cells {
        add.add(&Birth::of(cell))?;
    }
    // The newest birth of a tick comes first in `Rows`; the table is filled faster in order.
    let mut births: Vec<&Birth> = rows.births.iter().collect();
    births.sort_unstable_by_key(|b| b.id);
    for b in births {
        add.add(b)?;
    }
    add.end()?;
    let mut s = tx.prepare_cached("INSERT OR IGNORE INTO deaths VALUES(?1,?2,?3,?4,?5)")?;
    for &(id, tick, cause, cell) in &rows.deaths {
        s.execute(params![world, id as i64, tick as i64, cause as i64, cell])?;
    }
    for (tick, ids) in &rows.awake {
        write_woken(tx, world, awake, *tick, ids)?;
    }
    for census in &rows.censuses {
        census.count(tx, world)?;
    }
    Ok(())
}

/// Whoever is awake now, was not at the last look and is older than that has woken in between.
fn write_woken(
    tx: &Transaction,
    world: u32,
    before: &mut (u64, Vec<u64>),
    tick: u64,
    ids: &[u64],
) -> Result<()> {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    // The first look has nothing to compare with.
    let known = before.0 > 0 || !before.1.is_empty();
    if known && before.0 < tick {
        let mut older =
            tx.prepare_cached("SELECT 1 FROM births WHERE world=?1 AND id=?2 AND tick<=?3")?;
        let mut woke = tx.prepare_cached("INSERT OR IGNORE INTO woke VALUES(?1,?2,?3)")?;
        for &id in ids.iter().filter(|id| before.1.binary_search(id).is_err()) {
            if older.exists(params![world, id as i64, before.0])? {
                woke.execute(params![world, id as i64, tick])?;
            }
        }
    }
    *before = (tick, ids);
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
    /// The last one says whether people released a virus in its first state.
    TakeUp(u32, Arc<Origin>, Rows, bool),
    Rows(u32, Rows),
    /// Bodies of a copy; whoever reads old copies waits until they are stored.
    Bodies(u32, Bodies, Option<mpsc::SyncSender<()>>),
    /// Bodies of a copy before which rows were dropped. The record goes on from there.
    GoOn(u32, Bodies),
    /// What `recompute` found for a hole.
    Fill(u32, (u64, u64), Option<Rows>),
    /// All worlds are known now: complete what is missing.
    Mend,
    End(mpsc::SyncSender<()>),
}

#[derive(Default)]
struct State {
    /// Last tick whose rows are on record.
    heads: BTreeMap<u32, u64>,
    /// Newest copy whose bodies are on record.
    copies: BTreeMap<u32, u64>,
    origins: BTreeMap<u32, Arc<Origin>>,
    /// The file cannot be written just now.
    offline: bool,
    /// Worlds that lack ticks from such a time.
    behind: BTreeSet<u32>,
}

impl State {
    fn is_stuck(&self, world: u32) -> bool {
        self.offline || self.behind.contains(&world)
    }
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

/// What still has to be written, in order. The first one stays until it is.
#[derive(Default)]
struct Waiting {
    messages: VecDeque<Message>,
    /// Worlds whose rows were dropped. Each goes on at its next stored copy.
    behind: BTreeSet<u32>,
}

impl Waiting {
    /// The next one; waits for it when there is none. `None`: nobody can send any more.
    fn first(&mut self, new: &mpsc::Receiver<Message>) -> Option<&Message> {
        while self.messages.is_empty() {
            self.add(new.recv().ok()?);
        }
        self.messages.front()
    }

    fn add(&mut self, m: Message) {
        self.messages.push_back(match m {
            Message::Rows(world, _) if self.behind.contains(&world) => return,
            Message::Bodies(world, copy, None) if self.behind.remove(&world) => Message::GoOn(world, copy),
            m => m,
        });
    }

    /// Rows before the first ones are missing: they are of no use, and so are those that follow them.
    fn drop_first(&mut self) {
        if let Some(Message::Rows(world, _)) = self.messages.pop_front() {
            self.behind.insert(world);
            for m in std::mem::take(&mut self.messages) {
                self.add(m);
            }
        }
    }

    /// Keeps the memory bounded. The births of dropped rows are in the history, and the deaths can be
    /// computed again.
    fn shed(&mut self) {
        let bytes = |m: &Message| match m {
            Message::TakeUp(_, _, rows, _) | Message::Rows(_, rows) | Message::Fill(_, _, Some(rows)) => rows.bytes(),
            Message::Bodies(_, copy, _) | Message::GoOn(_, copy) => copy.bytes(),
            _ => 0,
        };
        if self.messages.iter().map(bytes).sum::<usize>() <= WAITING_BYTES {
            return;
        }
        let behind = &mut self.behind;
        self.messages.retain(|m| match m {
            Message::Rows(world, _) | Message::Bodies(world, _, None) | Message::GoOn(world, _) => {
                behind.insert(*world);
                false
            }
            // Copies read again for older bodies, and computed deaths: `mend` finds out what is missing.
            Message::Bodies(..) | Message::Fill(..) => false,
            _ => true,
        });
    }

    /// Collects for so long what comes, but not after the end was called.
    fn wait(&mut self, most: Duration, new: &mpsc::Receiver<Message>) {
        let end = Instant::now() + most;
        while !self.is_ending() {
            let left = end.saturating_duration_since(Instant::now());
            match new.recv_timeout(left) {
                Ok(m) => self.add(m),
                Err(_) => break,
            }
            self.shed();
        }
    }

    fn is_ending(&self) -> bool {
        self.messages.iter().any(|m| matches!(m, Message::End(_)))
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
            shares: Mutex::default(),
            sinces: Mutex::default(),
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
            mending: Arc::default(),
        };
        std::thread::spawn(move || writer.run(opened, fresh, &messages));
        (Self { to_writer, shared }, records)
    }

    /// Takes up a world of the history. Its rows begin at its newest stored copy. `virus`: this world
    /// was just made as a copy in which people released one, which its state does not tell.
    pub fn take_up(
        &self,
        world: u32,
        seed: u64,
        rows: Rows,
        history: &History,
        made: SystemTime,
        virus: bool,
    ) -> Result<()> {
        let known = self.shared.lock().origins.get(&world).cloned();
        let origin = match known {
            Some(origin) => origin,
            None => {
                let (tick, digest) = history.start(world)?;
                Arc::new(Origin::new(world, seed, &digest, tick, made))
            }
        };
        self.shared.update(|s| {
            s.origins.insert(world, origin.clone());
        });
        self.send(Message::TakeUp(world, origin, rows, virus));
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
    /// Held by the one thread that completes what is missing.
    mending: Arc<Mutex<()>>,
}

impl Writer {
    /// Writes what is handed over, in order. A fault does not end that: the same message is tried again
    /// after a while, and what comes meanwhile waits.
    fn run(&self, mut record: Result<Record>, fresh: bool, messages: &mpsc::Receiver<Message>) {
        let shared = &self.records.shared;
        let (mut waiting, mut pause) = (Waiting::default(), RETRY);
        let mut opened = record.is_ok();
        loop {
            let fault = match &mut record {
                Ok(record) => loop {
                    let Some(m) = waiting.first(messages) else { return };
                    match self.write(record, m) {
                        Err(e) => break e,
                        Ok(true) => {
                            if let Some(Message::End(done)) = waiting.messages.pop_front() {
                                // Closing the file moves its log into it.
                                record.close();
                                let _ = done.send(());
                                return;
                            }
                        }
                        Ok(false) => waiting.drop_first(),
                    }
                    pause = RETRY;
                    let offline = shared.lock().offline;
                    if offline {
                        eprintln!("[world-server] the family record is written again");
                    }
                    if offline || shared.lock().behind != waiting.behind {
                        shared.update(|s| (s.offline, s.behind) = (false, waiting.behind.clone()));
                    }
                },
                Err(e) => std::mem::replace(e, anyhow!("it could not be opened")),
            };
            if !shared.lock().offline {
                eprintln!("[world-server] the family record is offline and is tried again: {fault:#}");
                shared.update(|s| s.offline = true);
            }
            if waiting.is_ending() {
                // The next start computes again what is missing.
                eprintln!("[world-server] the family record ends without the newest ticks: {fault:#}");
                for m in waiting.messages {
                    if let Message::End(done) = m {
                        let _ = done.send(());
                    }
                }
                return;
            }
            waiting.wait(pause, messages);
            pause = (2 * pause).min(RETRY_MOST);
            let awake = record.map(|r| r.awake).unwrap_or_default();
            record = match opened {
                true => Record::open_file(&self.records.path).map(|(new, _)| Record { awake, ..new }),
                false => self.open_late(fresh),
            };
            opened |= record.is_ok();
        }
    }

    /// Opens a record that could not be opened at the start. What it says about its worlds counts.
    fn open_late(&self, fresh: bool) -> Result<Record> {
        let record = Record::open(&self.records.path, &History::reader(&self.records.history)?, fresh)?;
        for (id, ..) in record.known()? {
            if let Some(origin) = record.origin(id)? {
                self.records.shared.update(|s| {
                    s.origins.insert(id, Arc::new(origin));
                });
            }
        }
        Ok(record)
    }

    /// Does what a message says, all of it or nothing. False when rows before these are missing.
    fn write(&self, record: &mut Record, m: &Message) -> Result<bool> {
        let shared = &self.records.shared;
        let moved = |world: u32, head: u64| {
            shared.update(|s| {
                let h = s.heads.entry(world).or_default();
                *h = head.max(*h);
            })
        };
        let copied = |world: u32, tick: u64| {
            shared.update(|s| {
                let t = s.copies.entry(world).or_default();
                *t = tick.max(*t);
            })
        };
        match m {
            Message::TakeUp(world, origin, rows, virus) => {
                let history = History::reader(&self.records.history)?;
                record.take_up(*world, origin, rows, &history, *virus)?;
                jobs::release_memory();
                moved(*world, rows.head);
                if let Some(tick) = record.newest_copy(*world)? {
                    copied(*world, tick);
                }
            }
            Message::Rows(world, rows) => {
                if record.head(*world)?.is_none_or(|head| head < rows.after) {
                    return Ok(false);
                }
                record.append(*world, rows)?;
                moved(*world, rows.head);
            }
            Message::Bodies(world, copy, done) => {
                record.store(*world, copy)?;
                copied(*world, copy.tick);
                if let Some(done) = done {
                    let _ = done.send(());
                }
                if self.thin {
                    // Nothing of the record is lost when that does not work.
                    if let Err(e) = self.thin_out(*world) {
                        eprintln!("[world-server] older copies of world {world} stay in the history: {e:#}");
                    }
                }
            }
            Message::GoOn(world, copy) => {
                let head = record.head(*world)?.with_context(|| format!("no record of world {world}"))?;
                if head < copy.tick {
                    record.skip_to(*world, copy.tick, &History::reader(&self.records.history)?)?;
                }
                record.store(*world, copy)?;
                // The next look at who is awake is compared with this copy: the older one is in the hole.
                let mut awake: Vec<u64> = copy.awake.iter().map(|o| o.id).collect();
                awake.sort_unstable();
                record.awake.insert(*world, (copy.tick, awake));
                moved(*world, copy.tick);
                copied(*world, copy.tick);
                let _ = self.back.send(Message::Mend);
            }
            Message::Fill(world, hole, rows) => record.fill(*world, *hole, rows.as_ref())?,
            Message::Mend => {
                let writer = self.clone();
                std::thread::spawn(move || {
                    jobs::give_way();
                    let _turn = writer.mending.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(e) = writer.mend() {
                        // A stop is no fault: the next start goes on where this one ended.
                        if writer.stop.check().is_ok() {
                            eprintln!("[world-server] the family record stays incomplete: {e:#}");
                        }
                    }
                });
            }
            Message::End(_) => {}
        }
        Ok(true)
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
                let _ = self.back.send(Message::Fill(world, hole, rows));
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
    pub(crate) history: PathBuf,
    shared: Arc<Shared>,
    /// Tick, living and dormant descendants by world and organism.
    counts: Mutex<BTreeMap<(u32, u64), (u64, u64, u64)>>,
    pub(crate) shares: Mutex<series::Shares>,
    pub(crate) sinces: Mutex<series::Sinces>,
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

    /// Whether it cannot be written just now, or this world still lacks ticks from such a time.
    pub fn is_offline(&self, world: u32) -> bool {
        self.shared.lock().is_stuck(world)
    }

    /// Opens the record for reading once it has everything up to `tick`. What is written later does not
    /// show, so that an answer made from several reads fits together. Blocking.
    pub fn reader(&self, world: u32, tick: u64) -> Result<Reader> {
        let end = Instant::now() + WAIT;
        let mut state = self.shared.lock();
        while state.heads.get(&world).is_none_or(|&h| h < tick) {
            ensure!(!state.is_stuck(world), "it cannot be written just now");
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
        drop(state);
        let reader = Reader::open(&self.path)?;
        reader.db.execute_batch("BEGIN")?;
        Ok(reader)
    }

    /// Worlds with their newest copy on record, when it is another one than in `seen`. Blocking: waits
    /// up to `most` for one.
    pub(crate) fn new_copies(&self, seen: &BTreeMap<u32, u64>, most: Duration) -> Vec<(u32, u64)> {
        let new = |state: &State| -> Vec<(u32, u64)> {
            let copies = state.copies.iter().map(|(&world, &tick)| (world, tick));
            copies.filter(|(world, tick)| seen.get(world) != Some(tick)).collect()
        };
        let end = Instant::now() + most;
        let mut state = self.shared.lock();
        loop {
            let (found, left) = (new(&state), end.saturating_duration_since(Instant::now()));
            if !found.is_empty() || left.is_zero() {
                return found;
            }
            state = match self.shared.changed.wait_timeout(state, left) {
                Ok((state, _)) => state,
                Err(e) => e.into_inner().0,
            };
        }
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
            "genome_hash": reader.genes_from(world, id)?.at_birth(birth.genes),
            "birth_genes": reader.genes_from(world, id)?.name(),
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
                "genome_hash": reader.genes_from(world, b.id)?.at_birth(b.genes),
                "birth_genes": reader.genes_from(world, b.id)?.name(),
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
            // As they were in this copy.
            "genome_hash": hex(reader.genes_in_copy(world, at, id)?.unwrap_or(birth.genes)),
            "birth_genes": reader.genes_from(world, id)?.name(),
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

pub(crate) enum Whereabouts<'a> {
    Awake(&'a Organism),
    /// Its place and the tick since when.
    Dormant(u64, u64),
    Gone,
}

pub(crate) fn whereabouts(w: &World, id: u64) -> Whereabouts<'_> {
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
    pub(crate) db: Connection,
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

    pub(crate) fn birth(&self, world: u32, id: u64) -> Result<Option<Birth>> {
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

    /// What the genes in the row of a birth are.
    pub(crate) fn genes_from(&self, world: u32, id: u64) -> Result<Genes> {
        let changed = self
            .db
            .prepare_cached("SELECT changed FROM first_genes WHERE world=?1 AND id=?2")?
            .query_row(params![world, id as i64], |r| r.get(0));
        Ok(match changed.optional()? {
            None => Genes::AtBirth,
            Some(false) => Genes::OfFirstCopy,
            Some(true) => Genes::Changed,
        })
    }

    /// The genes a body had in the copy stored at `tick`, when a virus had changed them by then.
    fn genes_in_copy(&self, world: u32, tick: u64, id: u64) -> Result<Option<u64>> {
        let genes = self
            .db
            .prepare_cached("SELECT genes FROM copy_genes WHERE world=?1 AND tick=?2 AND id=?3")?
            .query_row(params![world, tick, id as i64], |r| r.get::<_, i64>(0));
        Ok(genes.optional()?.map(|g| g as u64))
    }

    /// Tick, cause and place of a death.
    pub(crate) fn death(&self, world: u32, id: u64) -> Result<Option<(u64, &'static str, u64)>> {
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

    /// Swim tests of a world up to tick `now`, newest first, as they were stored.
    pub fn tests(&self, world: u32, now: u64) -> Result<Vec<Value>> {
        let mut s = self
            .db
            .prepare("SELECT score FROM tests WHERE world=?1 AND tick<=?2 ORDER BY tick DESC")?;
        let mut rows = s.query(params![world, now.min(ID_MAX)])?;
        let mut tests = vec![];
        while let Some(r) = rows.next()? {
            tests.push(serde_json::from_str(r.get_ref(0)?.as_str()?)?);
        }
        Ok(tests)
    }

    /// Ids of everybody awake and of everybody dormant in the copy stored at `tick`, rising.
    pub(crate) fn in_copy(&self, world: u32, tick: u64) -> Result<(Vec<u64>, Vec<u64>)> {
        let list = |sql: &str| -> Result<Vec<u64>> {
            let mut s = self.db.prepare_cached(sql)?;
            let ids = s.query_map(params![world, tick], |r| Ok(r.get::<_, i64>(0)? as u64))?;
            Ok(ids.collect::<rusqlite::Result<_>>()?)
        };
        Ok((
            list("SELECT id FROM bodies WHERE world=?1 AND tick=?2 ORDER BY id")?,
            list("SELECT id FROM dormant WHERE world=?1 AND since<=?2 AND last_copy>=?2 ORDER BY id")?,
        ))
    }

    /// Calls `each` with every birth in the ticks after `from` up to `to` and with its parents, in the
    /// order of the ids.
    pub(crate) fn births_between(
        &self,
        world: u32,
        (from, to): (u64, u64),
        each: &mut dyn FnMut(u64, [Option<u64>; 2]),
    ) -> Result<()> {
        let (first, end) = (self.first_id_after(world, from)?, self.first_id_after(world, to)?);
        let mut s = self.db.prepare_cached(
            "SELECT id,first_parent,second_parent FROM births WHERE world=?1 AND id>=?2 AND id<?3 ORDER BY id",
        )?;
        let mut rows = s.query(params![world, first as i64, end as i64])?;
        while let Some(r) = rows.next()? {
            let parent = |k: usize| Ok::<_, rusqlite::Error>(r.get::<_, Option<i64>>(k)?.map(|id| id as u64));
            each(r.get::<_, i64>(0)? as u64, [parent(1)?, parent(2)?]);
        }
        Ok(())
    }

    /// Everybody who died in the ticks after `from` up to `to`.
    pub(crate) fn deaths_between(&self, world: u32, (from, to): (u64, u64)) -> Result<Vec<u64>> {
        let mut s = self
            .db
            .prepare_cached("SELECT id FROM deaths WHERE world=?1 AND tick>?2 AND tick<=?3")?;
        let ids = s.query_map(params![world, from, to], |r| Ok(r.get::<_, i64>(0)? as u64))?;
        Ok(ids.collect::<rusqlite::Result<_>>()?)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::Trace;

    /// What a writer does that could not write for so long that its memory was full.
    #[test]
    fn rows_that_found_no_room_are_computed_again() {
        const END: u64 = 3300;
        let dir = std::env::temp_dir().join(format!("gns-record-room-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let make = |name: &str, room: bool| {
            let path = dir.join(format!("{name}.sqlite"));
            let mut db = History::open(&path).unwrap();
            let mut w = World::new(812).unwrap();
            db.create(0, "canonical", &w).unwrap();
            let (back, messages) = mpsc::channel();
            let shared = Arc::new(Shared::default());
            let records = Arc::new(Records {
                path: path_of(&path),
                history: path.clone(),
                shared: shared.clone(),
                counts: Mutex::default(),
                shares: Mutex::default(),
                sinces: Mutex::default(),
            });
            let writer = Writer { records, back, thin: false, stop: Stop::default(), mending: Arc::default() };
            let (tick, digest) = db.start(0).unwrap();
            let origin = Arc::new(Origin::new(0, w.seed, &digest, tick, UNIX_EPOCH));
            let mut waiting = Waiting::default();
            waiting.add(Message::TakeUp(0, origin, Rows::from(&w), false));
            while w.tick < END {
                let (mut rows, mut trace) = (Rows::after(&w), vec![]);
                while trace.is_empty() || (w.tick < END && w.tick % 64 != 0) {
                    w.step().unwrap();
                    trace.push(Trace::observe(&w));
                    rows.observe(&w);
                }
                let copy = w.tick % 256 == 0;
                db.commit(0, &mut w, &trace, copy).unwrap();
                waiting.add(Message::Rows(0, rows));
                if copy {
                    waiting.add(Message::Bodies(0, Bodies::of(&w), None));
                }
                if w.tick == 2944 && !room {
                    // Another world with so many births that nothing more has room.
                    let mut many = Rows::after(&w);
                    many.births = vec![Birth { id: 1, first: 0, second: 0, tick: 1, generation: 0, genes: 0 }; WAITING_BYTES / 32];
                    waiting.add(Message::Rows(1, many));
                    waiting.shed();
                    assert_eq!((waiting.messages.len(), waiting.behind.len()), (1, 2));
                }
            }
            let mut record = Record::open(&writer.records.path, &db, true).unwrap();
            for m in &waiting.messages {
                assert!(writer.write(&mut record, m).unwrap());
            }
            assert_eq!(shared.lock().heads[&0], END);
            std::thread::scope(|threads| {
                let mending = threads.spawn(|| writer.mend().unwrap());
                while !mending.is_finished() {
                    match messages.recv_timeout(Duration::from_millis(50)) {
                        Ok(Message::Mend) | Err(_) => (),
                        Ok(m) => assert!(writer.write(&mut record, &m).unwrap()),
                    }
                }
            });
            for m in messages.try_iter() {
                assert!(writer.write(&mut record, &m).unwrap());
            }
            let rows = |sql: &str| -> Vec<String> {
                let mut s = record.db.prepare(sql).unwrap();
                let n = s.column_count();
                let rows = s.query_map([], |r| Ok((0..n).map(|k| format!("{:?}|", r.get_ref(k).unwrap())).collect()));
                rows.unwrap().map(Result::unwrap).collect()
            };
            let tables = ["births", "deaths", "copies", "bodies", "dormant", "woke", "series", "events", "first_genes"];
            let mut all: Vec<(&str, Vec<String>)> =
                tables.map(|t| (t, rows(&format!("SELECT * FROM {t} ORDER BY 1,2,3")))).to_vec();
            all.push(("world", rows("SELECT head,deaths_from,hole_from,hole_to,births,births_two,founders FROM world")));
            all
        };
        let (whole, again) = (make("whole", true), make("again", false));
        for ((table, a), (_, b)) in whole.iter().zip(&again) {
            assert!(a == b, "{table}: {} and {} rows", a.len(), b.len());
        }
        assert!(whole[0].1.len() > 50 && whole[1].1.len() > 5, "{} {}", whole[0].1.len(), whole[1].1.len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
