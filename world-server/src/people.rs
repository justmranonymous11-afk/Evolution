//! The people log: where somebody looked, what they saw in a blind watch, what they kept and wrote.
//!
//! It has its own file, `people.sqlite`, and outlasts the worlds it is about. Entries are only added.
//! Each holds the hash of the one before, so a changed or missing entry shows. Words lie apart and
//! only their hash is in the chain: they can be hidden or deleted and the chain still holds.
//!
//! Nothing here tells who somebody is. The server gets a random key that a browser made and stores
//! only the hash of it; names, addresses and network numbers are neither stored nor printed.
use crate::{
    history,
    jobs::Stop,
    record::{self, body_of, utc, whereabouts, Origin, Records, Whereabouts, ENGINE_COMMIT},
    refusal::{Refusal, Why},
    views::{View, CELLS},
    watch::{self, Track, Watched, Way},
};
use anyhow::{ensure, Context, Result};
use rusqlite::{
    params, params_from_iter, types::Value as Cell, Connection, OpenFlags, OptionalExtension, Row,
    Transaction, TransactionBehavior,
};
use serde_json::{json, Map, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    hash::{BuildHasher, Hasher},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant, SystemTime},
};

/// Header with the key that a browser made for itself: 64 hex digits.
pub const KEY_HEADER: &str = "x-genesis-key";
/// What one browser may add in one UTC day.
const WATCHES_A_DAY: u64 = 40;
const SPECIMENS_A_DAY: u64 = 20;
const NOTES_A_DAY: u64 = 20;
/// Entries that all browsers together may add in a minute.
const WRITES_A_MINUTE: usize = 60;
const MINUTE: Duration = Duration::from_secs(60);
/// Most characters of a name or signature, and of a text.
const NAME_MAX: usize = 40;
const TEXT_MAX: usize = 280;
/// A watch without an answer counts as not finished after this time, and its way is forgotten.
const WATCH_OPEN: Duration = Duration::from_secs(30 * 60);
/// How long the visits of all places are given again.
const LOOKS_KEPT: Duration = Duration::from_secs(10);
const CHECK_KEPT: Duration = Duration::from_secs(60);
const FORMAT: i64 = 1;
/// The hash before the first entry is that of this text.
const FIRST: &str = "genesis log 1";
pub const ANSWERS: [&str; 6] = [
    "moved_by_itself",
    "water_carried_it",
    "did_not_move",
    "could_not_tell",
    "died",
    "not_finished",
];
const KINDS: [&str; 10] = [
    "look", "watch", "specimen", "note", "prediction", "outcome", "plan", "result", "test", "correction",
];

const TABLES: &str = "
 CREATE TABLE IF NOT EXISTS about(began_utc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS entry(seq INTEGER PRIMARY KEY,utc TEXT NOT NULL,kind TEXT NOT NULL,world_key TEXT,tick INTEGER,cell INTEGER,organism INTEGER,body TEXT NOT NULL,text_hash BLOB,author BLOB,prev BLOB NOT NULL,hash BLOB NOT NULL);
 CREATE TRIGGER IF NOT EXISTS entry_is_not_changed BEFORE UPDATE ON entry BEGIN SELECT RAISE(ABORT,'an entry is never changed'); END;
 CREATE TRIGGER IF NOT EXISTS entry_is_not_removed BEFORE DELETE ON entry BEGIN SELECT RAISE(ABORT,'an entry is never removed'); END;
 CREATE INDEX IF NOT EXISTS entry_author ON entry(author,kind,utc);
 CREATE INDEX IF NOT EXISTS entry_kind ON entry(kind,seq);
 CREATE INDEX IF NOT EXISTS entry_place ON entry(world_key,cell,utc) WHERE kind='look';
 CREATE INDEX IF NOT EXISTS entry_words ON entry(text_hash) WHERE text_hash IS NOT NULL;
 CREATE INDEX IF NOT EXISTS entry_no_look ON entry(seq) WHERE kind<>'look';
 CREATE UNIQUE INDEX IF NOT EXISTS entry_answer ON entry(json_extract(body,'$.opened_seq')) WHERE kind='watch' AND json_extract(body,'$.stage')='answered';
 CREATE TABLE IF NOT EXISTS words(hash BLOB PRIMARY KEY,salt BLOB,value TEXT,state TEXT NOT NULL) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS specimen(number INTEGER PRIMARY KEY,seq INTEGER NOT NULL UNIQUE,world_key TEXT NOT NULL,organism INTEGER NOT NULL,birth_tick INTEGER NOT NULL,digest BLOB NOT NULL,data TEXT NOT NULL,UNIQUE(world_key,organism));
 CREATE TABLE IF NOT EXISTS standing(number INTEGER PRIMARY KEY,state TEXT NOT NULL,living INTEGER NOT NULL,dormant INTEGER NOT NULL,at_tick INTEGER NOT NULL,line_ended INTEGER NOT NULL);
 CREATE TABLE IF NOT EXISTS track(seq INTEGER PRIMARY KEY,data BLOB NOT NULL);
 CREATE TABLE IF NOT EXISTS seen(mark BLOB PRIMARY KEY) WITHOUT ROWID;
";

/// The file of the log that belongs to a database.
pub fn path_of(history: &Path) -> PathBuf {
    history.with_file_name("people.sqlite")
}

// ------------------------------------------------------------------ the form that is hashed

/// JSON with sorted keys and no spaces: the only form that is ever hashed.
fn canonical(value: &Value) -> String {
    value.to_string()
}

/// The same value with whole numbers written without a point, as browsers write them, so that a
/// digest can be computed again from the numbers in any language.
fn plain(value: Value) -> Value {
    match value {
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() && f.fract() == 0.0 && f.abs() < 1e15 => json!(f as i64),
            _ => Value::Number(n),
        },
        Value::Array(list) => list.into_iter().map(plain).collect(),
        Value::Object(map) => map.into_iter().map(|(k, v)| (k, plain(v))).collect::<Map<_, _>>().into(),
        other => other,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A row of the table as it is stored.
struct Entry {
    seq: u64,
    utc: String,
    kind: String,
    world_key: Option<String>,
    tick: Option<u64>,
    cell: Option<u64>,
    organism: Option<u64>,
    body: String,
    text_hash: Option<Vec<u8>>,
    author: Option<Vec<u8>>,
    prev: Vec<u8>,
    hash: Vec<u8>,
}

impl Entry {
    const COLUMNS: &str = "e.seq,e.utc,e.kind,e.world_key,e.tick,e.cell,e.organism,e.body,e.text_hash,e.author,e.prev,e.hash";

    fn read(r: &Row) -> rusqlite::Result<Self> {
        Ok(Self {
            seq: r.get(0)?,
            utc: r.get(1)?,
            kind: r.get(2)?,
            world_key: r.get(3)?,
            tick: r.get(4)?,
            cell: r.get(5)?,
            organism: r.get(6)?,
            body: r.get(7)?,
            text_hash: r.get(8)?,
            author: r.get(9)?,
            prev: r.get(10)?,
            hash: r.get(11)?,
        })
    }

    /// The hash of this row: of the one before and all columns but itself.
    fn hashed(&self) -> [u8; 32] {
        let row = json!({
            "seq": self.seq,
            "utc": self.utc,
            "kind": self.kind,
            "world_key": self.world_key,
            "tick": self.tick,
            "cell": self.cell,
            "organism": self.organism,
            "body": self.body,
            "text_hash": self.text_hash.as_deref().map(hex),
            "author": self.author.as_deref().map(hex),
            "prev": hex(&self.prev)
        });
        let mut hash = blake3::Hasher::new();
        hash.update(&self.prev).update(canonical(&row).as_bytes());
        hash.finalize().into()
    }
}

// ------------------------------------------------------------------ people and their words

/// The hash of the key of a browser. Nothing gives it out: it would tie together what one wrote.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Author([u8; 32]);

impl Author {
    pub fn of(key: &str) -> Result<Self, Refusal> {
        let digit = |k: usize| key.as_bytes().get(k).and_then(|&b| (b as char).to_digit(16));
        let byte = |k: usize| Some((digit(2 * k)? << 4 | digit(2 * k + 1)?) as u8);
        let bytes: Option<Vec<u8>> = (0..32).map(byte).collect();
        let bytes = bytes.filter(|_| key.len() == 64);
        let bytes = bytes.ok_or_else(|| Refusal::parameter("X-Genesis-Key", "it has 64 hex digits"))?;
        Ok(Self(blake3::hash(&bytes).into()))
    }

    fn wrote(this: Option<&Self>, author: Option<&[u8]>) -> bool {
        this.is_some_and(|a| author == Some(&a.0[..]))
    }
}

/// What somebody wrote, as it is hashed and stored.
pub struct Words {
    value: String,
    salt: [u8; 16],
}

impl Words {
    /// `None` when everything is empty.
    pub fn new(name: &str, text: &str, signed: &str) -> Result<Option<Self>, Refusal> {
        let part = |key: &str, text: &str, most: usize| {
            if text.chars().count() > most {
                return Err(Refusal::parameter(key, format!("it has more than {most} characters")));
            }
            // Signs that break lines or turn the direction of writing could make it look like
            // something else than the words of a person.
            let odd = |c: char| c.is_control() || matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
            let clean: String = text.chars().map(|c| if odd(c) { ' ' } else { c }).collect();
            let clean = clean.trim();
            Ok((!clean.is_empty()).then(|| clean.to_string()))
        };
        let (name, text, signed) = (
            part("name", name, NAME_MAX)?,
            part("text", text, TEXT_MAX)?,
            part("signed", signed, NAME_MAX)?,
        );
        let any = name.is_some() || text.is_some() || signed.is_some();
        Ok(any.then(|| Self {
            value: canonical(&json!({"name": name, "signed": signed, "text": text})),
            salt: salt(),
        }))
    }

    fn hash(salt: &[u8], value: &str) -> [u8; 32] {
        blake3::Hasher::new().update(salt).update(value.as_bytes()).finalize().into()
    }

    /// What a reader gets to see of them.
    fn seen(state: Option<&str>, value: Option<&str>, mine: bool) -> Value {
        let may = matches!(state, Some("shown")) || (mine && state == Some("waiting"));
        let value: Option<Value> = value.filter(|_| may).and_then(|v| serde_json::from_str(v).ok());
        let mut out = value.unwrap_or_else(|| json!({"name": null, "text": null, "signed": null}));
        out["state"] = state.unwrap_or("none").into();
        out
    }
}

/// 16 bytes that nobody can guess. The hasher of the standard library takes its key from the random
/// source of the system.
fn salt() -> [u8; 16] {
    let mut hash = blake3::Hasher::new();
    let state = std::collections::hash_map::RandomState::new();
    for n in 0..4u64 {
        let mut one = state.build_hasher();
        one.write_u64(n);
        hash.update(&one.finish().to_le_bytes());
    }
    let since = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    hash.update(&since.map_or(0, |d| d.as_nanos()).to_le_bytes());
    let mut out = [0; 16];
    out.copy_from_slice(&hash.finalize().as_bytes()[..16]);
    out
}

// ------------------------------------------------------------------ adding

/// What an entry is made from.
struct New<'a> {
    kind: &'static str,
    world_key: &'a str,
    tick: u64,
    cell: Option<u64>,
    organism: Option<u64>,
    body: Value,
    words: Option<&'a Words>,
    author: Option<&'a Author>,
}

/// One transaction of the log: either all of it is stored or nothing.
struct Page<'a> {
    tx: &'a Transaction<'a>,
    now: String,
    /// Entries that people may still add in this minute.
    room: usize,
    added: usize,
}

impl Page<'_> {
    fn day(&self) -> &str {
        &self.now[..10]
    }

    fn last(&self) -> Result<(u64, Vec<u8>)> {
        let last = "SELECT seq,hash FROM entry ORDER BY seq DESC LIMIT 1";
        let last = self.tx.query_row(last, [], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
        Ok(last.unwrap_or_else(|| (0, blake3::hash(FIRST.as_bytes()).as_bytes().to_vec())))
    }

    /// Adds an entry and says its number.
    fn add(&mut self, new: New) -> Result<Result<u64, Refusal>> {
        if new.author.is_some() {
            if self.added >= self.room {
                return Ok(Err(Why::log_busy.into()));
            }
            self.added += 1;
        }
        let (last, prev) = self.last()?;
        let text_hash = new.words.map(|w| Words::hash(&w.salt, &w.value).to_vec());
        let mut e = Entry {
            seq: last + 1,
            utc: self.now.clone(),
            kind: new.kind.into(),
            world_key: Some(new.world_key.into()),
            tick: Some(new.tick),
            cell: new.cell,
            organism: new.organism,
            body: canonical(&plain(new.body)),
            text_hash,
            author: new.author.map(|a| a.0.to_vec()),
            prev,
            hash: vec![],
        };
        e.hash = e.hashed().to_vec();
        if let (Some(words), Some(hash)) = (new.words, &e.text_hash) {
            self.tx.execute(
                "INSERT INTO words VALUES(?1,?2,?3,'waiting')",
                params![hash, words.salt, words.value],
            )?;
        }
        self.tx.execute(
            "INSERT INTO entry VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
            params![
                e.seq, e.utc, e.kind, e.world_key, e.tick, e.cell, e.organism, e.body, e.text_hash, e.author,
                e.prev, e.hash
            ],
        )?;
        Ok(Ok(e.seq))
    }

    /// Refuses when this browser has reached its limit for today.
    fn within(&self, why: Why, kind: &str, opened: bool, author: &Author, limit: u64) -> Result<Result<(), Refusal>> {
        let mut sql = "SELECT COUNT(*) FROM entry WHERE author=?1 AND kind=?2 AND utc>=?3".to_string();
        if opened {
            sql += " AND json_extract(body,'$.stage')='opened'";
        }
        let today: u64 = self.tx.query_row(&sql, params![author.0, kind, self.day()], |r| r.get(0))?;
        Ok(match today >= limit {
            true => Err(Refusal::new(why).with("limit", limit)),
            false => Ok(()),
        })
    }
}

/// The world that somebody writes about, as they see it.
pub struct Here<'a> {
    pub world: u32,
    pub origin: &'a Origin,
    pub now: &'a View,
    /// Whether it goes on.
    pub runs: bool,
    /// A prepared world, which has no record.
    pub prepared: bool,
}

/// An answer and whether something new was stored for it.
pub type Reply = Result<Result<(bool, Value), Refusal>>;

/// Hands on a refusal that lies inside a possible fault.
macro_rules! told {
    ($answer:expr) => {
        match $answer {
            Ok(value) => value,
            Err(refusal) => return Ok(Err(refusal.into())),
        }
    };
}

struct Writer {
    db: Option<Connection>,
    /// When people added the entries of the last minute.
    recent: VecDeque<Instant>,
}

type Kept<T> = Option<(Instant, T)>;

pub struct People {
    path: PathBuf,
    log: Mutex<Writer>,
    offline: AtomicBool,
    pub watched: Watched,
    /// Ways of the watches opened in the last half hour, by the number of their entry.
    tracks: Mutex<BTreeMap<u64, (Instant, Arc<Track>)>>,
    looks: Mutex<BTreeMap<String, (Instant, Value)>>,
    checked: Mutex<Kept<Value>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // What these hold is whole after every single step.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl People {
    /// Opens the log, or makes an empty one. When that fails the server runs without it and says so.
    pub fn open(path: &Path) -> Self {
        let db = Self::connect(path);
        if let Err(e) = &db {
            eprintln!("[world-server] the people log is offline: {}: {e:#}", path.display());
        }
        Self {
            path: path.into(),
            offline: AtomicBool::new(db.is_err()),
            log: Mutex::new(Writer {
                db: db.ok(),
                recent: VecDeque::new(),
            }),
            watched: Watched::default(),
            tracks: Mutex::default(),
            looks: Mutex::default(),
            checked: Mutex::default(),
        }
    }

    fn connect(path: &Path) -> Result<Connection> {
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(5))?;
        // An answer that says "stored" must be true after a power cut too, and deleted words must be
        // gone from the file.
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; PRAGMA cache_size=-1024;",
        )?;
        let format: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        ensure!(format <= FORMAT, "it was written by a newer server");
        db.execute_batch(TABLES)?;
        db.execute(
            "INSERT INTO about SELECT ?1 WHERE NOT EXISTS (SELECT 1 FROM about)",
            [utc(SystemTime::now())],
        )?;
        db.execute_batch(&format!("PRAGMA user_version={FORMAT}"))?;
        Ok(db)
    }

    pub fn is_offline(&self) -> bool {
        self.offline.load(Ordering::Acquire)
    }

    fn reader(&self) -> Result<Connection> {
        let db = Connection::open_with_flags(&self.path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.busy_timeout(Duration::from_secs(5))?;
        Ok(db)
    }

    /// Runs one transaction. A refusal takes back everything it did.
    fn write<T>(&self, f: impl FnOnce(&mut Page) -> Result<Result<T, Refusal>>) -> Result<Result<T, Refusal>> {
        let mut writer = lock(&self.log);
        let result = Self::write_on(&mut writer, f);
        self.offline.store(result.is_err(), Ordering::Release);
        result
    }

    fn write_on<T>(
        writer: &mut Writer,
        f: impl FnOnce(&mut Page) -> Result<Result<T, Refusal>>,
    ) -> Result<Result<T, Refusal>> {
        let Writer { db, recent } = writer;
        let db = db.as_mut().context("it could not be opened")?;
        while recent.front().is_some_and(|t| t.elapsed() >= MINUTE) {
            recent.pop_front();
        }
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut page = Page {
            tx: &tx,
            now: utc(SystemTime::now()),
            room: WRITES_A_MINUTE.saturating_sub(recent.len()),
            added: 0,
        };
        let result = f(&mut page)?;
        let added = page.added;
        if result.is_ok() {
            tx.commit()?;
            recent.extend(std::iter::repeat_n(Instant::now(), added));
        }
        Ok(result)
    }

    // -------------------------------------------------------------- looks

    /// `POST /api/looks`: somebody looked at a place. `visit`: 16 random hex digits of one page load.
    pub fn look(&self, here: &Here, author: &Author, visit: &str, cell: u64) -> Reply {
        if visit.len() != 16 || !visit.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Err(Refusal::parameter("visit", "it has 16 hex digits")));
        }
        told!(place(cell));
        if here.prepared {
            return Ok(Err(Why::not_recorded.into()));
        }
        let key = &here.origin.key;
        // The visit itself is not stored, so that two looks of one visit are not tied together.
        let mark = blake3::hash(format!("{visit}|{key}|{cell}").as_bytes());
        self.write(|page| {
            let new = page.tx.execute("INSERT OR IGNORE INTO seen VALUES(?1)", [mark.as_bytes()])? == 1;
            if new {
                told!(page.add(New {
                    kind: "look",
                    world_key: key,
                    tick: here.now.tick,
                    cell: Some(cell),
                    organism: None,
                    body: json!({}),
                    words: None,
                    author: Some(author),
                })?);
            }
            let visits: u64 = page.tx.query_row(
                "SELECT COUNT(*) FROM entry WHERE kind='look' AND world_key=?1 AND cell=?2",
                params![key, cell],
                |r| r.get(0),
            )?;
            Ok(Ok((new, json!({"world_key": key, "cell": cell, "stored": new, "visits": visits}))))
        })
    }

    /// `GET /api/looks/{world}`: the visits of every place.
    pub fn looks(&self, here: &Here) -> record::Reply {
        let mut kept = lock(&self.looks);
        kept.retain(|_, (at, _)| at.elapsed() < LOOKS_KEPT);
        let key = &here.origin.key;
        if !kept.contains_key(key) {
            let db = self.reader()?;
            let mut visits = vec![0u64; CELLS];
            let mut s = db.prepare("SELECT cell,COUNT(*) FROM entry WHERE kind='look' AND world_key=?1 GROUP BY cell")?;
            let mut rows = s.query([key])?;
            while let Some(r) = rows.next()? {
                if let Some(v) = visits.get_mut(r.get::<_, usize>(0)?) {
                    *v = r.get(1)?;
                }
            }
            let answer = json!({"log_began_utc": began(&db)?, "visits": visits});
            kept.insert(key.clone(), (Instant::now(), answer));
        }
        Ok(Ok(about(here, kept[key].1.clone())))
    }

    /// `GET /api/looks/{world}/{cell}`
    pub fn place_looks(&self, here: &Here, cell: u64) -> record::Reply {
        told!(place(cell));
        let db = self.reader()?;
        let (visits, last): (u64, Option<String>) = db.query_row(
            "SELECT COUNT(*),MAX(utc) FROM entry WHERE kind='look' AND world_key=?1 AND cell=?2",
            params![here.origin.key, cell],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let answer = json!({"log_began_utc": began(&db)?, "cell": cell, "visits": visits, "last_utc": last});
        Ok(Ok(about(here, answer)))
    }

    // -------------------------------------------------------------- watches

    /// `POST /api/watches`: draws a body and follows it.
    pub fn open_watch(&self, here: &Here, author: &Author, cell: Option<u64>) -> Reply {
        if let Some(cell) = cell {
            told!(place(cell));
        }
        if !here.runs {
            return Ok(Err(Why::world_paused.into()));
        }
        let now = here.now;
        let awake = now.life.organisms.iter();
        let mut candidates: Vec<(u64, usize)> = awake
            .enumerate()
            .filter(|(_, o)| cell.is_none_or(|c| o.cell as u64 == c))
            .map(|(k, o)| (o.id, k))
            .collect();
        if candidates.is_empty() {
            return Ok(Err(Refusal::new(Why::nobody_awake).with("tick", now.tick)));
        }
        candidates.sort_unstable();
        // Held until the new way is in it, so that there are never more than `MOST`.
        let mut tracks = lock(&self.tracks);
        tracks.retain(|_, (opened, _)| opened.elapsed() < WATCH_OPEN);
        if tracks.values().filter(|(_, t)| !t.is_over()).count() >= watch::MOST {
            return Ok(Err(Refusal::new(Why::try_again).with("seconds", 10)));
        }
        let mut chosen = 0;
        let opened = self.write(|page| {
            told!(page.within(Why::limit_watches, "watch", true, author, WATCHES_A_DAY)?);
            let seq = page.last()?.0 + 1;
            let (value, index) = watch::draw(seq, now.tick, candidates.len());
            chosen = candidates[index].1;
            let body = &now.life.organisms[chosen];
            let number: u64 = page.tx.query_row(
                "SELECT 1+COUNT(*) FROM entry WHERE kind='watch' AND json_extract(body,'$.stage')='opened'",
                [],
                |r| r.get(0),
            )?;
            told!(page.add(New {
                kind: "watch",
                world_key: &here.origin.key,
                tick: now.tick,
                cell: Some(body.cell as u64),
                organism: Some(body.id),
                body: json!({
                    "number": number, "stage": "opened", "opened_seq": null, "answer": null, "from_tick": null, "to_tick": null,
                    "own_mm": null, "water_mm": null, "rose_mm": null, "disagree": false, "track": null,
                    "candidates": candidates.len(), "drawn_in_cell": cell
                }),
                words: None,
                author: Some(author),
            })?);
            Ok(Ok((
                seq,
                json!({
                    "seq": seq,
                    "number": number,
                    "world": here.world,
                    "world_key": here.origin.key,
                    "organism": body.id,
                    "cell": body.cell,
                    "watch_ticks": watch::TICKS,
                    "begin_by_tick": now.tick + watch::BEGIN,
                    "draw": {
                        "seq": seq, "tick": now.tick, "value": format!("{value:016x}"), "candidates": candidates.len(),
                        "index": index, "cell": cell
                    }
                }),
            )))
        })?;
        let (seq, answer) = told!(opened);
        let track = Arc::new(Track::new(here.world, now, &now.life.organisms[chosen]));
        self.watched.follow(track.clone());
        tracks.insert(seq, (Instant::now(), track));
        Ok(Ok((true, answer)))
    }

    /// `POST /api/watch/{seq}/answer`. `find` gives the world with a key while it runs here.
    pub fn answer_watch<'a>(
        &self,
        author: &Author,
        seq: u64,
        ask: &Answer,
        records: &Records,
        find: impl Fn(&str) -> Option<(u32, &'a View)>,
    ) -> Reply {
        let opened = one(&self.reader()?, seq)?.filter(|e| e.kind == "watch");
        let opened = opened.map(|e| (serde_json::from_str::<Value>(&e.body).unwrap_or_default(), e));
        let Some((body, opened)) = opened.filter(|(body, _)| body["stage"] == "opened") else {
            return Ok(Err(no_such_entry(seq)));
        };
        if !Author::wrote(Some(author), opened.author.as_deref()) {
            return Ok(Err(Why::not_your_watch.into()));
        }
        let key = opened.world_key.unwrap_or_default();
        let (began, organism) = (opened.tick.unwrap_or(0), opened.organism.unwrap_or(0));
        let world = find(&key);
        let (from, to) = told!(ask.ticks(began, world.map(|w| w.1.tick)));
        let track = lock(&self.tracks).get(&seq).map(|t| t.1.clone());
        let mut end = to;
        if ask.answer == "died" {
            let death = match world {
                Some((id, now)) => records.reader(id, now.tick)?.death(id, organism)?.map(|d| d.0),
                None => None,
            };
            if !death.is_some_and(|t| from < t && t <= from + watch::TICKS) {
                return Ok(Err(Refusal::parameter("answer", "the record does not say that it died then")));
            }
            end = to.min(track.as_ref().map_or(to, |t| t.seen_until()));
        }
        let way = track.filter(|_| ask.answer != "not_finished").and_then(|t| t.measured(from, end));
        let own = way.as_ref().map(Way::own_mm);
        // One millimetre is the border between what the person says and what the instrument says.
        let disagree = own.is_some_and(|own| match ask.answer.as_str() {
            "moved_by_itself" => own < 1.0,
            "water_carried_it" | "did_not_move" => own >= 1.0,
            _ => false,
        });
        self.write(|page| {
            if one_answer(page.tx, seq)? {
                return Ok(Err(Why::already_answered.into()));
            }
            let stored = way.as_ref().map(Way::bytes);
            let added = told!(page.add(New {
                kind: "watch",
                world_key: &key,
                tick: to,
                cell: opened.cell,
                organism: Some(organism),
                body: json!({
                    "number": body["number"], "stage": "answered", "opened_seq": seq, "answer": ask.answer,
                    "from_tick": from, "to_tick": to, "own_mm": own, "water_mm": way.as_ref().map(Way::water_mm),
                    "rose_mm": way.as_ref().map(Way::rose_mm), "disagree": disagree,
                    "track": stored.as_ref().map(|b| blake3::hash(b).to_hex().to_string())
                }),
                words: ask.words.as_ref(),
                author: Some(author),
            })?);
            if let Some(bytes) = stored {
                page.tx.execute("INSERT INTO track VALUES(?1,?2)", params![seq, bytes])?;
            }
            Ok(Ok((
                true,
                json!({
                    "seq": added,
                    "opened_seq": seq,
                    "number": body["number"],
                    "organism": organism,
                    "from_tick": from,
                    "to_tick": to,
                    "answer": ask.answer,
                    "measured": way.as_ref().map(|w| json!({
                        "own_mm": w.own_mm(),
                        "water_mm": w.water_mm(),
                        "rose_mm": w.rose_mm(),
                        "every_ticks": watch::EVERY,
                        "body_path_mm": w.body_path(),
                        "water_path_mm": w.water_path()
                    })),
                    "disagree": disagree,
                    "counts": counts_json(&Self::watch_counts(page.tx, &key, "")?.0)
                }),
            )))
        })
    }

    /// Answers of all watches of a world, and by the days from `since` on.
    fn watch_counts(db: &Connection, key: &str, since: &str) -> Result<(Counts, BTreeMap<String, Counts>)> {
        let (mut all, mut days) = (Counts::default(), BTreeMap::<String, Counts>::new());
        let mut add = |day: String, answer: &str, n: u64| {
            let Some(k) = ANSWERS.iter().position(|a| *a == answer) else {
                return;
            };
            all[k] += n;
            if day.as_str() >= since {
                days.entry(day).or_default()[k] += n;
            }
        };
        let mut s = db.prepare(
            "SELECT substr(utc,1,10),json_extract(body,'$.answer'),COUNT(*) FROM entry
             WHERE kind='watch' AND world_key=?1 AND json_extract(body,'$.stage')='answered' GROUP BY 1,2",
        )?;
        let mut rows = s.query([key])?;
        while let Some(r) = rows.next()? {
            add(r.get(0)?, &r.get::<_, String>(1)?, r.get(2)?);
        }
        let mut s = db.prepare(
            "SELECT substr(o.utc,1,10),COUNT(*) FROM entry o
             WHERE o.kind='watch' AND o.world_key=?1 AND json_extract(o.body,'$.stage')='opened' AND o.utc<=?2 AND NOT EXISTS
             (SELECT 1 FROM entry WHERE kind='watch' AND json_extract(body,'$.stage')='answered' AND json_extract(body,'$.opened_seq')=o.seq)
             GROUP BY 1",
        )?;
        let late = utc(SystemTime::now() - WATCH_OPEN);
        let mut rows = s.query([key, &late])?;
        while let Some(r) = rows.next()? {
            add(r.get(0)?, "not_finished", r.get(1)?);
        }
        Ok((all, days))
    }

    /// `GET /api/watches/{world}`
    pub fn watches(&self, here: &Here, days: u64) -> record::Reply {
        let since = utc(SystemTime::now() - Duration::from_secs(86_400 * (days - 1)));
        let (all, days) = Self::watch_counts(&self.reader()?, &here.origin.key, &since[..10])?;
        let days: Vec<Value> =
            days.into_iter().map(|(day, n)| json!({"day_utc": day, "counts": counts_json(&n)})).collect();
        Ok(Ok(about(here, json!({"counts": counts_json(&all), "days": days}))))
    }

    // -------------------------------------------------------------- specimens and notes

    /// `POST /api/specimens`: keeps genes, body, place and parents of an organism.
    pub fn keep(
        &self,
        here: &Here,
        author: &Author,
        organism: u64,
        words: Option<&Words>,
        records: &Records,
    ) -> Reply {
        if here.prepared {
            return Ok(Err(Why::not_recorded.into()));
        }
        let now = here.now;
        let key = &here.origin.key;
        let reader = records.reader(here.world, now.tick)?;
        let birth = reader.birth(here.world, organism)?.filter(|b| b.tick <= now.tick);
        let not_on_record = || Refusal::new(Why::not_on_record).with("id", organism);
        let Some(birth) = birth else {
            return Ok(Err(not_on_record()));
        };
        let (state, cell, genes, genome, body) = match whereabouts(now, organism) {
            Whereabouts::Awake(o) => ("awake", o.cell, o.genome_hash(), &*o.genome, Some(body_of(o))),
            Whereabouts::Dormant(..) => {
                let s = now.life.spores.iter().find(|s| s.id == organism).context("a dormant body")?;
                ("dormant", s.cell, s.genome_hash(), &s.genome, None)
            }
            Whereabouts::Gone => {
                return Ok(Err(match reader.death(here.world, organism)? {
                    Some((tick, ..)) => Refusal::new(Why::died_before_keep).with("tick", tick),
                    None => not_on_record(),
                }))
            }
        };
        let changed = genes != birth.genes;
        if changed {
            // Only a virus changes the genes of a living body, and its host counts how often.
            let host = now.patho.hosts.get(&organism);
            if host.is_none_or(|h| h.total_transductions == 0) {
                self.correct(here, organism, birth.genes, genes)?;
                return Ok(Err(Why::genes_do_not_match.into()));
            }
        }
        let data = canonical(&plain(json!({
            "format": "genesis specimen 1",
            "world_key": key,
            "seed": here.origin.seed,
            "engine_commit": (!ENGINE_COMMIT.is_empty()).then_some(ENGINE_COMMIT),
            "engine_format": history::FORMAT,
            "tick": now.tick,
            "organism": organism,
            "parent": (birth.first != 0).then_some(birth.first),
            "second_parent": (birth.second != 0).then_some(birth.second),
            "birth_tick": birth.tick,
            "generation": birth.generation,
            "cell": cell,
            "state": state,
            "genome_hash": format!("{genes:016x}"),
            "genes_changed_since_birth": changed,
            "genome": {
                "pigment_nm": genome.pigment_nm,
                "plan_horizon": genome.plan_horizon,
                "self_tag": format!("{:016x}", genome.self_tag),
                "surface_tags": genome.surface_tags.map(|t| format!("{t:016x}")),
                "loci": genome.loci.iter().map(|l| json!({
                    "innovation": l.innovation,
                    "weights": l.weights,
                    "neural_cis": l.neural_cis,
                    "neural_flip_mask": l.neural_flip_mask
                })).collect::<Vec<_>>()
            },
            "body": body
        })));
        let digest = blake3::hash(data.as_bytes());
        self.write(|page| {
            let there = "SELECT number FROM specimen WHERE world_key=?1 AND organism=?2";
            let there: Option<u64> =
                page.tx.query_row(there, params![key, organism as i64], |r| r.get(0)).optional()?;
            if let Some(number) = there {
                return Ok(Err(Refusal::new(Why::already_kept).with("id", organism).with("number", number)));
            }
            told!(page.within(Why::limit_specimens, "specimen", false, author, SPECIMENS_A_DAY)?);
            let next = "SELECT 1+COALESCE(MAX(number),0) FROM specimen";
            let number: u64 = page.tx.query_row(next, [], |r| r.get(0))?;
            let seq = told!(page.add(New {
                kind: "specimen",
                world_key: key,
                tick: now.tick,
                cell: Some(cell as u64),
                organism: Some(organism),
                body: json!({"number": number, "genome_hash": format!("{genes:016x}"), "digest": digest.to_hex().as_str()}),
                words,
                author: Some(author),
            })?);
            page.tx.execute(
                "INSERT INTO specimen VALUES(?1,?2,?3,?4,?5,?6,?7)",
                params![number, seq, key, organism as i64, birth.tick, digest.as_bytes(), data],
            )?;
            Ok(Ok((
                true,
                json!({
                    "seq": seq,
                    "number": number,
                    "world_key": key,
                    "organism": organism,
                    "tick": now.tick,
                    "state": state,
                    "genome_hash": format!("{genes:016x}"),
                    "digest": digest.to_hex().as_str(),
                    "genes_match": !changed,
                    "genes_changed_since_birth": changed,
                    "words": Words::seen(words.map(|_| "waiting"), words.map(|w| w.value.as_str()), true)
                }),
            )))
        })
    }

    /// Writes down that the server itself has two different genes for a body, once for each.
    fn correct(&self, here: &Here, organism: u64, birth: u64, now: u64) -> Result<()> {
        let stored = self.write(|page| {
            let there = "SELECT 1 FROM entry WHERE kind='correction' AND world_key=?1 AND organism=?2";
            if page.tx.prepare(there)?.exists(params![here.origin.key, organism as i64])? {
                return Ok(Ok(()));
            }
            let text = format!(
                "The genes of organism {organism} are {now:016x}, but its birth record says {birth:016x}. It was not kept."
            );
            let added = page.add(New {
                kind: "correction",
                world_key: &here.origin.key,
                tick: here.now.tick,
                cell: None,
                organism: Some(organism),
                body: json!({"about_seq": null, "text": text}),
                words: None,
                author: None,
            })?;
            Ok(added.map(|_| ()))
        })?;
        stored.map_err(|r| anyhow::anyhow!(r.text()))
    }

    /// `GET /api/specimens`: the collection, newest first.
    pub fn specimens(&self, ask: &Collection, author: Option<&Author>, running: &[String]) -> record::Reply {
        let db = self.reader()?;
        let from = "FROM specimen s JOIN entry e ON e.seq=s.seq LEFT JOIN words w ON w.hash=e.text_hash
                    LEFT JOIN standing t ON t.number=s.number
                    WHERE (?1 IS NULL OR s.world_key=?1) AND (NOT ?2 OR t.line_ended)";
        let total: u64 = db.query_row(
            &format!("SELECT COUNT(*) {from}"),
            params![ask.world_key, ask.line_ended],
            |r| r.get(0),
        )?;
        let mut s = db.prepare(&format!(
            "SELECT s.number,s.data,s.seq,e.utc,e.author,w.state,w.value,t.state,t.living,t.dormant,t.at_tick,t.line_ended,s.digest
             {from} AND s.number<?3 ORDER BY s.number DESC LIMIT ?4"
        ))?;
        let mut rows = s.query(params![ask.world_key, ask.line_ended, ask.before, ask.limit + 1])?;
        let (mut items, mut next) = (vec![], None);
        while let Some(r) = rows.next()? {
            if items.len() as u64 == ask.limit {
                next = items.last().map(|i: &Value| i["number"].clone());
                break;
            }
            let data: Value = serde_json::from_str(r.get_ref(1)?.as_str()?)?;
            let (by, state, value): (Option<Vec<u8>>, Option<String>, Option<String>) = (r.get(4)?, r.get(5)?, r.get(6)?);
            let mine = Author::wrote(author, by.as_deref());
            let status = match r.get::<_, Option<String>>(7)? {
                None => Value::Null,
                Some(state) => json!({
                    "state": state,
                    "living": r.get::<_, u64>(8)?,
                    "dormant": r.get::<_, u64>(9)?,
                    "at_tick": r.get::<_, u64>(10)?,
                    "line_ended": r.get::<_, bool>(11)?
                }),
            };
            let mut item = json!({
                "number": r.get::<_, u64>(0)?,
                "seq": r.get::<_, u64>(2)?,
                "utc": r.get::<_, String>(3)?,
                "world_runs": running.iter().any(|k| data["world_key"] == k.as_str()),
                "pigment_nm": data["genome"]["pigment_nm"],
                "digest": hex(&r.get::<_, Vec<u8>>(12)?),
                "words": Words::seen(state.as_deref(), value.as_deref(), mine),
                "status": status
            });
            for key in ["world_key", "tick", "organism", "cell", "generation", "genome_hash", "body"] {
                item[key] = data[key].clone();
            }
            items.push(item);
        }
        Ok(Ok(json!({"total": total, "items": items, "next_before": next})))
    }

    /// `GET /api/specimen/{number}`: the stored bytes with number, date, digest and words.
    pub fn specimen(&self, number: u64, author: Option<&Author>) -> Result<Result<String, Refusal>> {
        let found = self.reader()?.query_row(
            "SELECT s.data,s.digest,s.seq,e.utc,e.author,w.state,w.value FROM specimen s JOIN entry e ON e.seq=s.seq
             LEFT JOIN words w ON w.hash=e.text_hash WHERE s.number=?1",
            [number],
            |r| {
                let by: Option<Vec<u8>> = r.get(4)?;
                let (state, value): (Option<String>, Option<String>) = (r.get(5)?, r.get(6)?);
                let words = Words::seen(state.as_deref(), value.as_deref(), Author::wrote(author, by.as_deref()));
                let added = json!({
                    "number": number,
                    "seq": r.get::<_, u64>(2)?,
                    "utc": r.get::<_, String>(3)?,
                    "digest": hex(&r.get::<_, Vec<u8>>(1)?),
                    "words": words
                });
                Ok((r.get::<_, String>(0)?, added.to_string()))
            },
        );
        let Some((data, added)) = found.optional()? else {
            return Ok(Err(Refusal::new(Why::no_such_specimen).with("number", number)));
        };
        Ok(Ok(format!("{},{}", data.strip_suffix('}').context("a stored specimen")?, &added[1..])))
    }

    /// `POST /api/notes`
    pub fn note(&self, here: &Here, author: &Author, note: &Note, records: &Records) -> Reply {
        let Some(words) = &note.words else {
            return Ok(Err(Refusal::parameter("text", "it is empty")));
        };
        if let Some(cell) = note.cell {
            told!(place(cell));
        }
        let now = here.now.tick;
        if note.tick.is_some_and(|t| t > now) {
            return Ok(Err(Refusal::parameter("tick", format!("this world is at tick {now}"))));
        }
        if let Some(id) = note.organism {
            let known = match here.prepared {
                true => !matches!(whereabouts(here.now, id), Whereabouts::Gone),
                false => {
                    let birth = records.reader(here.world, now)?.birth(here.world, id)?;
                    birth.is_some_and(|b| b.tick <= now)
                }
            };
            if !known {
                return Ok(Err(Refusal::parameter("organism", "it is not in the record of this world")));
            }
        }
        self.write(|page| {
            if let Some(about) = note.about_seq {
                if one(page.tx, about)?.is_none() {
                    return Ok(Err(no_such_entry(about)));
                }
            }
            told!(page.within(Why::limit_notes, "note", false, author, NOTES_A_DAY)?);
            let seq = told!(page.add(New {
                kind: "note",
                world_key: &here.origin.key,
                tick: note.tick.unwrap_or(now),
                cell: note.cell,
                organism: note.organism,
                body: json!({"about_seq": note.about_seq}),
                words: Some(words),
                author: Some(author),
            })?);
            let words = Words::seen(Some("waiting"), Some(&words.value), true);
            Ok(Ok((true, json!({"seq": seq, "utc": page.now, "words": words}))))
        })
    }

    // -------------------------------------------------------------- reading the log

    /// `GET /api/log`, newest first.
    pub fn log(&self, ask: &Pages, author: Option<&Author>) -> record::Reply {
        let mut asked: Vec<Cell> = vec![(ask.before as i64).into(), (ask.limit as i64 + 1).into()];
        let mut rule = "e.seq<?1".to_string();
        if ask.kinds.is_empty() {
            rule += " AND e.kind<>'look'";
        } else {
            let mut marks = vec![];
            for kind in &ask.kinds {
                if !KINDS.contains(&kind.as_str()) {
                    return Ok(Err(Refusal::parameter("kind", format!("there is no kind {}", kind.escape_default()))));
                }
                asked.push(kind.clone().into());
                marks.push(format!("?{}", asked.len()));
            }
            rule += &format!(" AND e.kind IN ({})", marks.join(","));
        }
        if let Some(key) = &ask.world_key {
            asked.push(key.clone().into());
            rule += &format!(" AND e.world_key=?{}", asked.len());
        }
        let db = self.reader()?;
        let mut entries = entries(&db, &format!("WHERE {rule} ORDER BY e.seq DESC LIMIT ?2"), asked, author)?;
        let day = |e: Option<&Value>| e.and_then(|e| e["utc"].as_str()).map_or("", |t| &t[..10]).to_string();
        // Days with looks alone go with the entries after them, so that the pages together have all.
        let next = day(entries.get(ask.limit as usize));
        entries.truncate(ask.limit as usize);
        let more = !next.is_empty();
        let (newest, oldest) = match ask.before {
            FROM_THE_NEWEST => ("9999".into(), day(entries.last())),
            _ => (day(entries.first()), day(entries.last())),
        };
        let mut s = db.prepare(
            "SELECT substr(utc,1,10),COUNT(*),COUNT(DISTINCT world_key||'|'||cell) FROM entry
             WHERE kind='look' AND (?1 IS NULL OR world_key=?1) AND substr(utc,1,10)<=?2
             AND (substr(utc,1,10)>=?3 OR substr(utc,1,10)>?4) GROUP BY 1 ORDER BY 1 DESC",
        )?;
        let between = params![ask.world_key, newest, oldest, next];
        let days = s.query_map(between, |r| {
            Ok(json!({"day_utc": r.get::<_, String>(0)?, "looks": r.get::<_, u64>(1)?, "places": r.get::<_, u64>(2)?}))
        })?;
        Ok(Ok(json!({
            "log_began_utc": began(&db)?,
            "total": total(&db)?,
            "look_days": days.collect::<rusqlite::Result<Vec<_>>>()?,
            "next_before": entries.last().filter(|_| more).map(|e| e["seq"].clone()),
            "entries": entries
        })))
    }

    /// `GET /api/entry/{seq}`
    pub fn entry(&self, seq: u64, author: Option<&Author>) -> record::Reply {
        let found = entries(&self.reader()?, "WHERE e.seq=?1", vec![(seq as i64).into()], author)?.pop();
        Ok(found.map(|e| json!({"entry": e})).ok_or_else(|| no_such_entry(seq)))
    }

    /// `GET /api/log/check`: computes every hash again.
    pub fn check(&self, stop: &Stop) -> record::Reply {
        let mut checked = lock(&self.checked);
        if let Some((at, answer)) = checked.as_ref() {
            if at.elapsed() < CHECK_KEPT {
                return Ok(Ok(answer.clone()));
            }
        }
        let db = self.reader()?;
        let mut s = db.prepare(&format!(
            "SELECT {},w.salt,w.value FROM entry e LEFT JOIN words w ON w.hash=e.text_hash ORDER BY e.seq",
            Entry::COLUMNS
        ))?;
        let mut rows = s.query([])?;
        let mut prev = blake3::hash(FIRST.as_bytes()).as_bytes().to_vec();
        let (mut count, mut bad) = (0, None);
        while let Some(r) = rows.next()? {
            let e = Entry::read(r)?;
            count += 1;
            if count % 4096 == 0 {
                stop.check()?;
            }
            // Words that are still there must be those that were hashed.
            let words = match (r.get::<_, Option<Vec<u8>>>(12)?, r.get::<_, Option<String>>(13)?) {
                (Some(salt), Some(value)) => Some(Words::hash(&salt, &value).to_vec()) == e.text_hash,
                _ => true,
            };
            if bad.is_none() && (e.seq != count || e.prev != prev || e.hashed()[..] != e.hash || !words) {
                bad = Some(e.seq);
            }
            prev = e.hash;
        }
        let answer = json!({
            "entries": count,
            "checked_utc": utc(SystemTime::now()),
            "holds": bad.is_none(),
            "first_bad_seq": bad,
            "newest_hash": hex(&prev)
        });
        *checked = Some((Instant::now(), answer.clone()));
        Ok(Ok(answer))
    }

    /// `GET /api/mine`: everything that one browser wrote, oldest first.
    pub fn mine(&self, author: &Author) -> record::Reply {
        let own = entries(&self.reader()?, "WHERE e.author=?1 ORDER BY e.seq", vec![author.0.to_vec().into()], Some(author))?;
        Ok(Ok(json!({"exported_utc": utc(SystemTime::now()), "entries": own})))
    }

    /// `POST /api/mine/delete_words`
    pub fn delete_words(&self, author: &Author) -> record::Reply {
        let deleted = self.write(|page| {
            let n = page.tx.execute(
                "UPDATE words SET value=NULL,salt=NULL,state='deleted' WHERE state<>'deleted'
                 AND hash IN (SELECT text_hash FROM entry WHERE author=?1 AND text_hash IS NOT NULL)",
                [author.0],
            )?;
            Ok(Ok(json!({"deleted": n})))
        })?;
        self.forget();
        Ok(deleted)
    }

    /// Takes deleted words out of the journal of the file as well.
    fn forget(&self) {
        if let Some(db) = &lock(&self.log).db {
            let _ = db.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
        }
    }

    // -------------------------------------------------------------- the owner

    /// `GET /api/owner/waiting`: words that nobody but their writer sees yet, newest first.
    pub fn waiting(&self, before: u64, limit: u64) -> record::Reply {
        let db = self.reader()?;
        let from = "FROM entry e JOIN words w ON w.hash=e.text_hash WHERE w.state='waiting'";
        let total: u64 = db.query_row(&format!("SELECT COUNT(*) {from}"), [], |r| r.get(0))?;
        let mut s = db.prepare(&format!(
            "SELECT e.seq,e.utc,e.kind,w.value {from} AND e.seq<?1 ORDER BY e.seq DESC LIMIT ?2"
        ))?;
        let rows = s.query_map(params![before as i64, limit as i64 + 1], |r| {
            Ok(json!({
                "seq": r.get::<_, u64>(0)?,
                "utc": r.get::<_, String>(1)?,
                "kind": r.get::<_, String>(2)?,
                "words": Words::seen(Some("waiting"), r.get::<_, Option<String>>(3)?.as_deref(), true)
            }))
        })?;
        let mut items: Vec<Value> = rows.collect::<rusqlite::Result<_>>()?;
        let more = items.len() as u64 > limit;
        items.truncate(limit as usize);
        let next = items.last().filter(|_| more).map(|i| i["seq"].clone());
        Ok(Ok(json!({"total": total, "items": items, "next_before": next})))
    }

    /// `POST /api/owner/words`: shows, hides or deletes the words of an entry.
    pub fn decide(&self, seq: u64, action: &str) -> record::Reply {
        let state = match action {
            "show" => "shown",
            "hide" => "hidden",
            "delete" => "deleted",
            _ => return Ok(Err(Refusal::parameter("action", "it is show, hide or delete"))),
        };
        let decided = self.write(|page| {
            let hash = one(page.tx, seq)?.and_then(|e| e.text_hash);
            let is = "SELECT state FROM words WHERE hash=?1";
            let is: Option<String> = page.tx.query_row(is, [&hash], |r| r.get(0)).optional()?;
            let sql = match (is.as_deref(), state) {
                (None, _) => return Ok(Err(no_such_entry(seq))),
                (Some("deleted"), "deleted") => return Ok(Ok(())),
                (Some("deleted"), _) => return Ok(Err(Refusal::parameter("action", "these words were deleted"))),
                (_, "deleted") => "UPDATE words SET state=?2,value=NULL,salt=NULL WHERE hash=?1",
                _ => "UPDATE words SET state=?2 WHERE hash=?1",
            };
            page.tx.execute(sql, params![hash, state])?;
            Ok(Ok(()))
        })?;
        told!(decided);
        if state == "deleted" {
            self.forget();
        }
        Ok(Ok(json!({"seq": seq, "state": state})))
    }

    // -------------------------------------------------------------- what became of the specimens

    /// Counts after each stored copy what became of the lines of all specimens, until the server
    /// stops. For a thread of its own.
    pub fn follow_lines(&self, records: &Records, stop: &Stop) {
        // By world: the key, and what its lines were when they were last counted.
        let mut lines = BTreeMap::<u32, (String, Lines)>::new();
        let mut seen = BTreeMap::new();
        while !self.is_offline() && stop.check().is_ok() {
            for (world, tick) in records.new_copies(&seen, Duration::from_secs(1)) {
                let Some(origin) = records.origin(world) else { continue };
                let known = lines.entry(world).or_default();
                if known.0 != origin.key || known.1.tick > tick {
                    *known = (origin.key.clone(), Lines::default());
                }
                if let Err(e) = self.count_lines(records, world, tick, &origin.key, &mut known.1, stop) {
                    if stop.check().is_ok() {
                        eprintln!("[world-server] the lines of the specimens were not counted at tick {tick}: {e:#}");
                    }
                    *known = Default::default();
                }
                seen.insert(world, tick);
            }
        }
    }

    pub(crate) fn count_lines(
        &self,
        records: &Records,
        world: u32,
        tick: u64,
        key: &str,
        lines: &mut Lines,
        stop: &Stop,
    ) -> Result<()> {
        let open = self.open_specimens(key, tick)?;
        if open.is_empty() {
            *lines = Lines::default();
            return Ok(());
        }
        let counted = lines.count(&records.reader(world, tick)?, world, tick, &open, stop)?;
        self.write(|page| {
            for (s, (state, living, dormant)) in open.iter().zip(&counted) {
                let ended = *state == "dead" && living + dormant == 0;
                page.tx.execute(
                    "INSERT OR REPLACE INTO standing VALUES(?1,?2,?3,?4,?5,?6)",
                    params![s.number, state, living, dormant, tick, ended],
                )?;
            }
            Ok(Ok(()))
        })?
        .map_err(|r| anyhow::anyhow!(r.text()))
    }

    /// Specimens of a world that were kept up to `tick` and whose line has not ended.
    fn open_specimens(&self, key: &str, tick: u64) -> Result<Vec<Specimen>> {
        let db = self.reader()?;
        let mut s = db.prepare(
            "SELECT s.number,s.organism,s.birth_tick FROM specimen s JOIN entry e ON e.seq=s.seq
             LEFT JOIN standing t ON t.number=s.number
             WHERE s.world_key=?1 AND e.tick<=?2 AND NOT COALESCE(t.line_ended,0) ORDER BY s.number",
        )?;
        let rows = s.query_map(params![key, tick], |r| {
            Ok(Specimen {
                number: r.get(0)?,
                organism: r.get::<_, i64>(1)? as u64,
                birth_tick: r.get(2)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}

pub(crate) struct Specimen {
    number: u64,
    organism: u64,
    birth_tick: u64,
}

/// Who among the bodies of a copy descends from which specimen, one bit for each specimen. A child
/// has the bits of both parents, so only the births since the last copy have to be read.
#[derive(Default)]
pub(crate) struct Lines {
    tick: u64,
    /// Numbers of the specimens, in the order of the bits.
    numbers: Vec<u64>,
    bits: BTreeMap<u64, Vec<u64>>,
}

impl Lines {
    /// State, living and dormant descendants of each specimen in the copy stored at `tick`.
    fn count(
        &mut self,
        reader: &record::Reader,
        world: u32,
        tick: u64,
        open: &[Specimen],
        stop: &Stop,
    ) -> Result<Vec<(&'static str, u64, u64)>> {
        let known = |n: u64| self.numbers.contains(&n);
        let new: Vec<&Specimen> = open.iter().filter(|s| !known(s.number)).collect();
        if self.tick < tick {
            Self::follow(reader, world, (self.tick, tick), &mut self.bits, stop)?;
        }
        // The new ones need the births since the oldest of them, once.
        if let Some(from) = new.iter().map(|s| s.birth_tick).min() {
            let first = self.numbers.len();
            let mut bits = BTreeMap::new();
            for (k, s) in new.iter().enumerate() {
                set(bits.entry(s.organism).or_default(), first + k);
            }
            Self::follow(reader, world, (from.saturating_sub(1), tick), &mut bits, stop)?;
            for (id, new) in bits {
                merge(self.bits.entry(id).or_default(), &new);
            }
            self.numbers.extend(new.iter().map(|s| s.number));
        }
        self.tick = tick;
        // Only who is in the copy counts, and only they can have children later.
        let (awake, dormant) = reader.in_copy(world, tick)?;
        let mut kept = BTreeMap::new();
        let mut counts = vec![(0, 0); self.numbers.len()];
        for (list, living) in [(&awake, true), (&dormant, false)] {
            for id in list {
                let Some(bits) = self.bits.remove(id) else { continue };
                for (w, word) in bits.iter().enumerate() {
                    let mut word = *word;
                    while word != 0 {
                        let n = &mut counts[64 * w + word.trailing_zeros() as usize];
                        *(if living { &mut n.0 } else { &mut n.1 }) += 1;
                        word &= word - 1;
                    }
                }
                kept.insert(*id, bits);
            }
        }
        self.bits = kept;
        let one = |s: &Specimen| {
            let k = self.numbers.iter().position(|n| *n == s.number).context("a specimen without a bit")?;
            let (living, resting) = counts[k];
            // It has its own bit, but is no descendant of itself.
            Ok(match (awake.binary_search(&s.organism).is_ok(), dormant.binary_search(&s.organism).is_ok()) {
                (true, _) => ("awake", living - 1, resting),
                (_, true) => ("dormant", living, resting - 1),
                _ => ("dead", living, resting),
            })
        };
        open.iter().map(one).collect()
    }

    /// Hands the bits on through the births of the ticks after `from`, up to and including `to`.
    fn follow(
        reader: &record::Reader,
        world: u32,
        (from, to): (u64, u64),
        bits: &mut BTreeMap<u64, Vec<u64>>,
        stop: &Stop,
    ) -> Result<()> {
        if bits.is_empty() {
            return Ok(());
        }
        let mut at = from;
        while at < to {
            stop.check()?;
            let end = to.min(at + 8192);
            reader.births_between(world, (at, end), &mut |id, parents| {
                let mut own = bits.get(&id).cloned().unwrap_or_default();
                for parent in parents.into_iter().flatten() {
                    if let Some(of) = bits.get(&parent) {
                        merge(&mut own, of);
                    }
                }
                if !own.is_empty() {
                    bits.insert(id, own);
                }
            })?;
            for id in reader.deaths_between(world, (at, end))? {
                bits.remove(&id);
            }
            at = end;
        }
        Ok(())
    }
}

fn set(bits: &mut Vec<u64>, k: usize) {
    if bits.len() <= k / 64 {
        bits.resize(k / 64 + 1, 0);
    }
    bits[k / 64] |= 1 << (k % 64);
}

fn merge(bits: &mut Vec<u64>, more: &[u64]) {
    if bits.len() < more.len() {
        bits.resize(more.len(), 0);
    }
    bits.iter_mut().zip(more).for_each(|(b, m)| *b |= m);
}

// ------------------------------------------------------------------ what is asked

/// The answer to a watch.
pub struct Answer {
    pub answer: String,
    pub from_tick: Option<u64>,
    pub to_tick: Option<u64>,
    pub words: Option<Words>,
}

impl Answer {
    /// First and last tick, when they lie inside the watch that was opened at tick `opened`.
    fn ticks(&self, opened: u64, now: Option<u64>) -> Result<(u64, u64), Refusal> {
        if !ANSWERS.contains(&self.answer.as_str()) {
            return Err(Refusal::parameter("answer", format!("it is one of {}", ANSWERS.join(", "))));
        }
        let left = matches!(self.answer.as_str(), "died" | "not_finished");
        let from = match self.from_tick {
            // A page that is left before the watch began.
            None if self.answer == "not_finished" => opened,
            None => return Err(Refusal::parameter("from_tick", "it is needed")),
            Some(t) if (opened..=opened + watch::BEGIN).contains(&t) => t,
            Some(_) => {
                let to = opened + watch::BEGIN;
                return Err(Refusal::parameter("from_tick", format!("this watch begins from tick {opened} to {to}")));
            }
        };
        let end = from + watch::TICKS;
        let to = match self.to_tick {
            Some(t) if left && (from..=end).contains(&t) => t,
            Some(t) if t == end => t,
            None if !left => end,
            None if self.from_tick.is_none() => from,
            None => return Err(Refusal::parameter("to_tick", "it is needed")),
            Some(_) => return Err(Refusal::parameter("to_tick", format!("this watch ends at tick {end}"))),
        };
        if now.is_some_and(|now| to > now) {
            return Err(Refusal::parameter("to_tick", "this world has not reached it"));
        }
        Ok((from, to))
    }
}

pub struct Note {
    pub tick: Option<u64>,
    pub cell: Option<u64>,
    pub organism: Option<u64>,
    pub about_seq: Option<u64>,
    pub words: Option<Words>,
}

/// Which specimens are asked for.
pub struct Collection {
    pub before: u64,
    pub limit: u64,
    pub line_ended: bool,
    pub world_key: Option<String>,
}

/// What `before` is when nothing was asked.
pub const FROM_THE_NEWEST: u64 = record::ID_MAX;

/// Which entries are asked for. Without a kind, all but the looks.
pub struct Pages {
    pub before: u64,
    pub limit: u64,
    pub kinds: Vec<String>,
    pub world_key: Option<String>,
}

type Counts = [u64; ANSWERS.len()];

fn counts_json(counts: &Counts) -> Value {
    let named = ANSWERS.iter().zip(counts).map(|(k, n)| (k.to_string(), json!(n)));
    named.collect::<Map<_, _>>().into()
}

fn place(cell: u64) -> Result<(), Refusal> {
    match cell < CELLS as u64 {
        true => Ok(()),
        false => Err(Refusal::parameter("cell", format!("it is a whole number from 0 to {}", CELLS - 1))),
    }
}

fn no_such_entry(seq: u64) -> Refusal {
    Refusal::new(Why::no_such_entry).with("seq", seq)
}

/// Adds the three keys that every answer about one world begins with.
fn about(here: &Here, mut answer: Value) -> Value {
    answer["world"] = here.world.into();
    answer["world_key"] = here.origin.key.as_str().into();
    answer["tick"] = here.now.tick.into();
    answer
}

fn began(db: &Connection) -> Result<String> {
    Ok(db.query_row("SELECT began_utc FROM about", [], |r| r.get(0))?)
}

fn total(db: &Connection) -> Result<u64> {
    Ok(db.query_row("SELECT COALESCE(MAX(seq),0) FROM entry", [], |r| r.get(0))?)
}

fn one(db: &Connection, seq: u64) -> Result<Option<Entry>> {
    let sql = format!("SELECT {} FROM entry e WHERE e.seq=?1", Entry::COLUMNS);
    Ok(db.query_row(&sql, [seq as i64], Entry::read).optional()?)
}

/// Whether the watch opened with this entry has an answer.
fn one_answer(db: &Connection, seq: u64) -> Result<bool> {
    let sql = "SELECT 1 FROM entry WHERE kind='watch' AND json_extract(body,'$.stage')='answered' AND json_extract(body,'$.opened_seq')=?1";
    Ok(db.prepare(sql)?.exists([seq])?)
}

/// Entries in the shape of the answers.
fn entries(db: &Connection, rule: &str, asked: Vec<Cell>, author: Option<&Author>) -> Result<Vec<Value>> {
    let mut s = db.prepare(&format!(
        "SELECT {},w.state,w.value FROM entry e LEFT JOIN words w ON w.hash=e.text_hash {rule}",
        Entry::COLUMNS
    ))?;
    let mut rows = s.query(params_from_iter(asked))?;
    let mut out = vec![];
    while let Some(r) = rows.next()? {
        let e = Entry::read(r)?;
        let (state, value): (Option<String>, Option<String>) = (r.get(12)?, r.get(13)?);
        let mine = Author::wrote(author, e.author.as_deref());
        out.push(json!({
            "seq": e.seq,
            "utc": e.utc,
            "kind": e.kind,
            "world_key": e.world_key,
            "tick": e.tick,
            "cell": e.cell,
            "organism": e.organism,
            "mine": mine,
            "words": Words::seen(state.as_deref(), value.as_deref(), mine),
            "text_hash": e.text_hash.as_deref().map(hex),
            "prev": hex(&e.prev),
            "hash": hex(&e.hash),
            "data": serde_json::from_str::<Value>(&e.body).unwrap_or(Value::Null)
        }));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(text: &str) -> Vec<u8> {
        (0..text.len() / 2).map(|k| u8::from_str_radix(&text[2 * k..2 * k + 2], 16).unwrap()).collect()
    }

    /// The example rows that the browser client and the scripts are tested with.
    #[test]
    fn rows_words_and_keys_are_hashed_as_everybody_else_does() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../web-client/test/fixtures/observatory/log_rows.vector.json");
        let vector: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        let vector = &vector["answer"];
        assert_eq!(vector["first_prev"], blake3::hash(FIRST.as_bytes()).to_hex().as_str());
        let author = Author::of(vector["author_key"].as_str().unwrap()).unwrap();
        let (mut rows, mut mine) = (0, 0);
        for r in vector["rows"].as_array().unwrap() {
            let text = |key: &str| r[key].as_str().map(String::from);
            let blob = |key: &str| r[key].as_str().map(bytes);
            let e = Entry {
                seq: r["seq"].as_u64().unwrap(),
                utc: text("utc").unwrap(),
                kind: text("kind").unwrap(),
                world_key: text("world_key"),
                tick: r["tick"].as_u64(),
                cell: r["cell"].as_u64(),
                organism: r["organism"].as_u64(),
                body: text("body").unwrap(),
                text_hash: blob("text_hash"),
                author: blob("author"),
                prev: blob("prev").unwrap(),
                hash: blob("hash").unwrap(),
            };
            assert_eq!(e.hashed()[..], e.hash, "{r}");
            // The body is stored in the form that is hashed.
            assert_eq!(canonical(&serde_json::from_str(&e.body).unwrap()), e.body);
            rows += 1;
            mine += u32::from(Author::wrote(Some(&author), e.author.as_deref()));
        }
        assert!(rows == 4 && mine > 0 && mine < 4, "{rows} rows, {mine} of the example key");
        for w in vector["words"].as_array().unwrap() {
            let value = w["value"].as_str().unwrap();
            assert_eq!(hex(&Words::hash(&bytes(w["salt"].as_str().unwrap()), value)), w["hash"]);
            assert_eq!(canonical(&serde_json::from_str(value).unwrap()), value);
        }
    }

    #[test]
    fn words_are_short_and_plain() {
        let words = |name: &str, text: &str, signed: &str| Words::new(name, text, signed);
        assert!(words("", "  \n", "").unwrap().is_none());
        let w = words("", " two\nlines\u{202e} \u{e9}", "J.").unwrap().unwrap();
        assert_eq!(w.value, "{\"name\":null,\"signed\":\"J.\",\"text\":\"two lines  \u{e9}\"}");
        assert!(words(&"\u{e9}".repeat(40), &"x".repeat(280), "").is_ok());
        for (name, text, signed) in [(41, 0, 0), (0, 281, 0), (0, 0, 41)] {
            assert!(words(&"x".repeat(name), &"x".repeat(text), &"x".repeat(signed)).is_err());
        }
        // The same words twice cannot be told by their hash.
        assert_ne!(salt(), salt());
    }

    #[test]
    fn keys_have_sixty_four_digits() {
        let key = "0123456789abcdef".repeat(4);
        assert!(Author::of(&key).unwrap() == Author::of(&key.to_uppercase()).unwrap());
        for bad in ["", &key[1..], &format!("{key}0"), &key.replace('a', "g"), &"\u{e9}".repeat(32)] {
            assert_eq!(Author::of(bad).unwrap_err().why, Why::bad_parameter);
        }
    }

    #[test]
    fn numbers_are_written_as_a_browser_writes_them() {
        let v = plain(json!({"b": [5.0, 0.25, -3.0], "a": {"n": 1e-7, "k": u64::MAX}}));
        assert_eq!(canonical(&v), "{\"a\":{\"k\":18446744073709551615,\"n\":1e-7},\"b\":[5,0.25,-3]}");
    }
}
