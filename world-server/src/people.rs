//! The people log: where somebody looked, what they saw in a blind watch, what they kept and wrote.
//!
//! It has its own file, `people.sqlite`, and outlasts the worlds it is about. Entries are only added.
//! Each holds the hash of the one before, so a changed or missing entry shows. Words lie apart and
//! only their hash is in the chain: they can be hidden or deleted and the chain still holds.
//!
//! Nothing here tells who somebody is. The server gets a random key that a browser made and stores
//! only the hash of it; names, addresses and network numbers are neither stored nor printed. A look
//! has not even that hash, so nobody can put together where one person went.
//!
//! The lot of the watches is drawn with a secret for each day. Its hash is in the log before the first
//! draw, and the secret itself comes with the entry of the next day. Then everybody can check the draws.
use crate::{
    history,
    jobs::Stop,
    record::{self, body_of, utc, whereabouts, Genes, Origin, Records, Whereabouts, ENGINE_COMMIT},
    refusal::{Refusal, Why},
    views::{View, CELLS},
    watch::{self, Track, Watched, Way},
};
use anyhow::{ensure, Context, Result};
use rusqlite::{
    params, params_from_iter, types::Value as Cell, Connection, ErrorCode, OpenFlags, OptionalExtension, Row,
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
/// Looks of one browser that are stored in one UTC day. Later ones are not stored, and it is told so.
const LOOKS_A_DAY: u32 = 600;
/// Entries that all browsers together may add in a minute, and one of them.
const WRITES_A_MINUTE: usize = 60;
const OWN_WRITES_A_MINUTE: usize = 30;
/// The part of both that looks may use. They cost a person nothing, so they never fill the log.
const LOOKS_A_MINUTE: usize = 40;
const OWN_LOOKS_A_MINUTE: usize = 12;
const MINUTE: Duration = Duration::from_secs(60);
/// Watches that one browser may have open at the same time.
pub const OWN_WATCHES: usize = 4;
/// Most characters of a name or signature, and of a text.
const NAME_MAX: usize = 40;
const TEXT_MAX: usize = 280;
/// A watch without an answer counts as not finished after this time, and its way is forgotten.
const WATCH_OPEN: Duration = Duration::from_secs(30 * 60);
/// How long a visitor waits for a log that somebody else has locked, and how long the work behind the
/// scenes does, which comes again.
const BUSY: Duration = Duration::from_secs(5);
const BRIEFLY: Duration = Duration::from_millis(200);
/// Time between two tries after a fault.
const RETRY: Duration = Duration::from_secs(3);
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
const KINDS: [&str; 11] = [
    "look", "watch", "specimen", "note", "prediction", "outcome", "plan", "result", "test", "correction", "lot",
];

const TABLES: &str = "
 CREATE TABLE IF NOT EXISTS about(began_utc TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS entry(seq INTEGER PRIMARY KEY,utc TEXT NOT NULL,kind TEXT NOT NULL,world_key TEXT,tick INTEGER,cell INTEGER,organism INTEGER,body TEXT NOT NULL,text_hash BLOB,author BLOB,prev BLOB NOT NULL,hash BLOB NOT NULL);
 CREATE TRIGGER IF NOT EXISTS entry_is_not_changed BEFORE UPDATE ON entry BEGIN SELECT RAISE(ABORT,'an entry is never changed'); END;
 CREATE TRIGGER IF NOT EXISTS entry_is_not_removed BEFORE DELETE ON entry BEGIN SELECT RAISE(ABORT,'an entry is never removed'); END;
 CREATE INDEX IF NOT EXISTS entry_author ON entry(author,kind,utc);
 CREATE INDEX IF NOT EXISTS entry_kind ON entry(kind,seq);
 CREATE INDEX IF NOT EXISTS entry_world ON entry(world_key,kind,seq);
 DROP INDEX IF EXISTS entry_place;
 DROP INDEX IF EXISTS entry_no_look;
 CREATE INDEX IF NOT EXISTS entry_words ON entry(text_hash) WHERE text_hash IS NOT NULL;
 CREATE UNIQUE INDEX IF NOT EXISTS entry_answer ON entry(json_extract(body,'$.opened_seq')) WHERE kind='watch' AND json_extract(body,'$.stage')='answered';
 CREATE TABLE IF NOT EXISTS words(hash BLOB PRIMARY KEY,salt BLOB,value TEXT,state TEXT NOT NULL) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS specimen(number INTEGER PRIMARY KEY,seq INTEGER NOT NULL UNIQUE,world_key TEXT NOT NULL,organism INTEGER NOT NULL,birth_tick INTEGER NOT NULL,digest BLOB NOT NULL,data TEXT NOT NULL,UNIQUE(world_key,organism));
 CREATE TABLE IF NOT EXISTS standing(number INTEGER PRIMARY KEY,state TEXT NOT NULL,living INTEGER NOT NULL,dormant INTEGER NOT NULL,at_tick INTEGER NOT NULL,line_ended INTEGER NOT NULL);
 CREATE TABLE IF NOT EXISTS track(seq INTEGER PRIMARY KEY,data BLOB NOT NULL);
 CREATE TABLE IF NOT EXISTS secret(seq INTEGER PRIMARY KEY,value TEXT NOT NULL);
 CREATE TABLE IF NOT EXISTS request(mark BLOB PRIMARY KEY,asked BLOB NOT NULL,seq INTEGER NOT NULL,answer TEXT NOT NULL) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS seen(mark BLOB PRIMARY KEY) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS look_place(world_key TEXT NOT NULL,cell INTEGER NOT NULL,visits INTEGER NOT NULL,last_utc TEXT NOT NULL,PRIMARY KEY(world_key,cell)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS look_day(day TEXT NOT NULL,world_key TEXT NOT NULL,looks INTEGER NOT NULL,places INTEGER NOT NULL,PRIMARY KEY(day,world_key)) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS look_day_place(day TEXT NOT NULL,world_key TEXT NOT NULL,cell INTEGER NOT NULL,PRIMARY KEY(day,world_key,cell)) WITHOUT ROWID;
";

/// The three tables of looks repeat what the entries say, so that no answer has to go through all of
/// them. This counts them again from the entries.
const COUNT_LOOKS: &str = "
 DELETE FROM look_place; DELETE FROM look_day; DELETE FROM look_day_place;
 INSERT INTO look_place SELECT world_key,cell,COUNT(*),MAX(utc) FROM entry WHERE kind='look' GROUP BY 1,2;
 INSERT INTO look_day SELECT substr(utc,1,10),world_key,COUNT(*),COUNT(DISTINCT cell) FROM entry WHERE kind='look' GROUP BY 1,2;
 INSERT INTO look_day_place SELECT DISTINCT substr(utc,1,10),world_key,cell FROM entry WHERE kind='look';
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

/// The bytes of a text of exactly `N` times two hex digits.
fn unhex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let digit = |k: usize| text.as_bytes().get(k).and_then(|&b| (b as char).to_digit(16));
    let byte = |k: usize| Some((digit(2 * k)? << 4 | digit(2 * k + 1)?) as u8);
    let bytes: Option<Vec<u8>> = (0..N).map(byte).collect();
    bytes.filter(|_| text.len() == 2 * N)?.try_into().ok()
}

impl Author {
    pub fn of(key: &str) -> Result<Self, Refusal> {
        let bytes: Option<[u8; 32]> = unhex(key);
        let bytes = bytes.ok_or_else(|| Refusal::parameter("X-Genesis-Key", "it has 64 hex digits"))?;
        Ok(Self(blake3::hash(&bytes).into()))
    }

    fn wrote(this: Option<&Self>, author: Option<&[u8]>) -> bool {
        this.is_some_and(|a| author == Some(&a.0[..]))
    }
}

/// The id that a browser chose for something it adds. It sends the same one again when no answer came.
/// Nobody else knows the id and only hashes that hold it are stored, so nobody can try out words on them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Request {
    /// Of the browser and the id.
    mark: [u8; 32],
    /// Of the address and everything that was sent.
    asked: [u8; 32],
}

/// Who adds something, and under which id of theirs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct By {
    author: Author,
    request: Option<Request>,
}

impl From<&Author> for By {
    fn from(author: &Author) -> Self {
        Self { author: *author, request: None }
    }
}

impl By {
    /// `body`: what was sent to `address`, with the id in `request_id` when the browser gave one.
    pub fn of(author: Author, address: &str, mut body: Value) -> Result<Self, Refusal> {
        let id = match body.get("request_id") {
            None | Some(Value::Null) => return Ok(Self::from(&author)),
            Some(id) => id.as_str().and_then(unhex::<16>),
        };
        let id = id.ok_or_else(|| Refusal::parameter("request_id", "it has 32 hex digits"))?;
        body["request_id"] = hex(&id).into();
        let asked = format!("{address} {}", canonical(&body));
        let request = Request {
            mark: blake3::Hasher::new().update(&author.0).update(&id).finalize().into(),
            asked: blake3::hash(asked.as_bytes()).into(),
        };
        Ok(Self { author, request: Some(request) })
    }

    /// The answer that this id got when it came for the first time.
    fn first_answer(&self, db: &Connection) -> Result<Result<Option<Value>, Refusal>> {
        let Some(request) = &self.request else { return Ok(Ok(None)) };
        let sql = "SELECT r.asked,r.answer,w.state,w.value FROM request r LEFT JOIN entry e ON e.seq=r.seq
                   LEFT JOIN words w ON w.hash=e.text_hash WHERE r.mark=?1";
        let found = db.query_row(sql, [request.mark], |r| {
            Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?, r.get::<_, Option<String>>(3)?))
        });
        let Some((asked, answer, state, value)) = found.optional()? else { return Ok(Ok(None)) };
        if asked != request.asked {
            return Ok(Err(Refusal::parameter("request_id", "it was used for something else")));
        }
        let mut answer: Value = serde_json::from_str(&answer).context("a stored answer")?;
        if let Some(words) = answer.get_mut("words") {
            *words = Words::seen(state.as_deref(), value.as_deref(), true);
        }
        Ok(Ok(Some(answer)))
    }

    /// Keeps the first answer. The words in it lie in their own table alone, where they can be deleted.
    fn remember(&self, db: &Connection, seq: u64, answer: &Value) -> Result<()> {
        let Some(request) = &self.request else { return Ok(()) };
        let mut answer = answer.clone();
        if let Some(words) = answer.get_mut("words") {
            *words = Value::Null;
        }
        let row = params![request.mark, request.asked, seq, canonical(&answer)];
        db.execute("INSERT OR REPLACE INTO request VALUES(?1,?2,?3,?4)", row)?;
        Ok(())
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
            let clean = visible(text);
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
            salt: chance(),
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

/// The text with a space for every sign that nobody sees: those that break lines or turn the direction
/// of writing, and those without any shape. A text must look like what it says, to a reader and to the
/// owner who shows it, and an empty one must be empty.
fn visible(text: &str) -> String {
    let joins = |c: char| matches!(c, '\u{200c}' | '\u{200d}');
    let varies = |c: char| matches!(c, '\u{fe0e}' | '\u{fe0f}');
    let unseen = |c: char| {
        c.is_control()
            || matches!(c,
                '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}' | '\u{1160}' | '\u{17b4}' | '\u{17b5}' | '\u{180b}'..='\u{180f}'
                | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{2800}' | '\u{3164}'
                | '\u{fe00}'..='\u{fe0f}' | '\u{feff}' | '\u{ffa0}' | '\u{fff0}'..='\u{fffb}' | '\u{1bca0}'..='\u{1bca3}'
                | '\u{1d173}'..='\u{1d17a}' | '\u{e0000}'..='\u{e0fff}')
    };
    let shape = |c: Option<&char>| c.is_some_and(|&c| !c.is_whitespace() && !unseen(c));
    let all: Vec<char> = text.chars().collect();
    let keep = |(k, &c): (usize, &char)| {
        let (before, after) = (k.checked_sub(1).and_then(|k| all.get(k)), all.get(k + 1));
        let kept = match c {
            // Some scripts and emoji are written with one of these between two signs, or after one.
            c if joins(c) => (shape(before) || before.is_some_and(|&b| varies(b))) && shape(after),
            c if varies(c) => shape(before),
            c => !unseen(c),
        };
        if kept { c } else { ' ' }
    };
    all.iter().enumerate().map(keep).collect()
}

/// Up to 32 bytes that nobody can guess. The hasher of the standard library takes its key from the
/// random source of the system.
fn chance<const N: usize>() -> [u8; N] {
    let mut hash = blake3::Hasher::new();
    let state = std::collections::hash_map::RandomState::new();
    for n in 0..4u64 {
        let mut one = state.build_hasher();
        one.write_u64(n);
        hash.update(&one.finish().to_le_bytes());
    }
    let since = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    hash.update(&since.map_or(0, |d| d.as_nanos()).to_le_bytes());
    let mut out = [0; N];
    out.copy_from_slice(&hash.finalize().as_bytes()[..N]);
    out
}

// ------------------------------------------------------------------ adding

/// What an entry is made from.
struct New<'a> {
    kind: &'static str,
    /// The world that it is about. Only an entry of the lot is about none.
    world: Option<(&'a str, u64)>,
    cell: Option<u64>,
    organism: Option<u64>,
    body: Value,
    words: Option<&'a Words>,
    author: Option<&'a Author>,
}

/// An entry that a browser added in the last minute.
struct Recent {
    at: Instant,
    by: [u8; 32],
    look: bool,
}

/// How much the browsers add. Only in memory: who looked where is not stored.
#[derive(Default)]
struct Traffic {
    recent: VecDeque<Recent>,
    /// Looks of each browser on this day.
    day: String,
    looks: BTreeMap<[u8; 32], u32>,
}

impl Traffic {
    /// Forgets what lies back too far.
    fn pass(&mut self, day: &str) {
        while self.recent.front().is_some_and(|r| r.at.elapsed() >= MINUTE) {
            self.recent.pop_front();
        }
        if self.day != day {
            (self.day, self.looks) = (day.into(), BTreeMap::new());
        }
    }

    fn has_room(&self, by: &[u8; 32], look: bool) -> bool {
        let count = |own: bool, looks: bool| {
            self.recent.iter().filter(|r| (!own || r.by == *by) && (!looks || r.look)).count()
        };
        count(false, false) < WRITES_A_MINUTE
            && count(true, false) < OWN_WRITES_A_MINUTE
            && (!look || (count(false, true) < LOOKS_A_MINUTE && count(true, true) < OWN_LOOKS_A_MINUTE))
    }

    fn add(&mut self, new: Recent) {
        if new.look {
            *self.looks.entry(new.by).or_default() += 1;
        }
        self.recent.push_back(new);
    }
}

/// One transaction of the log: either all of it is stored or nothing.
struct Page<'a> {
    tx: &'a Transaction<'a>,
    now: String,
    traffic: &'a Traffic,
    /// Counts once the transaction is stored.
    admitted: Option<Recent>,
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

    /// Refuses an entry of a browser when too many came in the last minute. The answer to an open watch
    /// does not ask: there is one for each watch, and without it the watch would count as not finished.
    fn admit(&mut self, author: &Author, look: bool) -> Result<(), Refusal> {
        if !self.traffic.has_room(&author.0, look) {
            return Err(Why::log_busy.into());
        }
        self.admitted = Some(Recent { at: Instant::now(), by: author.0, look });
        Ok(())
    }

    /// Adds an entry and says its number.
    fn add(&mut self, new: New) -> Result<u64> {
        let (last, prev) = self.last()?;
        let text_hash = new.words.map(|w| Words::hash(&w.salt, &w.value).to_vec());
        let mut e = Entry {
            seq: last + 1,
            utc: self.now.clone(),
            kind: new.kind.into(),
            world_key: new.world.map(|w| w.0.into()),
            tick: new.world.map(|w| w.1),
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
        Ok(e.seq)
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

// ------------------------------------------------------------------ the lot

/// The newest day of the lot. Its entry has the hash of the secret; the secret itself is in no entry
/// and in no answer before the next day begins.
struct Lot {
    seq: u64,
    day: String,
    hash: String,
    secret: Option<String>,
}

impl Lot {
    fn newest(db: &Connection) -> Result<Option<Self>> {
        let sql = "SELECT e.seq,json_extract(e.body,'$.day_utc'),json_extract(e.body,'$.secret_hash'),s.value
                   FROM entry e LEFT JOIN secret s ON s.seq=e.seq WHERE e.kind='lot' ORDER BY e.seq DESC LIMIT 1";
        let read = |r: &Row| Ok(Self { seq: r.get(0)?, day: r.get(1)?, hash: r.get(2)?, secret: r.get(3)? });
        Ok(db.query_row(sql, [], read).optional()?)
    }

    /// Whether draws of `today` use it. Without its secret nothing can be drawn with it.
    fn serves(&self, today: &str) -> bool {
        self.secret.is_some() && self.day.as_str() >= today
    }
}

/// The draws of a log, followed entry by entry. Those of a day are checked once its secret is there.
#[derive(Default)]
struct Draws {
    /// Number and hash of the secret of the newest day.
    lot: Option<(u64, String)>,
    /// Drawn with it: number of the entry, tick, and what the entry says.
    waiting: Vec<(u64, u64, Value)>,
    checked: usize,
    lost: usize,
}

impl Draws {
    /// The number of the first entry that `e` shows to be wrong.
    fn follow(&mut self, e: &Entry) -> Option<u64> {
        let body: Value = serde_json::from_str(&e.body).unwrap_or_default();
        if e.kind == "watch" {
            if body["stage"] != "opened" || body["secret_seq"].is_null() {
                return None;
            }
            let fits = self.lot.as_ref().is_some_and(|l| body["secret_seq"] == l.0);
            self.waiting.push((e.seq, e.tick.unwrap_or(0), body));
            return (!fits).then_some(e.seq);
        }
        let hash = body["secret_hash"].as_str().unwrap_or_default().to_string();
        let last = self.lot.replace((e.seq, hash));
        let drawn = std::mem::take(&mut self.waiting);
        let (Some(last), ended) = (last, &body["ended"]) else {
            return (!body["ended"].is_null()).then_some(e.seq);
        };
        if ended["seq"] != last.0 {
            return Some(e.seq);
        }
        let Some(secret) = ended["secret"].as_str() else {
            self.lost += drawn.len();
            return None;
        };
        if blake3::hash(secret.as_bytes()).to_hex().as_str() != last.1 {
            return Some(e.seq);
        }
        self.checked += drawn.len();
        let fits = |(seq, tick, says): &(u64, u64, Value)| {
            let (value, index) = watch::draw(secret, *seq, *tick, says["candidates"].as_u64().unwrap_or(0) as usize);
            says["value"] == format!("{value:016x}") && says["index"] == index
        };
        drawn.iter().find(|d| !fits(d)).map(|d| d.0)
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
    /// Whether it was ever open. Then a file that is gone is not replaced by an empty one.
    known: bool,
    traffic: Traffic,
}

impl Writer {
    /// Moves the journal of the file into it and empties it. Until then a copy of the file alone lacks
    /// the newest entries, and deleted words can still be read in the journal. False when a reader
    /// holds it back for longer than `most`.
    fn empty_journal(&self, most: Duration) -> bool {
        let Some(db) = &self.db else { return false };
        let _ = db.busy_timeout(most);
        let busy = db.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get::<_, i64>(0));
        let _ = db.busy_timeout(BUSY);
        matches!(busy, Ok(0))
    }
}

type Kept<T> = Option<(Instant, T)>;

/// A watch that has no answer yet.
struct Open {
    at: Instant,
    by: Author,
    track: Arc<Track>,
}

impl Open {
    /// Seconds until its place is free by itself, at the speed of its world so far.
    fn seconds_left(&self) -> f64 {
        let age = self.at.elapsed();
        let forgotten = WATCH_OPEN.saturating_sub(age).as_secs_f64();
        match self.track.passed_and_left() {
            (0, _) => forgotten,
            (passed, left) => forgotten.min(left as f64 * age.as_secs_f64() / passed as f64),
        }
    }
}

pub struct People {
    path: PathBuf,
    log: Mutex<Writer>,
    offline: AtomicBool,
    /// Whether the journal has entries that the file itself lacks, and whether it has deleted words.
    journal: AtomicBool,
    deleted: AtomicBool,
    pub watched: Watched,
    /// The watches opened in the last half hour, by the number of their entry.
    tracks: Mutex<BTreeMap<u64, Open>>,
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
        let db = Self::connect(path, BUSY);
        if let Err(e) = &db {
            eprintln!("[world-server] the people log is offline: {}: {e:#}", path.display());
        }
        let writer = Writer { known: db.is_ok(), db: db.ok(), traffic: Traffic::default() };
        // What the last server left there, perhaps with deleted words in it.
        let left = !writer.empty_journal(BRIEFLY);
        Self {
            path: path.into(),
            offline: AtomicBool::new(writer.db.is_none()),
            journal: AtomicBool::new(left),
            deleted: AtomicBool::new(left),
            log: Mutex::new(writer),
            watched: Watched::default(),
            tracks: Mutex::default(),
            looks: Mutex::default(),
            checked: Mutex::default(),
        }
    }

    fn connect(path: &Path, busy: Duration) -> Result<Connection> {
        let mut db = Connection::open(path)?;
        db.busy_timeout(busy)?;
        // An answer that says "stored" must be true after a power cut too, and deleted words must be
        // gone from the file.
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; PRAGMA cache_size=-1024;",
        )?;
        let format: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        ensure!(format <= FORMAT, "it was written by a newer server");
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(TABLES)?;
        tx.execute(
            "INSERT INTO about SELECT ?1 WHERE NOT EXISTS (SELECT 1 FROM about)",
            [utc(SystemTime::now())],
        )?;
        // A file from before these tables, or one that an older server went on with.
        let same = "SELECT (SELECT COUNT(*) FROM entry WHERE kind='look')=(SELECT COALESCE(SUM(visits),0) FROM look_place)";
        if !tx.query_row(same, [], |r| r.get::<_, bool>(0))? {
            tx.execute_batch(COUNT_LOOKS)?;
        }
        tx.execute_batch(&format!("PRAGMA user_version={FORMAT}"))?;
        tx.commit()?;
        db.busy_timeout(BUSY)?;
        Ok(db)
    }

    pub fn is_offline(&self) -> bool {
        self.offline.load(Ordering::Acquire)
    }

    /// Reads the log as it is now: nothing that is added meanwhile shows up in the middle of an answer.
    fn reader(&self) -> Result<Connection> {
        let db = Connection::open_with_flags(&self.path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.busy_timeout(BUSY)?;
        db.execute_batch("BEGIN")?;
        Ok(db)
    }

    /// Runs one transaction. A refusal takes back everything it did.
    fn write<T>(&self, f: impl FnOnce(&mut Page) -> Result<Result<T, Refusal>>) -> Result<Result<T, Refusal>> {
        let mut writer = lock(&self.log);
        let result = Self::write_on(&mut writer, f);
        self.offline.store(result.is_err(), Ordering::Release);
        self.journal.fetch_or(matches!(result, Ok(Ok(_))), Ordering::AcqRel);
        result
    }

    fn write_on<T>(
        writer: &mut Writer,
        f: impl FnOnce(&mut Page) -> Result<Result<T, Refusal>>,
    ) -> Result<Result<T, Refusal>> {
        let Writer { db, traffic, .. } = writer;
        let db = db.as_mut().context("it could not be opened")?;
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = utc(SystemTime::now());
        traffic.pass(&now[..10]);
        let mut page = Page { tx: &tx, now, traffic, admitted: None };
        let result = f(&mut page)?;
        let admitted = page.admitted;
        if result.is_ok() {
            tx.commit()?;
            admitted.into_iter().for_each(|new| traffic.add(new));
        }
        Ok(result)
    }

    // -------------------------------------------------------------- behind the scenes

    /// Whether the log takes entries again after a fault. A write tells, and nobody has to send one:
    /// the page asks nobody to write while the log is offline.
    fn is_back(&self) -> bool {
        let answers = |db: &Connection| -> rusqlite::Result<()> {
            db.busy_timeout(BRIEFLY)?;
            let written = db.execute("UPDATE about SET began_utc=began_utc", []);
            db.busy_timeout(BUSY)?;
            written.map(|_| ())
        };
        let mut writer = lock(&self.log);
        let (back, usable) = match writer.db.as_ref().map(answers) {
            Some(Ok(())) => (true, true),
            Some(Err(e)) => (false, e.sqlite_error_code() == Some(ErrorCode::DatabaseBusy)),
            None => (false, false),
        };
        if !usable {
            writer.db = None;
            if !writer.known || self.path.exists() {
                writer.db = Self::connect(&self.path, BRIEFLY).ok().filter(|db| answers(db).is_ok());
            }
            writer.known |= writer.db.is_some();
        }
        let back = back || (!usable && writer.db.is_some());
        self.offline.store(!back, Ordering::Release);
        back
    }

    /// Takes deleted words out of the journal as well, and brings all entries into the file itself.
    /// False when somebody reads just now; then `tend` comes back to it.
    fn empty_journal(&self, most: Duration) -> bool {
        let writer = lock(&self.log);
        let done = writer.empty_journal(most);
        if done {
            self.journal.store(false, Ordering::Release);
            self.deleted.store(false, Ordering::Release);
        }
        done
    }

    /// Ends the log: everything lies in the one file then. Nothing can be added afterwards.
    pub fn close(&self) {
        if !self.empty_journal(BUSY) {
            eprintln!("[world-server] somebody still reads {}: copy its -wal file with it", self.path.display());
        }
        lock(&self.log).db = None;
        self.offline.store(true, Ordering::Release);
    }

    /// Looks after the log until the server stops: counts after each stored copy what became of the
    /// lines of all specimens, finds out when the log answers again, and keeps its journal short. For
    /// a thread of its own.
    pub fn tend(&self, records: &Records, stop: &Stop) {
        // By world: the key, and what its lines were when they were last counted.
        let mut lines = BTreeMap::<u32, (String, Lines)>::new();
        let mut seen = BTreeMap::new();
        let (mut emptied, mut told) = (Instant::now(), None);
        let mut begun = String::new();
        while stop.check().is_ok() {
            if self.is_offline() {
                if !self.is_back() {
                    stop.sleep(RETRY);
                    continue;
                }
                eprintln!("[world-server] the people log takes entries again");
            }
            let today = today();
            if begun != today {
                match self.begin_day(&today) {
                    Ok(()) => begun = today,
                    Err(e) => eprintln!("[world-server] the day of the lot does not begin yet: {e:#}"),
                }
            }
            let old = emptied.elapsed() >= MINUTE && self.journal.load(Ordering::Acquire);
            if old || self.deleted.load(Ordering::Acquire) {
                self.empty_journal(BRIEFLY);
                emptied = Instant::now();
            }
            let mut failed = false;
            for (world, tick) in records.new_copies(&seen, Duration::from_secs(1)) {
                let Some(origin) = records.origin(world) else { continue };
                let known = lines.entry(world).or_default();
                if known.0 != origin.key || known.1.tick > tick {
                    *known = (origin.key.clone(), Lines::default());
                }
                match self.count_lines(records, world, tick, &origin.key, &mut known.1, stop) {
                    // Only what is stored is done; anything else is counted again.
                    Ok(()) => {
                        seen.insert(world, tick);
                    }
                    Err(e) => {
                        if stop.check().is_ok() && told != Some((world, tick)) {
                            eprintln!("[world-server] the lines of the specimens are not counted yet at tick {tick}: {e:#}");
                            told = Some((world, tick));
                        }
                        *known = Default::default();
                        failed = true;
                    }
                }
            }
            if failed {
                stop.sleep(RETRY);
            }
        }
    }

    // -------------------------------------------------------------- what is sent again

    /// The first answer to a request that comes again.
    pub fn again(&self, by: &By) -> Result<Result<Option<Value>, Refusal>> {
        match by.request {
            Some(_) => by.first_answer(&self.reader()?),
            None => Ok(Ok(None)),
        }
    }

    /// Stores an entry and its answer together. When the same request was here before, also just now on
    /// another thread, nothing is stored and its first answer is given.
    fn write_once(&self, by: &By, f: impl FnOnce(&mut Page) -> Result<Result<(u64, Value), Refusal>>) -> Reply {
        self.write(|page| {
            if let Some(first) = told!(by.first_answer(page.tx)?) {
                return Ok(Ok((false, first)));
            }
            let (seq, answer) = told!(f(page)?);
            by.remember(page.tx, seq, &answer)?;
            Ok(Ok((true, answer)))
        })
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
        // Neither the visit nor the browser is stored, so that nobody can tell where one person went.
        let mark = blake3::hash(format!("{visit}|{key}|{cell}").as_bytes());
        self.write(|page| {
            let looked = page.tx.prepare_cached("SELECT 1 FROM seen WHERE mark=?1")?.exists([mark.as_bytes()])?;
            let today = page.traffic.looks.get(&author.0).copied().unwrap_or(0);
            let new = !looked && today < LOOKS_A_DAY;
            if new {
                told!(page.admit(author, true));
                page.tx.execute("INSERT INTO seen VALUES(?1)", [mark.as_bytes()])?;
                page.add(New {
                    kind: "look",
                    world: Some((key, here.now.tick)),
                    cell: Some(cell),
                    organism: None,
                    body: json!({}),
                    words: None,
                    author: None,
                })?;
                let (now, day) = (&page.now, page.day());
                page.tx.execute(
                    "INSERT INTO look_place VALUES(?1,?2,1,?3) ON CONFLICT DO UPDATE SET visits=visits+1,last_utc=excluded.last_utc",
                    params![key, cell, now],
                )?;
                let place = "INSERT OR IGNORE INTO look_day_place VALUES(?1,?2,?3)";
                let place = page.tx.execute(place, params![day, key, cell])?;
                page.tx.execute(
                    "INSERT INTO look_day VALUES(?1,?2,1,?3) ON CONFLICT DO UPDATE SET looks=looks+1,places=places+excluded.places",
                    params![day, key, place as i64],
                )?;
            }
            let visits = visits_of(page.tx, key, cell)?.map_or(0, |v| v.0);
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
            let mut s = db.prepare("SELECT cell,visits FROM look_place WHERE world_key=?1")?;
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
        let (visits, last) = visits_of(&db, &here.origin.key, cell)?.unzip();
        let visits = visits.unwrap_or(0);
        let answer = json!({"log_began_utc": began(&db)?, "cell": cell, "visits": visits, "last_utc": last});
        Ok(Ok(about(here, answer)))
    }

    // -------------------------------------------------------------- watches

    /// Begins a day of the lot unless there is one: the hash of a new secret goes into the log, and with
    /// it the secret of the day before, with which nothing is drawn any more.
    fn begin_day(&self, today: &str) -> Result<()> {
        let serves = |lot: &Option<Lot>| lot.as_ref().is_some_and(|l| l.serves(today));
        if serves(&Lot::newest(&self.reader()?)?) {
            return Ok(());
        }
        let begun = self.write(|page| {
            let last = Lot::newest(page.tx)?;
            if serves(&last) {
                return Ok(Ok(()));
            }
            let secret = hex(&chance::<32>());
            let seq = page.add(New {
                kind: "lot",
                world: None,
                cell: None,
                organism: None,
                body: json!({
                    "day_utc": today,
                    "secret_hash": blake3::hash(secret.as_bytes()).to_hex().as_str(),
                    "ended": last.map(|l| json!({"seq": l.seq, "day_utc": l.day, "secret": l.secret}))
                }),
                words: None,
                author: None,
            })?;
            page.tx.execute("DELETE FROM secret", [])?;
            page.tx.execute("INSERT INTO secret VALUES(?1,?2)", params![seq, secret])?;
            Ok(Ok(()))
        })?;
        begun.map_err(|r| anyhow::anyhow!(r.text()))
    }

    /// `POST /api/watches`: draws a body and follows it.
    pub fn open_watch(&self, here: &Here, by: impl Into<By>, cell: Option<u64>) -> Reply {
        let by = by.into();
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
        // Before anything about this draw is known.
        self.begin_day(&today())?;
        // Held until the new way is in it, so that there are never more than `MOST`.
        let mut tracks = lock(&self.tracks);
        tracks.retain(|_, open| open.at.elapsed() < WATCH_OPEN);
        for (own, most) in [(false, watch::MOST), (true, OWN_WATCHES)] {
            let open = || tracks.values().filter(|o| !o.track.is_over() && (!own || o.by == by.author));
            if open().count() >= most {
                let first = open().map(Open::seconds_left).fold(f64::INFINITY, f64::min);
                return Ok(Err(Refusal::new(Why::try_again).with("seconds", first.ceil().max(1.0) as u64)));
            }
        }
        let mut chosen = 0;
        let opened = self.write_once(&by, |page| {
            told!(page.within(Why::limit_watches, "watch", true, &by.author, WATCHES_A_DAY)?);
            told!(page.admit(&by.author, false));
            let seq = page.last()?.0 + 1;
            let lot = Lot::newest(page.tx)?.context("there is no day of the lot")?;
            let secret = lot.secret.context("the secret of the day is gone")?;
            let (value, index) = watch::draw(&secret, seq, now.tick, candidates.len());
            chosen = candidates[index].1;
            let body = &now.life.organisms[chosen];
            let number: u64 = page.tx.query_row(
                "SELECT 1+COUNT(*) FROM entry WHERE kind='watch' AND json_extract(body,'$.stage')='opened'",
                [],
                |r| r.get(0),
            )?;
            page.add(New {
                kind: "watch",
                world: Some((&here.origin.key, now.tick)),
                cell: Some(body.cell as u64),
                organism: Some(body.id),
                body: json!({
                    "number": number, "stage": "opened", "opened_seq": null, "answer": null, "from_tick": null, "to_tick": null,
                    "own_mm": null, "water_mm": null, "rose_mm": null, "disagree": null, "track": null,
                    "candidates": candidates.len(), "drawn_in_cell": cell, "secret_seq": lot.seq,
                    "value": format!("{value:016x}"), "index": index
                }),
                words: None,
                author: Some(&by.author),
            })?;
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
                        "index": index, "cell": cell, "secret_seq": lot.seq, "secret_hash": lot.hash
                    }
                }),
            )))
        })?;
        let (new, answer) = told!(opened);
        if let Some(seq) = answer["seq"].as_u64().filter(|_| new) {
            let track = Arc::new(Track::new(here.world, now, &now.life.organisms[chosen]));
            self.watched.follow(track.clone());
            tracks.insert(seq, Open { at: Instant::now(), by: by.author, track });
        }
        Ok(Ok((new, answer)))
    }

    /// The first tick from which the way of a watch is measured. Blocking: the simulation thread takes a
    /// watch between two batches, and what the body did since the picture nobody recorded. `None` when
    /// that takes longer than `most`, or when the body was not awake any more.
    pub fn watch_begins(&self, seq: u64, most: Duration) -> Option<u64> {
        let track = lock(&self.tracks).get(&seq).map(|o| o.track.clone());
        track?.begins(most)
    }

    /// Adds that tick to the answer of an opened watch, waiting for it as above, and keeps it with the
    /// first answer: whoever asks again gets the same one, also when nobody follows the body any more.
    pub fn with_begin(&self, by: &By, mut answer: Value, most: Duration) -> Value {
        const BEGIN: &str = "begin_from_tick";
        if answer.get(BEGIN).is_some() {
            return answer;
        }
        let seq = answer["seq"].as_u64().unwrap_or(0);
        answer[BEGIN] = self.watch_begins(seq, most).into();
        if by.request.is_none() {
            return answer;
        }
        let kept = self.write(|page| {
            Ok(match told!(by.first_answer(page.tx)?).filter(|first| first.get(BEGIN).is_some()) {
                Some(first) => Ok(first),
                None => by.remember(page.tx, seq, &answer).map(|_| Ok(answer.clone()))?,
            })
        });
        // The watch is stored, whether this is or not.
        kept.ok().and_then(Result::ok).unwrap_or(answer)
    }

    /// `POST /api/watch/{seq}/answer`. `find` gives the world with a key while it runs here, the one
    /// with the given number where an older record has the same key for two copies.
    pub fn answer_watch<'a>(
        &self,
        by: impl Into<By>,
        seq: u64,
        ask: &Answer,
        records: &Records,
        find: impl Fn(&str, Option<u32>) -> Option<(u32, &'a View)>,
    ) -> Reply {
        let by = by.into();
        let opened = one(&self.reader()?, seq)?.filter(|e| e.kind == "watch");
        let opened = opened.map(|e| (serde_json::from_str::<Value>(&e.body).unwrap_or_default(), e));
        let Some((body, opened)) = opened.filter(|(body, _)| body["stage"] == "opened") else {
            return Ok(Err(no_such_entry(seq)));
        };
        if !Author::wrote(Some(&by.author), opened.author.as_deref()) {
            return Ok(Err(Why::not_your_watch.into()));
        }
        let key = opened.world_key.unwrap_or_default();
        let (began, organism) = (opened.tick.unwrap_or(0), opened.organism.unwrap_or(0));
        let track = lock(&self.tracks).get(&seq).map(|o| o.track.clone());
        let world = find(&key, track.as_ref().map(|t| t.world));
        let (from, to) = told!(ask.ticks(began, world.map(|w| w.1.tick)));
        // It counts as not finished already, and a number that was given out does not change later.
        let late = opened.utc <= utc(SystemTime::now() - WATCH_OPEN);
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
        let disagree = own.map(|own| match ask.answer.as_str() {
            "moved_by_itself" => own < 1.0,
            "water_carried_it" | "did_not_move" => own >= 1.0,
            _ => false,
        });
        let answered = self.write_once(&by, |page| {
            if one_answer(page.tx, seq)? {
                return Ok(Err(Why::already_answered.into()));
            }
            let stored = way.as_ref().map(Way::bytes);
            let mut entry = json!({
                "number": body["number"], "stage": "answered", "opened_seq": seq, "answer": ask.answer,
                "from_tick": from, "to_tick": to, "own_mm": own, "water_mm": way.as_ref().map(Way::water_mm),
                "rose_mm": way.as_ref().map(Way::rose_mm), "disagree": disagree,
                "track": stored.as_ref().map(|b| blake3::hash(b).to_hex().to_string())
            });
            if late {
                entry["late"] = true.into();
            }
            let added = page.add(New {
                kind: "watch",
                world: Some((&key, to)),
                cell: opened.cell,
                organism: Some(organism),
                body: entry,
                words: ask.words.as_ref(),
                author: Some(&by.author),
            })?;
            if let Some(bytes) = stored {
                page.tx.execute("INSERT INTO track VALUES(?1,?2)", params![seq, bytes])?;
            }
            let counts = WatchCounts::of(page.tx, &key, "")?;
            Ok(Ok((
                added,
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
                    "late": late,
                    "counts": counts_json(&counts.all),
                    "counts_by_lot": counts_json(&counts.by_lot)
                }),
            )))
        })?;
        if answered.is_ok() {
            // Its place is free for the next one.
            if let Some(open) = lock(&self.tracks).remove(&seq) {
                open.track.end();
            }
        }
        Ok(answered)
    }

    /// `GET /api/watches/{world}`
    pub fn watches(&self, here: &Here, days: u64) -> record::Reply {
        let since = utc(SystemTime::now() - Duration::from_secs(86_400 * (days - 1)));
        let counts = WatchCounts::of(&self.reader()?, &here.origin.key, &since[..10])?;
        let day = |(day, (all, by_lot)): (String, (Counts, Counts))| {
            json!({"day_utc": day, "counts": counts_json(&all), "counts_by_lot": counts_json(&by_lot)})
        };
        let days: Vec<Value> = counts.days.into_iter().map(day).collect();
        let answer = json!({
            "counts": counts_json(&counts.all),
            "counts_by_lot": counts_json(&counts.by_lot),
            "days": days
        });
        Ok(Ok(about(here, answer)))
    }

    // -------------------------------------------------------------- specimens and notes

    /// `POST /api/specimens`: keeps genes, body, place and parents of an organism.
    pub fn keep(
        &self,
        here: &Here,
        by: impl Into<By>,
        organism: u64,
        words: Option<&Words>,
        records: &Records,
    ) -> Reply {
        let by = by.into();
        if here.prepared {
            return Ok(Err(Why::not_recorded.into()));
        }
        let now = here.now;
        let key = &here.origin.key;
        let reader = records.reader(here.world, now.tick)?;
        let birth = reader.birth(here.world, organism)?.filter(|b| b.tick <= now.tick);
        let Some(birth) = birth else {
            return Ok(Err(Refusal::new(Why::not_on_record).with("id", organism)));
        };
        // For a body from before the record the genes are compared with those of its first copy.
        let source = reader.genes_from(here.world, organism)?;
        let (state, cell, genes, genome, body) = match whereabouts(now, organism) {
            Whereabouts::Awake(o) => ("awake", o.cell, o.genome_hash(), &*o.genome, Some(body_of(o))),
            Whereabouts::Dormant(..) => {
                let s = now.life.spores.iter().find(|s| s.id == organism).context("a dormant body")?;
                ("dormant", s.cell, s.genome_hash(), &s.genome, None)
            }
            Whereabouts::Gone => {
                return Ok(Err(match reader.death(here.world, organism)? {
                    Some((tick, ..)) => Refusal::new(Why::died_before_keep).with("tick", tick),
                    // It was born, but its death lies in a time without deaths on record.
                    None => {
                        let from = reader.deaths_from(here.world)?;
                        Refusal::new(Why::deaths_not_recorded).with("from_tick", from)
                    }
                }))
            }
        };
        let differ = genes != birth.genes;
        if differ {
            // Only a virus changes the genes of a living body, and its host counts how often.
            let host = now.patho.hosts.get(&organism);
            if host.is_none_or(|h| h.total_transductions == 0) {
                self.correct(here, organism, (source, birth.genes), genes)?;
                return Ok(Err(Why::genes_do_not_match.into()));
            }
        }
        let changed = differ || source == Genes::Changed;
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
        self.write_once(&by, |page| {
            let there = "SELECT number FROM specimen WHERE world_key=?1 AND organism=?2";
            let there: Option<u64> =
                page.tx.query_row(there, params![key, organism as i64], |r| r.get(0)).optional()?;
            if let Some(number) = there {
                return Ok(Err(Refusal::new(Why::already_kept).with("id", organism).with("number", number)));
            }
            told!(page.within(Why::limit_specimens, "specimen", false, &by.author, SPECIMENS_A_DAY)?);
            told!(page.admit(&by.author, false));
            let next = "SELECT 1+COALESCE(MAX(number),0) FROM specimen";
            let number: u64 = page.tx.query_row(next, [], |r| r.get(0))?;
            let seq = page.add(New {
                kind: "specimen",
                world: Some((key, now.tick)),
                cell: Some(cell as u64),
                organism: Some(organism),
                body: json!({"number": number, "genome_hash": format!("{genes:016x}"), "digest": digest.to_hex().as_str()}),
                words,
                author: Some(&by.author),
            })?;
            page.tx.execute(
                "INSERT INTO specimen VALUES(?1,?2,?3,?4,?5,?6,?7)",
                params![number, seq, key, organism as i64, birth.tick, digest.as_bytes(), data],
            )?;
            Ok(Ok((
                seq,
                json!({
                    "seq": seq,
                    "number": number,
                    "world_key": key,
                    "organism": organism,
                    "tick": now.tick,
                    "state": state,
                    "genome_hash": format!("{genes:016x}"),
                    "digest": digest.to_hex().as_str(),
                    "genes_match": (source != Genes::Changed).then_some(!differ),
                    "genes_changed_since_birth": changed,
                    "birth_genes": source.name(),
                    "words": Words::seen(words.map(|_| "waiting"), words.map(|w| w.value.as_str()), true)
                }),
            )))
        })
    }

    /// Writes down that the server itself has two different genes for a body, once for each.
    fn correct(&self, here: &Here, organism: u64, (source, known): (Genes, u64), now: u64) -> Result<()> {
        let stored = self.write(|page| {
            let there = "SELECT 1 FROM entry WHERE kind='correction' AND world_key=?1 AND organism=?2";
            if page.tx.prepare(there)?.exists(params![here.origin.key, organism as i64])? {
                return Ok(Ok(()));
            }
            let says = match source {
                Genes::AtBirth => "its birth record says",
                _ => "the first copy of this world says",
            };
            let text =
                format!("The genes of organism {organism} are {now:016x}, but {says} {known:016x}. It was not kept.");
            page.add(New {
                kind: "correction",
                world: Some((&here.origin.key, here.now.tick)),
                cell: None,
                organism: Some(organism),
                body: json!({"about_seq": null, "text": text}),
                words: None,
                author: None,
            })?;
            Ok(Ok(()))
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
    pub fn note(&self, here: &Here, by: impl Into<By>, note: &Note, records: &Records) -> Reply {
        let by = by.into();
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
        self.write_once(&by, |page| {
            if let Some(about) = note.about_seq {
                if one(page.tx, about)?.is_none() {
                    return Ok(Err(no_such_entry(about)));
                }
            }
            told!(page.within(Why::limit_notes, "note", false, &by.author, NOTES_A_DAY)?);
            told!(page.admit(&by.author, false));
            let seq = page.add(New {
                kind: "note",
                world: Some((&here.origin.key, note.tick.unwrap_or(now))),
                cell: note.cell,
                organism: note.organism,
                body: json!({"about_seq": note.about_seq}),
                words: Some(words),
                author: Some(&by.author),
            })?;
            let words = Words::seen(Some("waiting"), Some(&words.value), true);
            Ok(Ok((seq, json!({"seq": seq, "utc": page.now, "words": words}))))
        })
    }

    // -------------------------------------------------------------- reading the log

    /// `GET /api/log`, newest first.
    pub fn log(&self, ask: &Pages, author: Option<&Author>) -> record::Reply {
        if let Some(kind) = ask.kinds.iter().find(|k| !KINDS.contains(&k.as_str())) {
            return Ok(Err(Refusal::parameter("kind", format!("there is no kind {}", kind.escape_default()))));
        }
        let wanted = |kind: &str| match ask.kinds.is_empty() {
            true => kind != "look",
            false => ask.kinds.iter().any(|k| k == kind),
        };
        let db = self.reader()?;
        // The newest of each kind lie next to each other in an index, so that no answer goes through
        // more entries than it shows, however long the log is.
        let mut seqs: Vec<i64> = vec![];
        for kind in KINDS.into_iter().filter(|k| wanted(k)) {
            let mut s = db.prepare_cached(match ask.world_key {
                Some(_) => "SELECT seq FROM entry WHERE world_key=?1 AND kind=?2 AND seq<?3 ORDER BY seq DESC LIMIT ?4",
                None => "SELECT seq FROM entry WHERE ?1 IS NULL AND kind=?2 AND seq<?3 ORDER BY seq DESC LIMIT ?4",
            })?;
            let found = s.query_map(params![ask.world_key, kind, ask.before as i64, ask.limit as i64 + 1], |r| r.get(0))?;
            for seq in found {
                seqs.push(seq?);
            }
        }
        seqs.sort_unstable_by(|a, b| b.cmp(a));
        seqs.truncate(ask.limit as usize + 1);
        let marks = vec!["?"; seqs.len()].join(",");
        let rule = format!("WHERE e.seq IN ({marks}) ORDER BY e.seq DESC");
        let mut entries = entries(&db, &rule, seqs.into_iter().map(Cell::from).collect(), author)?;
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
            "SELECT day,SUM(looks),SUM(places) FROM look_day
             WHERE (?1 IS NULL OR world_key=?1) AND day<=?2 AND (day>=?3 OR day>?4) GROUP BY day ORDER BY day DESC",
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

    /// `GET /api/log/check`: computes every hash again, those of the words, specimens and ways that the
    /// entries name too, and the draws of the days whose secret is in the log. What nobody can see from here is an end that was cut off: that shows only
    /// against a newest hash that somebody noted earlier.
    pub fn check(&self, stop: &Stop) -> record::Reply {
        let mut checked = lock(&self.checked);
        if let Some((at, answer)) = checked.as_ref() {
            if at.elapsed() < CHECK_KEPT {
                return Ok(Ok(answer.clone()));
            }
        }
        let db = self.reader()?;
        let mut s = db.prepare(&format!(
            "SELECT {},w.salt,w.value,w.state FROM entry e LEFT JOIN words w ON w.hash=e.text_hash ORDER BY e.seq",
            Entry::COLUMNS
        ))?;
        let mut rows = s.query([])?;
        let mut prev = blake3::hash(FIRST.as_bytes()).as_bytes().to_vec();
        let (mut count, mut bad) = (0, None);
        let (mut specimens, mut ways) = (0, 0);
        let mut looks = BTreeMap::<(String, u64), u64>::new();
        let mut draws = Draws::default();
        while let Some(r) = rows.next()? {
            count += 1;
            if count % 4096 == 0 {
                stop.check()?;
            }
            // A column that holds something else than it should is a changed entry as well.
            let Ok(e) = Entry::read(r) else {
                bad = bad.or(Some(count));
                continue;
            };
            let words = match (&e.text_hash, words_of(r)) {
                (None, _) => true,
                (Some(_), Ok((None, None, Some(state)))) => state == "deleted",
                (Some(hash), Ok((Some(salt), Some(value), Some(state)))) => {
                    ["waiting", "shown", "hidden"].contains(&&*state) && Words::hash(&salt, &value)[..] == hash[..]
                }
                // Without the row, or with one that says too little.
                _ => false,
            };
            let kept = match e.kind.as_str() {
                "specimen" => {
                    specimens += 1;
                    specimen_fits(&db, &e)?
                }
                "watch" => way_fits(&db, &e, &mut ways)?,
                "look" => {
                    *looks.entry((e.world_key.clone().unwrap_or_default(), e.cell.unwrap_or(0))).or_default() += 1;
                    true
                }
                _ => true,
            };
            // A wrong draw lies before the entry that shows it.
            let drawn = if matches!(e.kind.as_str(), "watch" | "lot") { draws.follow(&e) } else { None };
            if bad.is_none() && (e.seq != count || e.prev != prev || e.hashed()[..] != e.hash || !words || !kept) {
                bad = Some(e.seq.max(1));
            }
            if bad.is_none_or(|bad| drawn.is_some_and(|d| d < bad)) {
                bad = drawn.or(bad);
            }
            prev = e.hash;
        }
        drop(rows);
        // Specimens and ways that no entry names.
        let more = [
            ("SELECT COUNT(*),COALESCE(MAX(seq),0) FROM specimen", specimens),
            ("SELECT COUNT(*),COALESCE(MAX(seq),0) FROM track", ways),
        ];
        for (sql, named) in more {
            let (there, last): (u64, u64) = db.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?;
            if there != named {
                bad = bad.or(Some(last.clamp(1, count.max(1))));
            }
        }
        // The counts of looks only repeat the entries. Wrong ones are made again.
        let mut s2 = db.prepare("SELECT world_key,cell,visits FROM look_place")?;
        let counted = s2.query_map([], |r| Ok(((r.get(0)?, r.get(1)?), r.get(2)?)))?;
        let same = counted.collect::<rusqlite::Result<BTreeMap<(String, u64), u64>>>().is_ok_and(|c| c == looks);
        if !same && bad.is_none() {
            eprintln!("[world-server] the counts of the looks did not fit the entries and are made again");
            // The answer is about the entries and does not depend on whether this works.
            if let Err(e) = self.write(|page| Ok(Ok(page.tx.execute_batch(COUNT_LOOKS)?))) {
                eprintln!("[world-server] the looks are not counted again: {e:#}");
            }
        }
        let answer = json!({
            "entries": count,
            "checked_utc": utc(SystemTime::now()),
            "holds": bad.is_none(),
            "first_bad_seq": bad,
            "newest_hash": hex(&prev),
            "draws": {"checked": draws.checked, "waiting": draws.waiting.len(), "lost": draws.lost}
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
        Ok(deleted.map(|mut answer| {
            answer["cleared"] = self.forget().into();
            answer
        }))
    }

    /// Takes deleted words out of the journal of the file as well. False when somebody reads the log
    /// just now: then they are gone from every answer, but not from the disk before `tend` was there.
    fn forget(&self) -> bool {
        self.deleted.store(true, Ordering::Release);
        self.empty_journal(BRIEFLY)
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
        let (entries, newest) = self.newest()?;
        // Whoever cuts off the end of the log cannot make it fit a hash that was noted before.
        let log = json!({"entries": entries, "newest_hash": newest});
        Ok(Ok(json!({"total": total, "items": items, "next_before": next, "log": log})))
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
            let Some(entry) = one(page.tx, seq)? else {
                return Ok(Err(no_such_entry(seq)));
            };
            let hash = entry.text_hash;
            let is = "SELECT state FROM words WHERE hash=?1";
            let is: Option<String> = page.tx.query_row(is, [&hash], |r| r.get(0)).optional()?;
            let sql = match (is.as_deref(), state) {
                (None, _) => return Ok(Err(Refusal::parameter("seq", "this entry has no words"))),
                (Some("deleted"), "deleted") => return Ok(Ok(())),
                (Some("deleted"), _) => return Ok(Err(Refusal::parameter("action", "these words were deleted"))),
                (_, "deleted") => "UPDATE words SET state=?2,value=NULL,salt=NULL WHERE hash=?1",
                _ => "UPDATE words SET state=?2 WHERE hash=?1",
            };
            page.tx.execute(sql, params![hash, state])?;
            Ok(Ok(()))
        })?;
        told!(decided);
        let cleared = (state == "deleted").then(|| self.forget());
        Ok(Ok(json!({"seq": seq, "state": state, "cleared": cleared})))
    }

    /// Number of entries and the newest hash, for the owner to note down.
    pub fn newest(&self) -> Result<(u64, String)> {
        let last = "SELECT seq,hash FROM entry ORDER BY seq DESC LIMIT 1";
        let last = self.reader()?.query_row(last, [], |r| Ok((r.get(0)?, hex(&r.get::<_, Vec<u8>>(1)?)))).optional()?;
        Ok(last.unwrap_or_else(|| (0, blake3::hash(FIRST.as_bytes()).to_hex().to_string())))
    }

    // -------------------------------------------------------------- what became of the specimens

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
const NOT_FINISHED: usize = ANSWERS.len() - 1;

/// Answers of the watches of a world.
#[derive(Default)]
struct WatchCounts {
    all: Counts,
    /// Of the bodies that the lot found among all that were awake, each once. Only these say something
    /// about all living bodies: in a place that somebody chose there may be a single one.
    by_lot: Counts,
    /// Both by the days from `since` on.
    days: BTreeMap<String, (Counts, Counts)>,
}

impl WatchCounts {
    fn of(db: &Connection, key: &str, since: &str) -> Result<Self> {
        // The plus lets the index of the answers find each one: a plain column would ask for whole
        // numbers, which that index does not promise.
        let mut s = db.prepare_cached(
            "SELECT o.organism,json_extract(o.body,'$.drawn_in_cell') IS NULL,o.utc,a.utc,json_extract(a.body,'$.answer'),
             COALESCE(json_extract(a.body,'$.late'),0)
             FROM entry o LEFT JOIN entry a INDEXED BY entry_answer ON a.kind='watch' AND json_extract(a.body,'$.stage')='answered'
             AND json_extract(a.body,'$.opened_seq')=+o.seq
             WHERE o.world_key=?1 AND o.kind='watch' AND json_extract(o.body,'$.stage')='opened' ORDER BY o.seq",
        )?;
        let late = utc(SystemTime::now() - WATCH_OPEN);
        let mut out = Self::default();
        // By body: the answer that counts, the first in the order of `ANSWERS`, and its day.
        let mut bodies = BTreeMap::<i64, (usize, String)>::new();
        let mut rows = s.query([key])?;
        while let Some(r) = rows.next()? {
            let (body, from_all): (i64, bool) = (r.get(0)?, r.get(1)?);
            let (opened, answered, answer): (String, Option<String>, Option<String>) = (r.get(2)?, r.get(3)?, r.get(4)?);
            let (utc, k) = match answer.filter(|_| !matches!(r.get(5), Ok(true))) {
                Some(answer) => (answered.unwrap_or_default(), ANSWERS.iter().position(|a| *a == answer)),
                // One that is still open does not count yet.
                None => (opened.clone(), (opened <= late).then_some(NOT_FINISHED)),
            };
            let Some(k) = k else { continue };
            let day = utc.get(..10).unwrap_or_default().to_string();
            out.all[k] += 1;
            if day.as_str() >= since {
                out.days.entry(day.clone()).or_default().0[k] += 1;
            }
            if from_all && bodies.get(&body).is_none_or(|b| k < b.0) {
                bodies.insert(body, (k, day));
            }
        }
        for (k, day) in bodies.into_values() {
            out.by_lot[k] += 1;
            if day.as_str() >= since {
                out.days.entry(day).or_default().1[k] += 1;
            }
        }
        Ok(out)
    }
}

fn counts_json(counts: &Counts) -> Value {
    let named = ANSWERS.iter().zip(counts).map(|(k, n)| (k.to_string(), json!(n)));
    named.collect::<Map<_, _>>().into()
}

fn today() -> String {
    utc(SystemTime::now())[..10].into()
}

fn place(cell: u64) -> Result<(), Refusal> {
    match cell < CELLS as u64 {
        true => Ok(()),
        false => Err(Refusal::parameter("cell", format!("it is a whole number from 0 to {}", CELLS - 1))),
    }
}

/// Visits of a place and the time of the last one.
fn visits_of(db: &Connection, key: &str, cell: u64) -> Result<Option<(u64, String)>> {
    let sql = "SELECT visits,last_utc FROM look_place WHERE world_key=?1 AND cell=?2";
    Ok(db.query_row(sql, params![key, cell], |r| Ok((r.get(0)?, r.get(1)?))).optional()?)
}

type WordsRow = (Option<Vec<u8>>, Option<String>, Option<String>);

/// Salt, value and state of the words, behind the columns of an entry.
fn words_of(r: &Row) -> rusqlite::Result<WordsRow> {
    Ok((r.get(12)?, r.get(13)?, r.get(14)?))
}

/// Whether the specimen that an entry tells of is there, and is the one that was kept.
fn specimen_fits(db: &Connection, e: &Entry) -> Result<bool> {
    let sql = "SELECT number,world_key,organism,birth_tick,digest,data FROM specimen WHERE seq=?1";
    let row = db.prepare_cached(sql)?.query_row([e.seq], |r| {
        let read = || -> rusqlite::Result<(u64, String, i64, u64, Vec<u8>, String)> {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?))
        };
        Ok(read().ok())
    });
    let Some((number, key, organism, birth_tick, digest, data)) = row.optional()?.flatten() else {
        return Ok(false);
    };
    let read = |text: &str| serde_json::from_str::<Value>(text).unwrap_or_default();
    let (body, own) = (read(&e.body), read(&data));
    Ok(blake3::hash(data.as_bytes()).as_bytes()[..] == digest[..]
        && body["digest"] == hex(&digest)
        && body["number"] == number
        && e.world_key.as_deref() == Some(&*key)
        && e.organism == Some(organism as u64)
        && (own["world_key"] == *key && own["organism"] == organism as u64 && own["birth_tick"] == birth_tick)
        && own["tick"].as_u64() == e.tick)
}

/// Whether the way that the answer to a watch tells of is there and is the measured one.
fn way_fits(db: &Connection, e: &Entry, ways: &mut u64) -> Result<bool> {
    let body: Value = serde_json::from_str(&e.body).unwrap_or_default();
    let Some(hash) = body["track"].as_str() else {
        return Ok(true);
    };
    *ways += 1;
    let sql = "SELECT data FROM track WHERE seq=?1";
    let row = db.prepare_cached(sql)?.query_row([body["opened_seq"].as_u64()], |r| Ok(r.get::<_, Vec<u8>>(0).ok()));
    Ok(row.optional()?.flatten().is_some_and(|way| blake3::hash(&way).to_hex().as_str() == hash))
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

/// What only one of the two entries of a watch has, or only a newer one.
const OF_A_WATCH: [&str; 7] = ["track", "late", "candidates", "drawn_in_cell", "secret_seq", "value", "index"];

/// The body of an entry with every key of its kind, null where it says nothing.
fn data_of(e: &Entry) -> Value {
    let mut data = serde_json::from_str::<Value>(&e.body).unwrap_or(Value::Null);
    if let (Some(watch), true) = (data.as_object_mut(), e.kind == "watch") {
        for key in OF_A_WATCH {
            watch.entry(key).or_insert(Value::Null);
        }
        if watch["stage"] == "answered" {
            // The entry says so only when it is.
            watch.insert("late".into(), (watch["late"] == true).into());
        }
        if watch["own_mm"].is_null() {
            watch.insert("disagree".into(), Value::Null);
        }
    }
    data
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
            "data": data_of(&e)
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
        // What nobody sees is not there: neither alone nor behind words that everybody sees.
        for unseen in ["\u{200b}", "\u{2800}\u{2800}", "\u{3164}", "\u{200e}\u{200f}\u{61c}", "\u{feff}\u{ad}", "\u{200d}\u{fe0f}"] {
            assert!(words(unseen, unseen, unseen).unwrap().is_none(), "{unseen:?}");
        }
        let hidden: String = "call 555".chars().map(|c| char::from_u32(0xe0000 + c as u32).unwrap()).collect();
        let seen = |text: &str| -> Value { serde_json::from_str(&words("", text, "").unwrap().unwrap().value).unwrap() };
        assert_eq!(seen(&format!("nice fish{hidden}"))["text"], "nice fish");
        assert_eq!(seen("a\u{200b}b\u{200d}\u{200d}c")["text"], "a b  c");
        // Signs that belong to a script or to an emoji stay.
        for whole in ["\u{1f469}\u{200d}\u{1f52c}", "\u{2764}\u{fe0f}\u{200d}\u{1f525}", "\u{646}\u{645}\u{6cc}\u{200c}\u{62f}\u{627}\u{646}\u{645}", "\u{2600}\u{fe0f}"] {
            assert_eq!(seen(whole)["text"], whole);
        }
        // The same words twice cannot be told by their hash.
        assert_ne!(chance::<16>(), chance::<16>());
    }

    /// Everybody can check a draw once its day is over, also when nobody was there to end the day.
    #[test]
    fn the_draws_of_a_day_can_be_checked_when_it_is_over() {
        let dir = std::env::temp_dir().join(format!("gns-lot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("people.sqlite");
        let view = View::new(sim_world::World::new(812).unwrap(), 0);
        let origin = Origin::new(0, 812, &"ab".repeat(32), 0, SystemTime::now());
        let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
        let draw = |log: &People, n: u8| {
            let who = Author::of(&format!("{n:02x}").repeat(32)).unwrap();
            log.open_watch(&here, &who, None).unwrap().unwrap().1["draw"].clone()
        };
        let draws = |log: &People| {
            let found = log.check(&Stop::default()).unwrap().unwrap();
            (found["holds"].clone(), found["draws"].clone())
        };
        let lots = |log: &People| -> Vec<Value> {
            let ask = Pages { before: FROM_THE_NEWEST, limit: 99, kinds: vec!["lot".into()], world_key: None };
            let page = log.log(&ask, None).unwrap().unwrap();
            page["entries"].as_array().unwrap().iter().rev().map(|e| e["data"].clone()).collect()
        };
        let script = |file: &Path| {
            let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/check_log.py");
            let out = std::process::Command::new("python3").arg(script).arg(file).output().ok()?;
            Some(String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr))
        };
        let log = People::open(&file);
        let before = draw(&log, 1);
        assert_eq!(draw(&log, 2)["secret_seq"], before["secret_seq"], "one secret serves the whole day");
        drop(log);
        // The server was away for a week, and the clock is right again.
        let log = People::open(&file);
        let days = ["2099-01-08", "2099-01-08", "2099-01-07"];
        days.iter().for_each(|day| log.begin_day(day).unwrap());
        let two = lots(&log);
        assert_eq!((two.len(), &two[1]["day_utc"], &two[1]["ended"]["seq"]), (2, &json!(days[0]), &before["secret_seq"]));
        let secret = two[1]["ended"]["secret"].as_str().unwrap().to_string();
        assert_eq!(blake3::hash(secret.as_bytes()).to_hex().as_str(), before["secret_hash"]);
        assert_ne!(two[0]["secret_hash"], two[1]["secret_hash"]);
        // Now anybody gets the body that the lot fell on, from the secret and the entry alone.
        let (seq, n) = (before["seq"].as_u64().unwrap(), before["candidates"].as_u64().unwrap() as usize);
        let (value, index) = watch::draw(&secret, seq, 0, n);
        assert_eq!((json!(format!("{value:016x}")), json!(index)), (before["value"].clone(), before["index"].clone()));
        draw(&log, 3);
        assert_eq!(draws(&log), (json!(true), json!({"checked": 2, "waiting": 1, "lost": 0})));
        log.close();
        if let Some(said) = script(&file) {
            assert!(said.contains("The log holds.") && said.contains("2 draws checked, 1 "), "{said}");
        }
        // Someone who gave out another body than the lot, or another secret than the promised one, and
        // put the hashes of the chain right again.
        for (what, sql, bad) in [
            ("index", "UPDATE entry SET body=json_set(body,'$.index',json_extract(body,'$.index')+1) WHERE seq=3", 3),
            ("value", "UPDATE entry SET body=json_set(body,'$.value','0123456789abcdef') WHERE seq=2", 2),
            ("day", "UPDATE entry SET body=json_set(body,'$.secret_seq',4) WHERE seq=2", 2),
            ("later day", "UPDATE entry SET body=json_set(body,'$.secret_seq',1) WHERE seq=5", 5),
            ("secret", "UPDATE entry SET body=replace(body,'\"secret\":\"','\"secret\":\"0') WHERE seq=4", 4),
            ("end", "UPDATE entry SET body=json_set(body,'$.ended',null) WHERE seq=4", 4),
        ] {
            let changed = dir.join(format!("{what}.sqlite"));
            std::fs::copy(&file, &changed).unwrap();
            let db = Connection::open(&changed).unwrap();
            db.execute_batch("DROP TRIGGER entry_is_not_changed").unwrap();
            assert_eq!(db.execute(sql, []).unwrap(), 1, "{what}");
            let mut prev = blake3::hash(FIRST.as_bytes()).as_bytes().to_vec();
            for seq in 1..=5 {
                let mut e = one(&db, seq).unwrap().unwrap();
                e.body = canonical(&serde_json::from_str(&e.body).unwrap());
                e.prev = prev;
                e.hash = e.hashed().to_vec();
                db.execute("UPDATE entry SET body=?2,prev=?3,hash=?4 WHERE seq=?1", params![seq, e.body, e.prev, e.hash]).unwrap();
                prev = e.hash;
            }
            drop(db);
            let found = People::open(&changed).check(&Stop::default()).unwrap().unwrap();
            assert_eq!((&found["holds"], &found["first_bad_seq"]), (&json!(false), &json!(bad)), "{what}");
            if let Some(said) = script(&changed) {
                assert!(said.contains(&format!("entry {bad}: ")) && said.contains("The log does not hold."), "{what}: {said}");
            }
        }
        // A secret that is lost is said to be lost, and never made up.
        let db = Connection::open(&file).unwrap();
        db.execute("DELETE FROM secret", []).unwrap();
        drop(db);
        let log = People::open(&file);
        log.begin_day(days[0]).unwrap();
        assert_eq!(lots(&log)[2]["ended"]["secret"], Value::Null);
        assert_eq!(draws(&log), (json!(true), json!({"checked": 2, "waiting": 0, "lost": 1})));
        log.close();
        std::fs::remove_dir_all(&dir).unwrap();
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
