//! The world through time: a row every 2,048 ticks with counts and families, what happened to the
//! whole world, and what changed since somebody was last here.
//!
//! The simulation thread copies what a row is counted from; the thread that writes the record counts.
use crate::{
    history::History,
    jobs::Stop,
    record::{put, take, whereabouts, Origin, Reader, Records, Reply, Whereabouts, AWAKE_TICKS, CAUSES},
    refusal::{Refusal, Why},
};
use anyhow::{ensure, Result};
use rusqlite::{params, Connection, OptionalExtension, Row, Transaction};
use serde_json::{json, Value};
use sim_world::World;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

/// Ticks between two rows. They stand at its multiples, so two worlds have rows at the same ticks.
pub const EVERY: u64 = 2048;
/// Families that get a curve of their own.
const FAMILIES: usize = 7;
/// Survivors that are named.
const LINES: usize = 256;
/// Most births between a visit and now that are followed: 8 bytes each, a few seconds.
const BIRTHS_MAX: u64 = 1 << 24;
/// An answer about a visit is given again for so long.
const SINCE_KEPT: Duration = Duration::from_secs(60);

// ------------------------------------------------------------------ writing

/// What a row is counted from, as it lies in the memory of the simulation.
pub(crate) struct Census {
    tick: u64,
    /// Id and number of parts of everybody awake.
    awake: Vec<(u64, u16)>,
    dormant: u64,
    /// Since tick 0 of the world.
    births: u64,
    deaths: u64,
    vent_cells: u64,
    temperature_k: f64,
    sea_level_m: f64,
    events: Vec<Event>,
}

type Event = (&'static str, u64, u16);

/// Impacts and eruptions of the state, each with its first tick and its place.
fn events_of(w: &World) -> Vec<Event> {
    let active = w.geo.events.active.iter();
    let named = active.map(|e| match e.kind {
        sim_geo::events::EventKind::Impact => ("impact", e.start_tick, e.site),
        sim_geo::events::EventKind::Lip => ("great_eruption", e.start_tick, e.site),
    });
    named.collect()
}

impl Census {
    /// Memory it takes, about.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.awake[..]) + 128
    }

    pub fn of(w: &World) -> Self {
        let organisms = w.life.organisms.iter();
        Self {
            tick: w.tick,
            awake: organisms.map(|o| (o.id, o.nodes as u16)).collect(),
            dormant: w.life.spores.len() as u64,
            births: w.life.births,
            deaths: w.life.deaths,
            vent_cells: w.life.abiogenesis_events,
            temperature_k: w.geo.temperature_k(),
            sea_level_m: w.geo.sea_level_m(w.tick),
            events: events_of(w),
        }
    }

    /// Stores the row. Whoever is awake must be in the table of births already.
    pub fn count(&self, tx: &Transaction, world: u32) -> Result<()> {
        let there = "SELECT 1 FROM series WHERE world=?1 AND tick=?2";
        if tx.prepare_cached(there)?.exists(params![world, self.tick])? {
            return Ok(());
        }
        let mut families = BTreeMap::<u64, u64>::new();
        let mut root = tx.prepare_cached("SELECT root FROM births WHERE world=?1 AND id=?2")?;
        for &(id, _) in &self.awake {
            let first = root
                .query_row(params![world, id as i64], |r| r.get::<_, i64>(0))
                .optional()?;
            *families
                .entry(first.map_or(id, |r| r as u64))
                .or_default() += 1;
        }
        let (mut blob, mut before) = (vec![], 0);
        for (id, living) in families {
            put(&mut blob, id - before);
            put(&mut blob, living);
            before = id;
        }
        let mut nodes: Vec<u16> = self.awake.iter().map(|a| a.1).collect();
        nodes.sort_unstable();
        let middle = nodes.len().checked_sub(1).map(|last| {
            let two = [nodes[last / 2], nodes[last.div_ceil(2)]];
            f64::from(two[0]).midpoint(two[1].into())
        });
        tx.prepare_cached("INSERT INTO series VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)")?
            .execute(params![
                world,
                self.tick,
                self.awake.len() as i64,
                self.dormant,
                self.births,
                self.deaths,
                self.vent_cells,
                nodes.last(),
                middle,
                self.temperature_k,
                self.sea_level_m,
                blob
            ])?;
        for (kind, tick, cell) in &self.events {
            tx.prepare_cached("INSERT OR IGNORE INTO events VALUES(?1,?2,?3,?4,0)")?
                .execute(params![world, kind, tick, cell])?;
        }
        Ok(())
    }
}

/// What the first state of a world already went through. Nothing in the engine starts an impact, an
/// eruption or a weaker sun by itself, so what is there at the first tick was made by people.
pub(crate) fn write_first_events(
    db: &Connection,
    world: u32,
    start: &World,
    virus: bool,
) -> Result<()> {
    let mut add = db.prepare("INSERT OR IGNORE INTO events VALUES(?1,?2,?3,?4,1)")?;
    for (kind, tick, cell) in events_of(start) {
        add.execute(params![world, kind, tick, Some(cell)])?;
    }
    if start.geo.solar_factor < 1.0 {
        add.execute(params![world, "less_light", start.tick, None::<u16>])?;
    }
    if virus {
        add.execute(params![world, "virus_released", start.tick, None::<u16>])?;
    }
    Ok(())
}

// ------------------------------------------------------------------ reading

/// How many bodies awake at a tick come from each ancestor at the first tick of the record.
fn read_families(mut blob: &[u8]) -> Result<Vec<(u64, u64)>> {
    let (mut out, mut id) = (vec![], 0);
    while !blob.is_empty() {
        id += take(&mut blob)?;
        out.push((id, take(&mut blob)?));
    }
    Ok(out)
}

fn round(x: f64, digits: i32) -> f64 {
    let unit = 10f64.powi(digits);
    (x * unit).round() / unit
}

/// Shares of the families added up over the rows so far, by world: the last row and the sums.
pub(crate) type Shares = BTreeMap<u32, (u64, BTreeMap<u64, f64>)>;
/// Answers about visits: world, tick and followed ids.
pub(crate) type Sinces = BTreeMap<(u32, u64, Vec<u64>), (Instant, Value)>;

/// Which rows are asked for.
pub struct Pages {
    pub from: u64,
    pub limit: u64,
}

impl Reader {
    /// The part of the newest row at or before `tick` that `/api/since` repeats, with the exact
    /// `total` of that tick.
    fn row_before(&self, world: u32, tick: u64, total: u64) -> Result<Value> {
        let sql = "SELECT tick,living,dormant,nodes_median FROM series
                   WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1";
        Ok(self.db.query_row(sql, params![world, tick], |r| {
            Ok(json!({
                "total": total,
                "row_tick": r.get::<_, u64>(0)?,
                "living": r.get::<_, u64>(1)?,
                "dormant": r.get::<_, u64>(2)?,
                "nodes_median": r.get::<_, Option<f64>>(3)?
            }))
        })?)
    }

    /// The first id that was given after `tick`. Ids rise with the births.
    pub(crate) fn first_id_after(&self, world: u32, tick: u64) -> Result<u64> {
        let last = "SELECT COALESCE(MAX(id),0) FROM births WHERE world=?1";
        let last: i64 = self.db.query_row(last, [world], |r| r.get(0))?;
        let mut next = self
            .db
            .prepare("SELECT id,tick FROM births WHERE world=?1 AND id>=?2 ORDER BY id LIMIT 1")?;
        let (mut low, mut high) = (1, last as u64 + 1);
        while low < high {
            let middle = low.midpoint(high);
            let (id, born): (i64, u64) =
                next.query_row(params![world, middle as i64], |r| Ok((r.get(0)?, r.get(1)?)))?;
            if born > tick {
                high = middle;
            } else {
                low = id as u64 + 1;
            }
        }
        Ok(low)
    }

    /// The two looks between which an organism woke, when the second one came after `tick`. The record
    /// looks every `AWAKE_TICKS` at who is awake, so the first look may lie before `tick`: then the
    /// waking may too.
    fn woke_after(&self, world: u32, id: u64, tick: u64) -> Result<Option<[u64; 2]>> {
        let last = self
            .db
            .prepare_cached("SELECT MAX(tick) FROM woke WHERE world=?1 AND id=?2 AND tick>?3")?
            .query_row(params![world, id as i64, tick], |r| r.get::<_, Option<u64>>(0))?;
        Ok(last.map(|look| [look.saturating_sub(AWAKE_TICKS), look]))
    }

    /// Descendants of up to 16 organisms: one bit for each of them, for every id from the oldest on.
    /// The bit of an organism is also set for itself.
    fn families(&self, world: u32, ids: &[u64]) -> Result<(u64, Vec<u16>)> {
        let Some(&first) = ids.iter().min() else {
            return Ok((0, vec![]));
        };
        let last = "SELECT COALESCE(MAX(id),0) FROM births WHERE world=?1";
        let last: i64 = self.db.query_row(last, [world], |r| r.get(0))?;
        let mut bits = vec![0u16; (last as u64 + 1).saturating_sub(first) as usize];
        for (k, id) in ids.iter().enumerate() {
            if let Some(b) = bits.get_mut((id - first) as usize) {
                *b |= 1 << k;
            }
        }
        let mut s = self.db.prepare(
            "SELECT id,first_parent,second_parent FROM births WHERE world=?1 AND id>?2 AND id<=?3 ORDER BY id",
        )?;
        let mut rows = s.query(params![world, first as i64, last])?;
        while let Some(r) = rows.next()? {
            let parent = |k: usize| -> Result<u16> {
                let id = r.get::<_, Option<i64>>(k)?.unwrap_or(0) as u64;
                let at = id.checked_sub(first);
                Ok(at.map_or(0, |at| bits.get(at as usize).copied().unwrap_or(0)))
            };
            let both = parent(1)? | parent(2)?;
            if both != 0 {
                bits[(r.get::<_, i64>(0)? as u64 - first) as usize] |= both;
            }
        }
        Ok((first, bits))
    }
}

impl Records {
    /// `/api/series`: what was counted every 2,048 ticks, and all events of the world.
    pub fn series(&self, world: u32, origin: &Origin, tick: u64, ask: &Pages) -> Reply {
        let reader = self.reader(world, tick)?;
        if ask.from > tick {
            return Ok(Err(ahead(ask.from, tick)));
        }
        let before = "SELECT births,deaths FROM series WHERE world=?1 AND tick<?2 ORDER BY tick DESC LIMIT 1";
        let mut before: Option<(u64, u64)> = reader
            .db
            .query_row(before, params![world, ask.from], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        let mut s = reader.db.prepare(
            "SELECT tick,births,deaths,living,dormant,nodes_max,nodes_median,temperature_k,sea_level_m,families
             FROM series WHERE world=?1 AND tick>=?2 AND tick<=?3 ORDER BY tick LIMIT ?4",
        )?;
        let mut found = s.query(params![world, ask.from, tick, ask.limit + 1])?;
        let (mut rows, mut next) = (vec![], None);
        while let Some(r) = found.next()? {
            let at: u64 = r.get(0)?;
            if rows.len() as u64 == ask.limit {
                next = Some(at);
                break;
            }
            let (births, deaths, living): (u64, u64, u64) = (r.get(1)?, r.get(2)?, r.get(3)?);
            let largest = read_families(r.get_ref(9)?.as_blob()?)?
                .into_iter()
                .map(|f| f.1)
                .max();
            rows.push(json!({
                "tick": at,
                "living": living,
                "dormant": r.get::<_, u64>(4)?,
                "births": before.map(|b| births - b.0),
                "deaths": before.map(|b| deaths - b.1),
                "nodes_max": r.get::<_, Option<u64>>(5)?,
                "nodes_median": r.get::<_, Option<f64>>(6)?,
                "largest_family_share": largest.map(|n| round(n as f64 / living as f64, 4)),
                "temperature_k": round(r.get(7)?, 3),
                "sea_level_m": round(r.get(8)?, 4)
            }));
            before = Some((births, deaths));
        }
        Ok(Ok(json!({
            "world": world,
            "world_key": origin.key,
            "tick": tick,
            "record_from_tick": origin.start_tick,
            "every_ticks": EVERY,
            "rows": rows,
            "next_from": next,
            "events": self.events(&reader, world, tick)?
        })))
    }

    fn events(&self, reader: &Reader, world: u32, tick: u64) -> Result<Vec<Value>> {
        let mut s = reader
            .db
            .prepare("SELECT kind,tick,cell,by_people FROM events WHERE world=?1 AND tick<=?2")?;
        let own = s.query_map(params![world, tick], |r| {
            Ok((r.get(1)?, r.get(0)?, r.get(2)?, r.get(3)?))
        })?;
        let mut all: Vec<(u64, String, Option<u64>, bool)> = own.collect::<rusqlite::Result<_>>()?;
        let probes = History::reader(&self.history)?.changes(world, 0, tick)?;
        all.extend(
            probes
                .into_iter()
                .map(|c| (c.tick, "field_probe".into(), Some(c.cell as u64), true)),
        );
        all.sort();
        let named = all.into_iter().map(|(tick, kind, cell, by_people)| {
            json!({"kind": kind, "tick": tick, "cell": cell, "by_people": by_people})
        });
        Ok(named.collect())
    }

    /// `/api/shares`: the living by their ancestor at the first tick of the record, by first parent.
    pub fn shares(&self, world: u32, origin: &Origin, tick: u64, ask: &Pages) -> Reply {
        let reader = self.reader(world, tick)?;
        if ask.from > tick {
            return Ok(Err(ahead(ask.from, tick)));
        }
        let rows = "SELECT tick,living,families FROM series
                    WHERE world=?1 AND tick>=?2 AND tick<=?3 ORDER BY tick LIMIT ?4";
        let read = |r: &Row| -> Result<(u64, u64, Vec<(u64, u64)>)> {
            let families = read_families(r.get_ref(2)?.as_blob()?)?;
            Ok((r.get(0)?, r.get(1)?, families))
        };
        // The curves are the same on every page, so they are chosen by all rows so far.
        let mut largest: Vec<(u64, f64)> = {
            let mut kept = self.shares.lock().unwrap_or_else(|e| e.into_inner());
            let (next, sums) = kept.entry(world).or_default();
            let mut s = reader.db.prepare(rows)?;
            let mut new = s.query(params![world, *next, tick, i64::MAX])?;
            while let Some(r) = new.next()? {
                let (at, living, families) = read(r)?;
                for (id, n) in families {
                    *sums.entry(id).or_default() += n as f64 / living as f64;
                }
                *next = at + 1;
            }
            sums.iter().map(|(&id, &sum)| (id, sum)).collect()
        };
        largest.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        largest.truncate(FAMILIES);
        let founders = origin.start_tick == 0;
        let named = largest.iter().map(
            |&(id, _)| json!({"id": id, "founder_number": founders.then_some(id)}),
        );
        let named: Vec<Value> = named.collect();

        let mut s = reader.db.prepare(rows)?;
        let mut found = s.query(params![world, ask.from, tick, ask.limit + 1])?;
        let (mut page, mut next) = (vec![], None);
        while let Some(r) = found.next()? {
            let (at, living, families) = read(r)?;
            if page.len() as u64 == ask.limit {
                next = Some(at);
                break;
            }
            let of = |id: u64| {
                let at = families.binary_search_by_key(&id, |f| f.0);
                at.map_or(0.0, |k| round(families[k].1 as f64 / living as f64, 4))
            };
            let shares: Vec<f64> = largest.iter().map(|&(id, _)| of(id)).collect();
            let others = match living {
                0 => 0.0,
                _ => round((1.0 - shares.iter().sum::<f64>()).max(0.0), 4),
            };
            page.push(json!({"tick": at, "living": living, "shares": shares, "others": others}));
        }
        let newest = "SELECT families FROM series WHERE world=?1 AND tick<=?2 ORDER BY tick DESC LIMIT 1";
        let newest: Vec<u8> = reader
            .db
            .query_row(newest, params![world, tick], |r| r.get(0))?;
        let count = "SELECT start_count FROM world WHERE id=?1";
        let count: u64 = reader.db.query_row(count, [world], |r| r.get(0))?;
        Ok(Ok(json!({
            "world": world,
            "world_key": origin.key,
            "tick": tick,
            "base_tick": origin.start_tick,
            "base_count": count,
            "base_is_founders": founders,
            "base_left": read_families(&newest)?.len(),
            "families": named,
            "rows": page,
            "next_from": next
        })))
    }

    /// `/api/since`: what changed after tick `from`, seen from the committed state `now`.
    pub fn since(
        &self,
        world: u32,
        origin: &Origin,
        now: &World,
        from: u64,
        ids: &[u64],
        stop: &Stop,
    ) -> Reply {
        let question = (world, from, ids.to_vec());
        {
            let mut kept = self.sinces.lock().unwrap_or_else(|e| e.into_inner());
            kept.retain(|_, (at, _)| at.elapsed() < SINCE_KEPT);
            if let Some((_, answer)) = kept.get(&question) {
                return Ok(Ok(answer.clone()));
            }
        }
        let reader = self.reader(world, now.tick)?;
        if from > now.tick {
            return Ok(Err(ahead(from, now.tick)));
        }
        if from < origin.start_tick {
            let start = origin.start_tick;
            return Ok(Err(
                Refusal::new(Why::before_record).with("from_tick", start)
            ));
        }
        let known = reader.deaths_from(world)?;
        if from < known {
            return Ok(Err(
                Refusal::new(Why::deaths_not_recorded).with("from_tick", known)
            ));
        }
        let (first, end) = (
            reader.first_id_after(world, from)?,
            reader.first_id_after(world, now.tick)?,
        );
        let then = Changes::then(&reader, world, now, from, first)?;
        // Bodies of the visit descend from each other, so their own births are needed too.
        let start = then.first().map_or(first, |id| *id);
        if end - start > BIRTHS_MAX {
            let why = format!("more than {BIRTHS_MAX} births lie between its oldest body and now");
            return Ok(Err(Refusal::parameter("tick", why)));
        }
        let Changes {
            mut tree,
            born,
            causes,
            died,
        } = Changes::read(&reader, world, now, from, (start, first, end), &then)?;
        stop.check()?;
        let (left, lines) = tree.survivors(stop)?;
        let lines: Vec<Value> = lines
            .into_iter()
            .map(|(k, count)| json!({"id": then[k], "itself": tree.is_here(k), "now": count}))
            .collect();
        let total = now.life.organisms.len() + now.life.spores.len();
        let answer = json!({
            "world": world,
            "world_key": origin.key,
            "tick": now.tick,
            "from_tick": from,
            "born": born,
            "died": died,
            "causes": causes,
            "then": reader.row_before(world, from, then.len() as u64)?,
            "now": reader.row_before(world, now.tick, total as u64)?,
            "survivors": {"left": left, "lines": lines},
            "followed": followed(&reader, world, now, from, ids, &then)?
        });
        let mut kept = self.sinces.lock().unwrap_or_else(|e| e.into_inner());
        kept.insert(question, (Instant::now(), answer.clone()));
        Ok(Ok(answer))
    }
}

fn ahead(tick: u64, now: u64) -> Refusal {
    Refusal::new(Why::tick_ahead)
        .with("tick", tick)
        .with("now", now)
}

/// What became of the organisms that a visitor kept or followed. `then`: everybody at the visit.
fn followed(
    reader: &Reader,
    world: u32,
    now: &World,
    from: u64,
    ids: &[u64],
    then: &[u64],
) -> Result<Vec<Value>> {
    let mut asked = vec![];
    for &id in ids {
        if reader.birth(world, id)?.is_some_and(|b| b.tick <= now.tick) {
            asked.push(id);
        }
    }
    let (first, bits) = reader.families(world, &asked)?;
    // Descendants of the `k`th among some bodies.
    let count = |k: usize, some: &mut dyn Iterator<Item = u64>| {
        some.filter(|&id| id > asked[k])
            .filter(|&id| bits.get((id - first) as usize).is_some_and(|b| b >> k & 1 == 1))
            .count() as u64
    };
    let mut out = vec![];
    for (k, &id) in asked.iter().enumerate() {
        let mut woke = None;
        let living = count(k, &mut now.life.organisms.iter().map(|o| o.id));
        let dormant = count(k, &mut now.life.spores.iter().map(|s| s.id));
        let (state, death, itself) = match whereabouts(now, id) {
            Whereabouts::Awake(_) => {
                woke = reader.woke_after(world, id, from)?;
                ("awake", None, woke.is_some())
            }
            Whereabouts::Dormant(_, since) => ("dormant", None, since > from),
            // Every death after `from` is on record.
            Whereabouts::Gone => match reader.death(world, id)? {
                Some((tick, cause, _)) => ("dead", Some((Some(tick), cause)), tick > from),
                None => ("dead", Some((None, "not_recorded")), false),
            },
        };
        let gone = living + dormant == 0;
        let lost = gone && count(k, &mut then.iter().copied()) > 0;
        out.push(json!({
            "id": id,
            "state": state,
            "changed": itself || lost,
            "woke_between": woke,
            "death": death.map(|(tick, cause)| json!({"tick": tick, "cause": cause})),
            "descendants": {"living": living, "dormant": dormant, "at_tick": now.tick},
            "line_ended": death.is_some() && gone
        }));
    }
    Ok(out)
}

// ------------------------------------------------------------------ who is left

/// Births and deaths after a visit.
struct Changes {
    tree: Tree,
    born: u64,
    causes: Vec<Value>,
    died: u64,
}

impl Changes {
    /// Everybody who was awake or dormant at the visit, by rising id. `first`: the first id after it.
    fn then(reader: &Reader, world: u32, now: &World, from: u64, first: u64) -> Result<Vec<u64>> {
        let mut then: Vec<u64> = everybody(now).filter(|&id| id < first).collect();
        let mut s = reader
            .db
            .prepare("SELECT id FROM deaths WHERE world=?1 AND tick>?2 AND tick<=?3 AND id<?4")?;
        let mut rows = s.query(params![world, from, now.tick, first as i64])?;
        while let Some(r) = rows.next()? {
            then.push(r.get::<_, i64>(0)? as u64);
        }
        then.sort_unstable();
        Ok(then)
    }

    /// `start`, `first` and `end`: the oldest id of the visit, the first after it and the first after
    /// `now`.
    fn read(
        reader: &Reader,
        world: u32,
        now: &World,
        from: u64,
        (start, first, end): (u64, u64, u64),
        then: &[u64],
    ) -> Result<Self> {
        let mut s = reader.db.prepare(
            "SELECT cause,COUNT(*) FROM deaths WHERE world=?1 AND tick>?2 AND tick<=?3 GROUP BY cause",
        )?;
        let counted = s.query_map(params![world, from, now.tick], |r| {
            Ok((r.get::<_, u64>(1)?, r.get::<_, usize>(0)?))
        })?;
        let mut counted: Vec<(u64, usize)> = counted.collect::<rusqlite::Result<_>>()?;
        counted.sort_by_key(|&(n, cause)| (std::cmp::Reverse(n), CAUSES.get(cause).map(|c| c.1)));
        let died = counted.iter().map(|c| c.0).sum();
        let causes = counted
            .into_iter()
            .map(|(n, c)| json!({"cause": CAUSES.get(c).map(|c| c.1), "count": n}));

        let bodies = (end - start) as usize;
        let mut tree = Tree {
            parents: vec![[NONE; 2]; bodies],
            here: vec![false; bodies],
            then: then.iter().map(|id| (id - start) as u32).collect(),
        };
        for id in everybody(now).filter(|&id| id >= start) {
            tree.here[(id - start) as usize] = true;
        }
        let mut born = 0;
        let mut s = reader.db.prepare(
            "SELECT id,first_parent,second_parent FROM births WHERE world=?1 AND id>=?2 AND id<?3 ORDER BY id",
        )?;
        let mut rows = s.query(params![world, start as i64, end as i64])?;
        while let Some(r) = rows.next()? {
            let child = r.get::<_, i64>(0)? as u64;
            let parent = |k: usize| -> Result<u32> {
                let id = r.get::<_, Option<i64>>(k)?.unwrap_or(0) as u64;
                let gone = child >= first && id != 0 && id < first && then.binary_search(&id).is_err();
                ensure!(!gone, "organism {id} has a child after its death");
                Ok(id.checked_sub(start).map_or(NONE, |place| place as u32))
            };
            let (a, b) = (parent(1)?, parent(2)?);
            tree.parents[(child - start) as usize] = [a, if a == b { NONE } else { b }];
            born += u64::from(child >= first);
        }
        ensure!(
            then.len() as u64 + born - died == everybody(now).count() as u64,
            "births and deaths after tick {from} do not lead to the bodies of tick {}",
            now.tick
        );
        Ok(Self {
            tree,
            born,
            causes: causes.collect(),
            died,
        })
    }
}

/// Ids of all bodies, awake and dormant.
fn everybody(w: &World) -> impl Iterator<Item = u64> + '_ {
    let awake = w.life.organisms.iter().map(|o| o.id);
    awake.chain(w.life.spores.iter().map(|s| s.id))
}

/// No parent, or a body that left nobody.
const NONE: u32 = u32::MAX;
/// This birth is the last one that has this parent and leads to somebody here.
const LAST: u32 = 1 << 31;
/// Ancestors that one pass follows, one bit each.
const PASS: usize = 1024;
type Bits = [u64; PASS / 64];
/// Ancestors whose descendants are counted. Of more of them, those with the most by estimate.
const COUNTED: usize = 4 * PASS;
/// Bytes from which the number of descendants is estimated, within about 13 %.
const SKETCH: usize = 64;

/// Everybody born since the oldest body of a visit, in the order of birth, with places instead of
/// ids.
struct Tree {
    parents: Vec<[u32; 2]>,
    /// Whether the body is still awake or dormant.
    here: Vec<bool>,
    /// Places of those of the visit, rising.
    then: Vec<u32>,
}

impl Tree {
    /// Whether the `k`th of the visit is still here.
    fn is_here(&self, k: usize) -> bool {
        self.here[self.then[k] as usize]
    }

    /// How many of the visit are here or have a descendant here, and the first of them by descendants:
    /// place among those of the visit and number. Through both parents, so nobody is counted twice.
    ///
    /// Only bodies that can still have children take memory, so it is bounded by the size of the
    /// world and not by the time since the visit; that time only costs 9 bytes for each birth.
    fn survivors(&mut self, stop: &Stop) -> Result<(u64, Vec<(usize, u64)>)> {
        let mut parents = std::mem::take(&mut self.parents);
        let mut leads = vec![false; parents.len()];
        for child in (0..parents.len()).rev() {
            if !self.here[child] && !leads[child] {
                parents[child] = [NONE; 2];
                continue;
            }
            for p in parents[child].iter_mut().filter(|p| **p != NONE) {
                if !std::mem::replace(&mut leads[*p as usize], true) {
                    *p |= LAST;
                }
            }
        }
        stop.check()?;
        let then_leads: Vec<bool> = self.then.iter().map(|&at| leads[at as usize]).collect();
        let mut ancestors: Vec<usize> = (0..then_leads.len()).filter(|&k| then_leads[k]).collect();
        if ancestors.len() > COUNTED {
            let size = self.estimate(&parents);
            ancestors.sort_by(|&a, &b| size[b].total_cmp(&size[a]).then(a.cmp(&b)));
            ancestors.truncate(COUNTED);
        }
        let mut lines: Vec<(usize, u64)> = vec![];
        for some in ancestors.chunks(PASS) {
            stop.check()?;
            lines.extend(some.iter().copied().zip(self.count(&parents, &leads, some)));
        }
        let left = |k: &usize| self.is_here(*k) || then_leads[*k];
        let childless = (0..then_leads.len()).filter(|&k| self.is_here(k) && !then_leads[k]);
        lines.extend(childless.take(LINES).map(|k| (k, 0)));
        lines.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        lines.truncate(LINES);
        let left = (0..then_leads.len()).filter(left).count();
        Ok((left as u64, lines))
    }

    /// Exact numbers of descendants here for up to `PASS` of the visit.
    fn count(&self, parents: &[[u32; 2]], leads: &[bool], some: &[usize]) -> Vec<u64> {
        let mut own: Vec<(usize, usize)> = some.iter().enumerate().map(|(b, &k)| (self.then[k] as usize, b)).collect();
        own.sort_unstable();
        let mut own = own.into_iter().peekable();
        let mut counts = vec![0; some.len()];
        let mut pool = Pool::<Bits>::new(parents.len());
        for (child, two) in parents.iter().enumerate() {
            let mut bits: Bits = [0; PASS / 64];
            for &p in two.iter().filter(|&&p| p != NONE) {
                if let Some(of) = pool.get((p & !LAST) as usize, p & LAST != 0) {
                    bits.iter_mut().zip(of).for_each(|(b, o)| *b |= o);
                }
            }
            if self.here[child] {
                for (w, mut word) in bits.into_iter().enumerate() {
                    while word != 0 {
                        counts[64 * w + word.trailing_zeros() as usize] += 1;
                        word &= word - 1;
                    }
                }
            }
            // Its own bit is for its children: nobody descends from itself.
            if let Some((_, b)) = own.next_if(|o| o.0 == child) {
                bits[b / 64] |= 1 << (b % 64);
            }
            if leads[child] && bits != [0; PASS / 64] {
                *pool.put(child) = bits;
            }
        }
        counts
    }

    /// About how many descendants everybody of the visit has here. Each body here throws a die made
    /// from its place; the highest throws in 64 groups tell how many different bodies were there.
    fn estimate(&self, parents: &[[u32; 2]]) -> Vec<f32> {
        let mut pool = Pool::<[u8; SKETCH]>::new(parents.len());
        let mut then = vec![[0u8; SKETCH]; self.then.len()];
        let mut next = self.then.len();
        for child in (0..parents.len()).rev() {
            let mut own = pool.get(child, true).unwrap_or([0; SKETCH]);
            if next > 0 && self.then[next - 1] as usize == child {
                next -= 1;
                then[next] = own;
            }
            if self.here[child] {
                let die = protocol::draw(0, 0, child as u64, 0);
                let group = &mut own[(die % SKETCH as u64) as usize];
                *group = (*group).max(((die >> 6) | (1 << 58)).trailing_zeros() as u8 + 1);
            }
            for &p in parents[child].iter().filter(|&&p| p != NONE) {
                let of = pool.put((p & !LAST) as usize);
                of.iter_mut().zip(own).for_each(|(a, b)| *a = (*a).max(b));
            }
        }
        let m = SKETCH as f32;
        let size = |groups: [u8; SKETCH]| {
            let sum: f32 = groups.iter().map(|&g| half_to_the(g)).sum();
            let empty = groups.iter().filter(|&&g| g == 0).count() as f32;
            match 0.709 * m * m / sum {
                few if few < 2.5 * m && empty > 0.0 => m * (m / empty).ln(),
                many => many,
            }
        };
        then.into_iter().map(size).collect()
    }
}

/// 2 to the power of -`n`, for `n` up to 126. `exp2` gives the same, but took most of the time of a count.
fn half_to_the(n: u8) -> f32 {
    f32::from_bits((127 - u32::from(n)) << 23)
}

/// Values of the bodies that are still needed. Places are used again.
struct Pool<T> {
    place: Vec<u32>,
    values: Vec<T>,
    free: Vec<u32>,
}

impl<T: Copy + Zero> Pool<T> {
    fn new(bodies: usize) -> Self {
        Self {
            place: vec![NONE; bodies],
            values: vec![],
            free: vec![],
        }
    }

    fn get(&mut self, body: usize, last: bool) -> Option<T> {
        let place = self.place[body];
        if place == NONE {
            return None;
        }
        if last {
            self.place[body] = NONE;
            self.free.push(place);
        }
        Some(self.values[place as usize])
    }

    /// The value of a body, zero when it has none yet.
    fn put(&mut self, body: usize) -> &mut T {
        if self.place[body] == NONE {
            self.place[body] = self.free.pop().unwrap_or_else(|| {
                self.values.push(T::ZERO);
                self.values.len() as u32 - 1
            });
            self.values[self.place[body] as usize] = T::ZERO;
        }
        &mut self.values[self.place[body] as usize]
    }
}

trait Zero {
    const ZERO: Self;
}
impl Zero for Bits {
    const ZERO: Self = [0; PASS / 64];
}
impl Zero for [u8; SKETCH] {
    const ZERO: Self = [0; SKETCH];
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up family tree: `old` bodies born before the visit, half of them there at the visit, and
    /// `born` after it, each with one or two parents among those who lived shortly before; one in
    /// twenty of all is still here.
    fn tree(seed: u64, old: usize, born: usize) -> Tree {
        let die = |id: usize, sub: u64| protocol::draw(seed, 7, id as u64, sub);
        let all = old + born;
        let parent = |child: usize, sub: u64| {
            let window = (3 * old).min(child) as u64;
            match child {
                0 => NONE,
                _ => child as u32 - 1 - (die(child, sub) % window) as u32,
            }
        };
        let parents = (0..all).map(|c| {
            let (a, b) = (parent(c, 1), parent(c, 2));
            let one = a == b || die(c, 3) % 10 == 0;
            [a, if one { NONE } else { b }]
        });
        let there = |c: usize| die(c, 6) % 2 == 0;
        let here = |c: usize| match c < old {
            true => there(c) && die(c, 5) % 20 == 0,
            false => c + 2 * old > all && die(c, 4) % 2 == 0,
        };
        Tree {
            parents: parents.collect(),
            here: (0..all).map(here).collect(),
            then: (0..old).filter(|&c| there(c)).map(|c| c as u32).collect(),
        }
    }

    /// The same by one set of descendants for each body of the visit.
    fn slow(t: &Tree) -> (u64, Vec<(usize, u64)>) {
        let mut all: Vec<(usize, u64)> = vec![];
        for (k, &at) in t.then.iter().enumerate() {
            let mut family = vec![false; t.parents.len()];
            family[at as usize] = true;
            let mut count = 0;
            for (child, two) in t.parents.iter().enumerate().skip(at as usize + 1) {
                family[child] = two.iter().any(|&p| p != NONE && family[p as usize]);
                count += u64::from(family[child] && t.here[child]);
            }
            if count > 0 || t.is_here(k) {
                all.push((k, count));
            }
        }
        let left = all.len() as u64;
        all.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        all.truncate(LINES);
        (left, all)
    }

    #[test]
    fn powers_of_two_are_exact() {
        assert!((0..=126u8).all(|n| half_to_the(n).to_bits() == (-f32::from(n)).exp2().to_bits()));
    }

    #[test]
    fn survivors_are_counted_as_a_slow_count_does() {
        for (seed, then, born) in [(1, 40, 0), (2, 40, 900), (3, 700, 2500), (4, 2300, 4000)] {
            let mut t = tree(seed, then, born);
            let expected = slow(&t);
            assert_eq!(t.survivors(&Stop::default()).unwrap(), expected, "{seed}");
        }
    }

    #[test]
    fn many_ancestors_are_counted_by_estimate_first_and_the_named_ones_exactly() {
        let mut t = tree(5, 18_000, 30_000);
        let (left_slow, slow) = slow(&t);
        let (left, lines) = t.survivors(&Stop::default()).unwrap();
        assert_eq!((left, lines.len()), (left_slow, LINES));
        // The estimate decides only who is counted: the named are the largest, their numbers exact.
        assert_eq!(lines, slow);
        // Where all lines have merged, the numbers are those of everybody here.
        let mut old = tree(6, 5000, 200_000);
        let here = old.here.iter().filter(|h| **h).count() as u64;
        assert!(old.survivors(&Stop::default()).unwrap().1[0].1 > here * 9 / 10);
    }

    #[test]
    fn families_are_read_as_they_were_written() {
        let mut blob = vec![];
        for n in [3, 5, 1, 1, 700, 8192] {
            put(&mut blob, n);
        }
        assert_eq!(
            read_families(&blob).unwrap(),
            [(3, 5), (4, 1), (704, 8192)]
        );
        assert!(read_families(&blob[..blob.len() - 1]).is_err());
    }
}
