//! The observatory addresses: who may change a world, what a replay repeats, and the family record.
//! The first half works on the library, the second half runs the real binary.
use serde_json::{json, Value};
use sim_world::{PhysicalProbeKind, World};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{atomic::AtomicBool, Arc},
    time::{Duration, Instant, SystemTime},
};
use world_server::{
    history::{self, Change, History, Trace},
    jobs::Stop,
    people::{self, Answer, Author, By, Collection, Here, Note, People, Words},
    record::{self, Bodies, LineAsk, Recorder, Records, Rows},
    refusal::{Refusal, Why},
    series::Pages,
    views::View,
    watch,
};

const SEED: u64 = 812;
/// Long enough for the slow machine this runs on; no test waits so long when all is well.
const PATIENCE: Duration = Duration::from_secs(300);

struct Folder(PathBuf);
impl Folder {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("gns-observatory-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        // A thread that reads old copies may still be closing its files.
        for _ in 0..50 {
            if std::fs::remove_dir_all(&self.0).is_ok() || !self.0.exists() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

// ------------------------------------------------------------------ the library

/// Steps world 0 of a history to `end` as the server does, with a full copy every `copies` ticks.
fn run_on(db: &mut History, w: &mut World, recorder: Option<&Recorder>, end: u64, copies: u64) {
    while w.tick < end {
        let mut rows = Rows::after(w);
        let mut trace = vec![];
        while trace.is_empty() || (w.tick < end && w.tick % 64 != 0) {
            w.step().unwrap();
            trace.push(Trace::observe(w));
            rows.observe(w);
        }
        let copy = w.tick % copies == 0;
        db.commit(0, w, &trace, copy).unwrap();
        if let Some(r) = recorder {
            r.rows(0, rows);
            if copy {
                r.bodies(0, Bodies::of(w));
            }
        }
    }
}

/// Opens the record of a history as a starting server does.
fn take_up(
    path: &Path,
    db: &mut History,
    fresh: bool,
    thin: bool,
) -> (Recorder, Arc<Records>, World) {
    let (recorder, records) = Recorder::start(path, db, fresh, thin, &Arc::<AtomicBool>::default());
    let head = db.resume(0).unwrap();
    let mut rows = None;
    let w = db
        .restore_seen(0, head, &Stop::default(), &mut |w| Rows::see(&mut rows, w))
        .unwrap();
    recorder
        .take_up(0, w.seed, rows.unwrap(), db, SystemTime::now(), false)
        .unwrap();
    recorder.mend();
    (recorder, records, w)
}

/// All rows of a table of the record, as text.
fn table(record: &Path, sql: &str) -> Vec<String> {
    let db = rusqlite::Connection::open(record).unwrap();
    let mut s = db.prepare(sql).unwrap();
    let n = s.column_count();
    let rows = s.query_map([], |r| {
        Ok((0..n)
            .map(|i| format!("{:?}|", r.get_ref(i).unwrap()))
            .collect::<String>())
    });
    rows.unwrap().map(Result::unwrap).collect()
}

const TABLES: [&str; 8] = [
    "SELECT * FROM births ORDER BY world,id",
    "SELECT * FROM deaths ORDER BY world,id",
    "SELECT * FROM copies ORDER BY world,tick",
    "SELECT * FROM bodies ORDER BY world,tick,id",
    "SELECT * FROM dormant ORDER BY world,id,since",
    "SELECT * FROM woke ORDER BY world,id,tick",
    "SELECT * FROM series ORDER BY world,tick",
    "SELECT * FROM events ORDER BY world,kind,tick",
];

fn same_record(a: &Path, b: &Path) {
    for sql in TABLES {
        let (a, b) = (table(a, sql), table(b, sql));
        assert_eq!(a.len(), b.len(), "{sql}");
        assert!(a == b, "{sql}");
    }
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < PATIENCE, "{what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn probes_are_stored_and_every_replay_makes_them_again() {
    let f = Folder::new("probes");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    run_on(&mut db, &mut w, None, 128, 128);
    let untouched = db.content_blake3().unwrap();
    let probe = |cell, kind, magnitude| Change {
        tick: 0,
        kind,
        cell,
        magnitude,
    };

    // One at a tick with a copy, which was stored before it; two at the same later tick.
    db.change(0, &mut w, probe(17, PhysicalProbeKind::ThermalPulse, 2.5))
        .unwrap();
    assert_ne!(db.content_blake3().unwrap(), untouched);
    let mut hashes = BTreeMap::from([(w.tick, w.hash().unwrap())]);
    run_on(&mut db, &mut w, None, 170, 128);
    db.change(0, &mut w, probe(17, PhysicalProbeKind::NutrientPulse, 0.7))
        .unwrap();
    db.change(0, &mut w, probe(900, PhysicalProbeKind::AcousticPulse, 1.0))
        .unwrap();
    hashes.insert(w.tick, w.hash().unwrap());
    // A refused one leaves no row behind.
    for bad in [
        probe(17, PhysicalProbeKind::ThermalPulse, -1.0),
        probe(2562, PhysicalProbeKind::ThermalPulse, 1.0),
    ] {
        assert!(db.change(0, &mut w, bad).is_err());
    }
    assert_eq!(w.hash().unwrap(), hashes[&170]);
    run_on(&mut db, &mut w, None, 300, 128);
    hashes.insert(300, w.hash().unwrap());

    let reader = History::reader(&path).unwrap();
    for (tick, hash) in &hashes {
        assert_eq!(
            &reader.restore(0, *tick).unwrap().hash().unwrap(),
            hash,
            "tick {tick}"
        );
    }
    let made = reader.changes(0, 0, 1000).unwrap();
    let made: Vec<_> = made.iter().map(|c| (c.tick, c.cell, c.magnitude)).collect();
    assert_eq!(made, [(128, 17, 2.5), (170, 17, 0.7), (170, 900, 1.0)]);
    // The probes did change the world.
    let mut quiet = World::new(SEED).unwrap();
    quiet.advance(300).unwrap();
    assert_ne!(quiet.hash().unwrap(), hashes[&300]);
}

#[test]
fn a_history_without_the_table_of_changes_is_read_and_upgraded() {
    let f = Folder::new("upgrade");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    run_on(&mut db, &mut w, None, 100, 64);
    let digest = db.content_blake3().unwrap();
    drop(db);
    let raw = rusqlite::Connection::open(&path).unwrap();
    raw.execute_batch("DROP TABLE changes").unwrap();
    drop(raw);
    let reader = History::reader(&path).unwrap();
    assert_eq!(reader.content_blake3().unwrap(), digest);
    assert_eq!(
        reader.restore(0, 100).unwrap().hash().unwrap(),
        w.hash().unwrap()
    );
    drop(reader);
    assert_eq!(
        History::open(&path).unwrap().content_blake3().unwrap(),
        digest
    );
}

/// What the engine itself counts, against what the record holds at the same tick.
fn balance(record: &Path, w: &World) {
    let db = rusqlite::Connection::open(record).unwrap();
    let count = |sql: &str| db.query_row(sql, [w.tick], |r| r.get::<_, i64>(0)).unwrap();
    let founders: i64 = db
        .query_row("SELECT founders FROM world WHERE ?1>=0", [w.tick], |r| {
            r.get(0)
        })
        .unwrap();
    let born = count("SELECT COUNT(first_parent) FROM births WHERE tick<=?1");
    let vent_cells =
        count("SELECT COUNT(*) FROM births WHERE first_parent IS NULL AND tick>0 AND tick<=?1");
    let died = count("SELECT COUNT(*) FROM deaths WHERE tick<=?1");
    let alive = (w.life.organisms.len() + w.life.spores.len()) as i64;
    assert_eq!(
        founders + vent_cells + born - died,
        alive,
        "tick {}",
        w.tick
    );
    assert_eq!(
        (born as u64, died as u64),
        (w.life.births, w.life.deaths),
        "tick {}",
        w.tick
    );
}

#[test]
fn a_young_world_is_on_record_from_founder_to_newborn() {
    const COPIES: u64 = 512;
    const END: u64 = 5120;
    let f = Folder::new("lines");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    let mut plain = w.clone();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    let origin = records.origin(0).unwrap();
    assert_eq!(
        origin.key,
        record::world_key(0, SEED, &db.start(0).unwrap().1, record::ENGINE_COMMIT)
    );

    // At 20 ticks: every body is accounted for, and what the record says about where it is agrees.
    let mut alive_at = BTreeMap::new();
    let at_copy = |w: &World| -> BTreeSet<u64> {
        w.life
            .organisms
            .iter()
            .map(|o| o.id)
            .chain(w.life.spores.iter().map(|s| s.id))
            .collect()
    };
    alive_at.insert(0, at_copy(&w));
    let file = record::path_of(&path);
    for k in 1..=20 {
        run_on(&mut db, &mut w, Some(&recorder), k * END / 20, COPIES);
        records.reader(0, w.tick).unwrap();
        balance(&file, &w);
        if w.tick % COPIES == 0 {
            alive_at.insert(w.tick, at_copy(&w));
        }
    }
    plain.advance(END).unwrap();
    assert_eq!(
        w.hash().unwrap(),
        plain.hash().unwrap(),
        "recording changed the world"
    );

    // Genes and parents of every body are those of its row.
    let ids: Vec<u64> = table(&file, "SELECT id FROM births ORDER BY id")
        .iter()
        .map(|r| {
            r.trim_start_matches("Integer(")
                .trim_end_matches(")|")
                .parse()
                .unwrap()
        })
        .collect();
    assert!(
        ids.len() > 300,
        "{} births are too few for this test",
        ids.len()
    );
    for o in &w.life.organisms {
        let fate = records.fate(0, &origin, o.id, &w).unwrap().unwrap();
        assert_eq!(fate["state"], "awake");
        assert_eq!(fate["genome_hash"], format!("{:016x}", o.genome_hash()));
        assert_eq!(fate["parent"].as_u64().unwrap_or(0), o.parent);
        assert_eq!(fate["second_parent"].as_u64().unwrap_or(0), o.second_parent);
        assert_eq!(
            (&fate["birth_tick"], &fate["cell"]),
            (&json!(o.birth_tick), &json!(o.cell))
        );
    }

    // 200 lines, half of them through the second parents.
    let copies: Vec<u64> = alive_at.keys().copied().collect();
    let mut founders = BTreeSet::new();
    for n in 0..200 {
        let id = ids[n * (ids.len() - 1) / 199];
        let line = |from_step, limit| {
            let ask = LineAsk {
                id,
                second: n % 2 == 1,
                from_step,
                limit,
            };
            records.line(0, &origin, w.tick, &ask).unwrap().unwrap()
        };
        let all = line(0, 512);
        let steps = all["steps"].as_array().unwrap();
        assert_eq!(all["steps_back"], steps.len() - 1);
        let end = &all["end"];
        assert_eq!(
            (&end["kind"], &end["founders"], &end["tick"]),
            (&json!("founder"), &json!(16), &json!(0))
        );
        let founder = end["id"].as_u64().unwrap();
        assert!(
            (1..=16).contains(&founder),
            "organism {id} ends at {founder}"
        );
        founders.insert(founder);
        for pair in steps.windows(2) {
            let parents = [&pair[0]["parent"], &pair[0]["second_parent"]];
            assert!(parents.contains(&&pair[1]["id"]));
        }
        // Each stored copy up to the death of the asked body has exactly one member.
        let fate = records.fate(0, &origin, id, &w).unwrap().unwrap();
        let died = fate["death"]["tick"].as_u64().unwrap_or(u64::MAX);
        let mut members: Vec<(u64, u64)> = vec![];
        for s in steps {
            for c in s["copies"].as_array().unwrap() {
                let (tick, id) = (c["tick"].as_u64().unwrap(), s["id"].as_u64().unwrap());
                assert!(alive_at[&tick].contains(&id));
                assert_eq!(c["nodes"].is_null(), c["state"] == "dormant");
                let p = records
                    .portrait(0, &origin, w.tick, tick, id)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    (&p["state"], &p["cell"], &p["nodes"]),
                    (&c["state"], &c["cell"], &c["nodes"])
                );
                let parts = p["body"]["parts"].as_array().map(Vec::len);
                assert_eq!(parts.map(|n| n as u64), c["nodes"].as_u64());
                members.push((tick, id));
            }
        }
        members.sort_unstable();
        let expected: Vec<u64> = copies.iter().copied().filter(|&t| t < died).collect();
        let found: Vec<u64> = members.iter().map(|m| m.0).collect();
        // A body that is born in the very tick of a copy has no younger step to give it to.
        assert_eq!(found, expected, "organism {id}: {members:?}");
        // Pages put together are the whole line.
        let mut paged = vec![];
        let mut next = Some(0);
        while let Some(from) = next {
            let page = line(from, 3);
            paged.extend(page["steps"].as_array().unwrap().clone());
            next = page["next_step"].as_u64();
            assert_eq!(page["end"].is_null(), next.is_some());
        }
        assert_eq!(&paged, steps);
    }
    assert!(founders.len() > 1);

    // Descendants, against the whole family tree walked the slow way.
    let rows = table(
        &file,
        "SELECT id,IFNULL(first_parent,0),IFNULL(second_parent,0) FROM births ORDER BY id",
    );
    let tree: Vec<[u64; 3]> = rows
        .iter()
        .map(|r| {
            let mut n = r
                .split('|')
                .filter_map(|x| x.strip_prefix("Integer(")?.strip_suffix(')')?.parse().ok());
            std::array::from_fn(|_| n.next().unwrap())
        })
        .collect();
    let now = at_copy(&w);
    for &id in ids.iter().step_by(ids.len() / 40) {
        let mut family = BTreeSet::from([id]);
        for [child, a, b] in &tree {
            if family.contains(a) || family.contains(b) {
                family.insert(*child);
            }
        }
        family.remove(&id);
        let expected = family.intersection(&now).count() as u64;
        let fate = records.fate(0, &origin, id, &w).unwrap().unwrap();
        let count = &fate["descendants"];
        assert_eq!(
            count["living"].as_u64().unwrap() + count["dormant"].as_u64().unwrap(),
            expected
        );
        assert_eq!(
            fate["line_ended"],
            json!(!now.contains(&id) && expected == 0)
        );
        assert_eq!(fate["state"] == "dead", !now.contains(&id));
        assert_eq!(fate["death"]["tick"].is_u64(), !now.contains(&id));
    }

    // Refusals.
    let ask = LineAsk {
        id: 1 << 40,
        second: false,
        from_step: 0,
        limit: 1,
    };
    let unknown = records.line(0, &origin, w.tick, &ask).unwrap().unwrap_err();
    assert_eq!(unknown.why, Why::not_on_record);
    let no_copy = records
        .portrait(0, &origin, w.tick, 1000, 1)
        .unwrap()
        .unwrap_err();
    assert_eq!(
        no_copy.json()["error"]["values"],
        json!({"tick": 1000, "nearest_tick": 1024})
    );
    let early = LineAsk {
        id: *ids.last().unwrap(),
        second: false,
        from_step: 0,
        limit: 1,
    };
    let not_yet = records.line(0, &origin, 100, &early).unwrap().unwrap_err();
    assert_eq!(not_yet.why, Why::not_on_record);
    recorder.finish(PATIENCE);
}

/// Numbers of the first columns of a table without texts; an empty one is 0.
fn numbers<const N: usize>(record: &Path, sql: &str) -> Vec<[u64; N]> {
    let db = rusqlite::Connection::open(record).unwrap();
    let mut s = db.prepare(sql).unwrap();
    let rows = s.query_map([], |r| {
        Ok(std::array::from_fn(|k| r.get::<_, Option<i64>>(k).unwrap().unwrap_or(0) as u64))
    });
    rows.unwrap().map(Result::unwrap).collect()
}

#[test]
fn what_changed_since_a_visit_is_what_a_slow_count_finds() {
    const END: u64 = 9000;
    const VISITS: [u64; 7] = [0, 1000, 4096, 6500, 8192, 8900, END];
    let f = Folder::new("since");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    let origin = records.origin(0).unwrap();
    let ids = |w: &World| -> (BTreeSet<u64>, BTreeSet<u64>) {
        (
            w.life.organisms.iter().map(|o| o.id).collect(),
            w.life.spores.iter().map(|s| s.id).collect(),
        )
    };
    // Every 2,048 ticks and at each visit: who is awake, who is dormant, parts, births, deaths.
    let mut seen = BTreeMap::new();
    let mut stops: Vec<u64> = (0..=END / 2048).map(|k| k * 2048).chain(VISITS).collect();
    stops.sort_unstable();
    stops.dedup();
    for &t in &stops {
        run_on(&mut db, &mut w, Some(&recorder), t, 8192);
        let mut nodes: Vec<usize> = w.life.organisms.iter().map(|o| o.nodes).collect();
        nodes.sort_unstable();
        seen.insert(t, (ids(&w), nodes, w.life.births, w.life.deaths));
    }
    let file = record::path_of(&path);
    records.reader(0, END).unwrap();
    let births = numbers::<4>(&file, "SELECT id,first_parent,second_parent,tick FROM births ORDER BY id");
    let deaths = numbers::<3>(&file, "SELECT id,tick,cause FROM deaths ORDER BY id");
    assert!(births.len() > 3000, "{} bodies are too few for this test", births.len());
    let (awake, dormant) = &seen[&END].0;

    // The answer stays about the state it began with, although births are added meanwhile.
    let early = World::new(SEED).unwrap();
    let all_ids: Vec<u64> = births.iter().skip(1).map(|b| b[0]).step_by(births.len() / 15).collect();
    let since = records.since(0, &origin, &early, 0, &all_ids, &Stop::default()).unwrap().unwrap();
    assert_eq!((&since["born"], &since["now"]["total"]), (&json!(0), &json!(16)));
    assert!(since["followed"].as_array().unwrap().len() < 3, "those that are not born yet");

    // The rows of the series and the families in them.
    let first_parent: BTreeMap<u64, u64> = births.iter().map(|b| (b[0], b[1])).collect();
    let founder = |mut id: u64| {
        while first_parent[&id] != 0 {
            id = first_parent[&id];
        }
        id
    };
    let all = Pages { from: 0, limit: 1024 };
    let series = records.series(0, &origin, END, &all).unwrap().unwrap();
    let shares = records.shares(0, &origin, END, &all).unwrap().unwrap();
    let (rows, families) = (series["rows"].as_array().unwrap(), &shares["families"]);
    assert_eq!(rows.len(), 5);
    assert_eq!((&series["next_from"], &series["events"]), (&Value::Null, &json!([])));
    assert_eq!((&shares["base_count"], &shares["base_is_founders"]), (&json!(16), &json!(true)));
    let mut before: Option<(u64, u64)> = None;
    for (row, share) in rows.iter().zip(shares["rows"].as_array().unwrap()) {
        let ((awake, dormant), nodes, born, died) = &seen[&row["tick"].as_u64().unwrap()];
        assert_eq!((&row["living"], &row["dormant"]), (&json!(awake.len()), &json!(dormant.len())));
        assert_eq!(row["nodes_max"], json!(nodes.last()));
        let (low, high) = (nodes[(nodes.len() - 1) / 2], nodes[nodes.len() / 2]);
        assert_eq!(row["nodes_median"], json!((low + high) as f64 / 2.0));
        assert_eq!(row["births"], json!(before.map(|b| born - b.0)));
        assert_eq!(row["deaths"], json!(before.map(|b| died - b.1)));
        before = Some((*born, *died));
        let mut count = BTreeMap::<u64, usize>::new();
        for &id in awake {
            *count.entry(founder(id)).or_default() += 1;
        }
        let near = |a: &Value, n: usize| (a.as_f64().unwrap() - n as f64 / awake.len() as f64).abs() < 6e-5;
        assert!(near(&row["largest_family_share"], *count.values().max().unwrap()));
        let mut named = 0;
        for (k, family) in families.as_array().unwrap().iter().enumerate() {
            let n = count.get(&family["id"].as_u64().unwrap()).copied().unwrap_or(0);
            assert!(near(&share["shares"][k], n), "{share}");
            named += n;
        }
        let others = share["others"].as_f64().unwrap() - (awake.len() - named) as f64 / awake.len() as f64;
        assert!(others.abs() < 6e-4, "{share}");
        if row["tick"] == 8192 {
            assert_eq!(shares["base_left"], json!(count.len()));
        }
    }
    let page = records.series(0, &origin, END, &Pages { from: 2048, limit: 2 }).unwrap().unwrap();
    assert_eq!((&page["rows"][0], &page["rows"][1]), (&rows[1], &rows[2]));
    assert_eq!(page["next_from"], 6144);

    // Visits: the counts, and everybody's descendants through both parents.
    for from in VISITS {
        let (then_awake, then_dormant) = &seen[&from].0;
        let then: BTreeSet<u64> = then_awake | then_dormant;
        let now: BTreeSet<u64> = awake | dormant;
        let asked: Vec<u64> = births.iter().step_by(births.len() / 15).map(|b| b[0]).collect();
        let since = records.since(0, &origin, &w, from, &asked, &Stop::default()).unwrap().unwrap();
        let born = births.iter().filter(|b| b[3] > from && b[1] != 0).count();
        let died: Vec<_> = deaths.iter().filter(|d| d[1] > from).collect();
        assert_eq!((&since["born"], &since["died"]), (&json!(born), &json!(died.len())));
        assert_eq!((&since["then"]["total"], &since["now"]["total"]), (&json!(then.len()), &json!(now.len())));
        assert_eq!(then.len() + born - died.len(), now.len());
        assert_eq!(since["then"]["row_tick"], from / 2048 * 2048);
        let causes: u64 = since["causes"].as_array().unwrap().iter().map(|c| c["count"].as_u64().unwrap()).sum();
        assert_eq!(causes, died.len() as u64);
        let family = |id: u64, of: &BTreeSet<u64>| {
            let mut all = BTreeSet::from([id]);
            for [child, a, b, _] in &births {
                if all.contains(a) || all.contains(b) {
                    all.insert(*child);
                }
            }
            all.remove(&id);
            all.intersection(of).count()
        };
        let mut left = 0;
        let mut counts = BTreeMap::new();
        // Everybody at an early visit, some of a later one.
        let step = then.len().div_ceil(200);
        for &id in then.iter().step_by(step) {
            let n = family(id, &now);
            left += usize::from(n > 0 || now.contains(&id));
            counts.insert(id, n);
        }
        if step == 1 {
            assert_eq!(since["survivors"]["left"], json!(left), "tick {from}");
            let mut lines: Vec<(u64, usize)> =
                counts.iter().map(|(&id, &n)| (id, n)).filter(|&(id, n)| n > 0 || now.contains(&id)).collect();
            lines.sort_by_key(|&(id, n)| (std::cmp::Reverse(n), id));
            let lines: Vec<Value> = lines
                .into_iter()
                .map(|(id, n)| json!({"id": id, "itself": now.contains(&id), "now": n}))
                .collect();
            assert_eq!(since["survivors"]["lines"], json!(lines));
        }
        for line in since["survivors"]["lines"].as_array().unwrap() {
            if let Some(&n) = counts.get(&line["id"].as_u64().unwrap()) {
                assert_eq!(line["now"], n);
            }
        }
        let followed = since["followed"].as_array().unwrap();
        assert_eq!(followed.len(), asked.len());
        for (entry, &id) in followed.iter().zip(&asked) {
            let count = &entry["descendants"];
            assert_eq!(count["living"], json!(family(id, awake)));
            assert_eq!(count["dormant"], json!(family(id, dormant)));
            let state = |awake: &BTreeSet<u64>, dormant: &BTreeSet<u64>| {
                match (awake.contains(&id), dormant.contains(&id)) {
                    (true, _) => "awake",
                    (_, true) => "dormant",
                    _ => "dead",
                }
            };
            assert_eq!(entry["state"], state(awake, dormant));
            let born = births[births.binary_search_by_key(&id, |b| b[0]).unwrap()][3];
            let moved = born <= from && state(then_awake, then_dormant) != state(awake, dormant);
            assert!(!moved || entry["changed"] == true, "{entry}");
            // Who is awake is looked at every 64 ticks: the waking lies between these two looks.
            if let Some([a, b]) = entry["woke_between"].as_array().map(|w| [&w[0], &w[1]]) {
                let (a, b) = (a.as_u64().unwrap(), b.as_u64().unwrap());
                assert!(a + 64 == b && b > from && entry["state"] == "awake" && entry["changed"] == true, "{entry}");
            }
            assert!(from < END || entry["changed"] == false, "{entry}");
        }
    }
    let ahead = records.since(0, &origin, &w, END + 1, &[], &Stop::default()).unwrap();
    assert_eq!(ahead.unwrap_err().why, Why::tick_ahead);
    recorder.finish(PATIENCE);
}

// ------------------------------------------------------------------ the people log

fn author(n: u8) -> Author {
    Author::of(&format!("{n:02x}").repeat(32)).unwrap()
}

fn words(name: &str, text: &str) -> Option<Words> {
    Words::new(name, text, "").unwrap()
}

/// What was stored, or the refusal.
fn told<T>(answer: anyhow::Result<Result<T, Refusal>>) -> Result<T, Why> {
    answer.unwrap().map_err(|r| r.why)
}

fn finished(from: u64) -> Answer {
    Answer {
        answer: "water_carried_it".into(),
        from_tick: Some(from),
        to_tick: None,
        words: None,
    }
}

fn left() -> Answer {
    Answer { answer: "not_finished".into(), from_tick: None, to_tick: None, words: None }
}

fn holds(log: &People) -> Value {
    told(log.check(&Stop::default())).unwrap()
}

fn from_the_newest() -> people::Pages {
    people::Pages {
        before: people::FROM_THE_NEWEST,
        limit: 200,
        kinds: vec![],
        world_key: None,
    }
}

/// scripts/check_log.py says what it found, unless there is no python here.
fn check_log(args: &[&str]) -> Option<(bool, String)> {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/check_log.py");
    let out = Command::new("python3").arg(script).args(args).output().ok()?;
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    Some((out.status.success(), said))
}

#[test]
fn what_people_add_is_kept_as_they_added_it() {
    let f = Folder::new("people");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    run_on(&mut db, &mut w, Some(&recorder), 3000, 1024);
    records.reader(0, 3000).unwrap();
    let digest = db.digest(0, 2048).unwrap();
    let origin = records.origin(0).unwrap();
    let view = View::new(w.clone(), 0);
    let here = |now| Here { world: 0, origin: &origin, now, runs: true, prepared: false };
    let now = here(&view);
    let (me, other) = (author(1), author(2));
    let file = people::path_of(&path);
    let log = People::open(&file);
    assert!(!log.is_offline() && file.ends_with("people.sqlite"));

    // Looks: each place once for each visit.
    let visit = "5b1f0c7e2a9d4438";
    let first = told(log.look(&now, &me, visit, 951)).unwrap();
    assert_eq!((first.0, &first.1["visits"]), (true, &json!(1)));
    let again = told(log.look(&now, &me, visit, 951)).unwrap();
    assert_eq!((again.0, &again.1["stored"], &again.1["visits"]), (false, &json!(false), &json!(1)));
    assert_eq!(told(log.look(&now, &other, "0b1f0c7e2a9d4438", 951)).unwrap().1["visits"], 2);
    assert_eq!(told(log.mine(&me)).unwrap()["entries"], json!([]), "a look does not say who looked");
    assert_eq!(told(log.look(&now, &me, visit, 2562)).unwrap_err(), Why::bad_parameter);
    assert_eq!(told(log.look(&now, &me, "me", 1)).unwrap_err(), Why::bad_parameter);
    let looks = told(log.looks(&now)).unwrap();
    assert_eq!((&looks["visits"][951], &looks["visits"][950]), (&json!(2), &json!(0)));
    let place = told(log.place_looks(&now, 951)).unwrap();
    assert!(place["visits"] == 2 && place["last_utc"].is_string());
    assert_eq!(told(log.place_looks(&now, 950)).unwrap()["last_utc"], Value::Null);

    // A watch: the body anybody gets who repeats the draw, and its way as the engine counted it.
    let opened = told(log.open_watch(&now, &me, None)).unwrap().1;
    let (seq, draw) = (opened["seq"].as_u64().unwrap(), &opened["draw"]);
    let mut ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
    ids.sort_unstable();
    // The secret of the day is told to nobody before the day is over, but its hash is in the log already.
    let raw = rusqlite::Connection::open(&file).unwrap();
    let secret: String = raw.query_row("SELECT value FROM secret", [], |r| r.get(0)).unwrap();
    drop(raw);
    let value = blake3::hash(format!("{secret}|{seq}|3000").as_bytes());
    let value = u64::from_str_radix(&value.to_hex()[..16], 16).unwrap();
    let lot = told(log.entry(seq - 1, None)).unwrap()["entry"].clone();
    assert_eq!((&lot["kind"], &lot["data"]["ended"]), (&json!("lot"), &Value::Null));
    assert_eq!(lot["data"]["secret_hash"], blake3::hash(secret.as_bytes()).to_hex().as_str());
    assert_eq!((&draw["secret_hash"], &draw["secret_seq"]), (&lot["data"]["secret_hash"], &lot["seq"]));
    assert_eq!((draw["value"].as_str().unwrap(), &draw["candidates"]), (&*format!("{value:016x}"), &json!(ids.len())));
    let organism = ids[(value % ids.len() as u64) as usize];
    assert_eq!((&opened["organism"], &opened["number"]), (&json!(organism), &json!(1)));
    let crowded = w.life.organisms[0].cell as u64;
    let there = told(log.open_watch(&now, &me, Some(crowded))).unwrap().1;
    let of_the_place: Vec<u64> =
        w.life.organisms.iter().filter(|o| o.cell as u64 == crowded).map(|o| o.id).collect();
    assert_eq!(there["draw"]["candidates"], of_the_place.len());
    assert!(of_the_place.contains(&there["organism"].as_u64().unwrap()));
    let paused = Here { runs: false, ..here(&view) };
    assert_eq!(told(log.open_watch(&paused, &me, None)).unwrap_err(), Why::world_paused);
    // Before the day is over the log says which draws nobody can check yet, and gives the secret to nobody.
    assert_eq!(holds(&People::open(&file))["draws"], json!({"checked": 0, "waiting": 2, "lost": 0}));
    let entries = told(log.log(&from_the_newest(), Some(&me))).unwrap();
    assert!(!format!("{opened}{there}{entries}").contains(&secret));

    let mut followed = vec![];
    assert_eq!(log.watch_begins(seq, Duration::ZERO), None);
    log.watched.take(&mut followed, |id| (id == 0).then_some(&w));
    assert_eq!(followed.len(), 2);
    assert_eq!(log.watch_begins(seq, Duration::ZERO), Some(3000));
    let (mut own, mut died) = (0.0, None);
    while w.tick < 3400 {
        let next = w.tick + 1;
        run_on(&mut db, &mut w, Some(&recorder), next, 1024);
        followed.iter_mut().for_each(|f| f.observe(&w));
        match w.life.organisms.iter().find(|o| o.id == organism) {
            Some(o) if (3101..=3356).contains(&w.tick) => own += o.active_speed_ms / 32.0,
            Some(_) => {}
            None => died = died.or(Some(w.tick)),
        }
    }
    followed.iter_mut().for_each(|f| assert!(f.hand_over(3400) || died.is_some()));
    let later = View::new(w.clone(), 0);
    let find = |key: &str, first: Option<u32>| {
        assert!(first.is_none_or(|world| world == 0));
        (key == origin.key).then_some((0, &later))
    };
    let answer = |who: &Author, seq: u64, a: &Answer| told(log.answer_watch(who, seq, a, &records, find));
    assert_eq!(answer(&other, seq, &finished(3100)).unwrap_err(), Why::not_your_watch);
    assert_eq!(answer(&me, 1, &finished(3100)).unwrap_err(), Why::no_such_entry);
    assert_eq!(answer(&me, 99, &finished(3100)).unwrap_err(), Why::no_such_entry);
    for from in [2999, 3000 + watch::BEGIN + 1, 3200] {
        // Before the draw, later than a watch may begin, and with an end that is still ahead.
        assert_eq!(answer(&me, seq, &finished(from)).unwrap_err(), Why::bad_parameter, "{from}");
    }
    let dead = Answer { answer: "died".into(), to_tick: Some(3110), ..finished(3100) };
    if died.is_none() {
        assert_eq!(answer(&me, seq, &dead).unwrap_err(), Why::bad_parameter);
        let said = answer(&me, seq, &finished(3100)).unwrap().1;
        assert!((said["measured"]["own_mm"].as_f64().unwrap() - 1000.0 * own).abs() < 0.006);
        assert_eq!(said["disagree"], own >= 0.001);
        assert_eq!((&said["to_tick"], &said["counts"]["water_carried_it"]), (&json!(3356), &json!(1)));
        assert_eq!((&said["counts_by_lot"], &said["late"]), (&said["counts"], &json!(false)));
        assert_eq!(answer(&me, seq, &finished(3100)).unwrap_err(), Why::already_answered);
    }
    let left = Answer { answer: "not_finished".into(), to_tick: Some(3007), ..finished(3000) };
    let left = answer(&me, there["seq"].as_u64().unwrap(), &left).unwrap().1;
    assert_eq!((&left["measured"], &left["counts"]["not_finished"]), (&Value::Null, &json!(1)));
    assert_eq!(left["disagree"], Value::Null, "nothing was measured, so nothing was compared");
    // Both entries of a watch have the same keys.
    let of = |seq: &Value| told(log.entry(seq.as_u64().unwrap(), None)).unwrap()["entry"]["data"].clone();
    let (first, last) = (of(&left["opened_seq"]), of(&left["seq"]));
    let names = |data: &Value| data.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!((names(&first), first["disagree"].clone(), last["disagree"].clone()), (names(&last), Value::Null, Value::Null));
    assert_eq!((&first["late"], &last["late"], &last["index"]), (&Value::Null, &json!(false), &Value::Null));
    // That body was drawn in a place that somebody chose, so it says nothing about all of them.
    assert_eq!(left["counts_by_lot"]["not_finished"], 0);
    let counted = told(log.watches(&now, 30)).unwrap();
    assert_eq!((&counted["counts"], &counted["days"][0]["counts"]), (&left["counts"], &left["counts"]));
    let by_lot = &left["counts_by_lot"];
    assert_eq!((&counted["counts_by_lot"], &counted["days"][0]["counts_by_lot"]), (by_lot, by_lot));

    // Specimens: the genes of the body, and a digest that anybody can compute again.
    let now = here(&later);
    let kept = later.life.organisms.iter().find(|o| o.genome.loci.len() > 1).unwrap();
    let keep = |who: &Author, id: u64, words: Option<&Words>| told(log.keep(&now, who, id, words, &records));
    let fan = words("Grey fan", "Six parts in a ring.");
    let said = keep(&me, kept.id, fan.as_ref()).unwrap().1;
    assert_eq!((&said["number"], &said["genes_match"]), (&json!(1), &json!(true)));
    assert_eq!((&said["birth_genes"], &said["genes_changed_since_birth"]), (&json!("recorded"), &json!(false)));
    assert_eq!((&said["words"]["state"], &said["words"]["name"]), (&json!("waiting"), &json!("Grey fan")));
    let twice = log.keep(&now, &other, kept.id, None, &records).unwrap().unwrap_err();
    assert_eq!((twice.why, &twice.json()["error"]["values"]["number"]), (Why::already_kept, &json!(1)));
    let gone = numbers::<1>(&record::path_of(&path), "SELECT id FROM deaths ORDER BY id")[0][0];
    assert_eq!(keep(&me, gone, None).unwrap_err(), Why::died_before_keep);
    assert_eq!(keep(&me, 999_999_999, None).unwrap_err(), Why::not_on_record);
    if let Some(s) = later.life.spores.first() {
        assert_eq!(keep(&other, s.id, None).unwrap().1["state"], "dormant");
        assert_eq!(serde_json::from_str::<Value>(&told(log.specimen(2, None)).unwrap()).unwrap()["body"], Value::Null);
    }
    let download: Value = serde_json::from_str(&told(log.specimen(1, None)).unwrap()).unwrap();
    assert_eq!(download["words"], json!({"state": "waiting", "name": null, "text": null, "signed": null}));
    let mut hashed = download.clone();
    for key in ["number", "seq", "utc", "digest", "words"] {
        assert!(hashed.as_object_mut().unwrap().remove(key).is_some());
    }
    assert_eq!(download["digest"], blake3::hash(hashed.to_string().as_bytes()).to_hex().as_str());
    assert_eq!(download["genome_hash"], format!("{:016x}", kept.genome_hash()));
    let loci = download["genome"]["loci"].as_array().unwrap();
    assert_eq!(loci.len(), kept.genome.loci.len());
    for (told, own) in loci.iter().zip(&kept.genome.loci) {
        assert_eq!((&told["weights"], &told["neural_cis"]), (&json!(own.weights), &json!(own.neural_cis)));
        assert_eq!((&told["innovation"], &told["neural_flip_mask"]), (&json!(own.innovation), &json!(own.neural_flip_mask)));
    }
    assert_eq!(told(log.specimen(77, None)).unwrap_err(), Why::no_such_specimen);

    // Words: the writer sees them at once, the others when the owner has read them.
    let note = |who: &Author, text: &str, about: Option<u64>| {
        let note = Note { tick: None, cell: Some(3), organism: Some(kept.id), about_seq: about, words: words("", text) };
        told(log.note(&now, who, &note, &records))
    };
    assert_eq!(note(&me, "x", Some(999)).unwrap_err(), Why::no_such_entry);
    let secret = "eleven of them, all pale";
    let about = note(&me, secret, Some(1)).unwrap().1["seq"].as_u64().unwrap();
    let text = |who: Option<&Author>| told(log.entry(about, who)).unwrap()["entry"]["words"]["text"].clone();
    assert_eq!((text(Some(&me)), text(Some(&other)), text(None)), (json!(secret), Value::Null, Value::Null));
    assert_eq!(told(log.waiting(record::ID_MAX, 50)).unwrap()["items"][0]["words"]["text"], secret);
    assert_eq!(told(log.decide(about, "show")).unwrap()["state"], "shown");
    assert_eq!((text(Some(&other)), text(None)), (json!(secret), json!(secret)));
    assert_eq!(told(log.decide(about, "hide")).unwrap()["state"], "hidden");
    assert_eq!((text(Some(&me)), text(None)), (Value::Null, Value::Null));
    // An entry without words is there all the same.
    assert_eq!(told(log.decide(1, "show")).unwrap_err(), Why::bad_parameter);
    assert_eq!(told(log.decide(999, "show")).unwrap_err(), Why::no_such_entry);
    assert_eq!(holds(&log)["holds"], true);

    // The log by pages is the log, and looks are counted by day.
    let all = told(log.log(&from_the_newest(), None)).unwrap();
    assert_eq!((&all["look_days"][0]["looks"], &all["look_days"][0]["places"]), (&json!(2), &json!(1)));
    let (mut before, mut seqs) = (people::FROM_THE_NEWEST, vec![]);
    loop {
        let page = told(log.log(&people::Pages { before, limit: 2, ..from_the_newest() }, None)).unwrap();
        seqs.extend(page["entries"].as_array().unwrap().iter().map(|e| e["seq"].clone()));
        let Some(next) = page["next_before"].as_u64() else { break };
        before = next;
    }
    assert_eq!(json!(seqs), json!(all["entries"].as_array().unwrap().iter().map(|e| &e["seq"]).collect::<Vec<_>>()));
    let looks = people::Pages { kinds: vec!["look".into()], ..from_the_newest() };
    assert_eq!(told(log.log(&looks, None)).unwrap()["entries"].as_array().unwrap().len(), 2);
    let odd = people::Pages { kinds: vec!["song".into()], ..from_the_newest() };
    assert_eq!(told(log.log(&odd, None)).unwrap_err(), Why::bad_parameter);

    // What a browser wrote, and nothing of another one. Nobody is told who wrote an entry.
    let mine = told(log.mine(&me)).unwrap();
    let entries = mine["entries"].as_array().unwrap();
    assert!(entries.len() > 4 && entries.iter().all(|e| e["mine"] == true && e.get("author").is_none()));
    assert_eq!(told(log.mine(&author(9))).unwrap()["entries"], json!([]));
    let stored = |text: &str| {
        let files = ["people.sqlite", "people.sqlite-wal"].map(|n| std::fs::read(f.0.join(n)).unwrap_or_default());
        files.iter().any(|b| b.windows(text.len()).any(|w| w == text.as_bytes()))
    };
    // The key itself is not stored, only its hash. Deleted words leave the file.
    assert!(stored(secret) && !stored(&"01".repeat(32)));
    // Whoever still reads an older state holds the words in the journal. They go when that ends.
    let reading = rusqlite::Connection::open(&file).unwrap();
    reading.execute_batch("BEGIN; SELECT * FROM entry;").unwrap();
    assert_eq!(told(log.delete_words(&me)).unwrap(), json!({"deleted": 2, "cleared": false}));
    assert_eq!(text(Some(&me)), Value::Null);
    assert!(stored(secret));
    drop(reading);
    let halt = Arc::<AtomicBool>::default();
    std::thread::scope(|threads| {
        threads.spawn(|| log.tend(&records, &Stop::on(&halt)));
        wait_until("an empty journal", || !stored(secret));
        halt.store(true, std::sync::atomic::Ordering::Release);
    });
    assert!(!stored(secret) && !stored("Six parts"));
    let state = told(log.entry(about, Some(&me))).unwrap()["entry"]["words"]["state"].clone();
    assert_eq!(state, "deleted");
    assert_eq!(told(log.decide(about, "show")).unwrap_err(), Why::bad_parameter);
    // Everything lies in the one file once the log is closed, also when somebody still has it open.
    let open = rusqlite::Connection::open(&file).unwrap();
    assert!(open.query_row("SELECT COUNT(*) FROM entry", [], |r| r.get::<_, u64>(0)).unwrap() > 0);
    note(&other, "the last one", None).unwrap();
    let entries = json!(log.newest().unwrap().0);
    log.close();
    assert!(log.is_offline() && log.look(&now, &me, visit, 5).is_err());
    let alone = f.0.join("alone.sqlite");
    std::fs::copy(&file, &alone).unwrap();
    drop((log, open));
    for file in [&file, &alone] {
        let found = holds(&People::open(file));
        assert_eq!((&found["holds"], &found["entries"]), (&json!(true), &entries));
    }
    // The history does not know of any of this.
    assert_eq!(db.digest(0, 2048).unwrap(), digest);

    // Whatever is changed in a stored log, the check names the entry.
    let record = record::path_of(&path);
    match check_log(&[file.to_str().unwrap(), "--record", record.to_str().unwrap()]) {
        Some((ok, said)) => assert!(ok && said.contains("The log holds."), "{said}"),
        None => eprintln!("skipped: scripts/check_log.py needs python3"),
    }
    let entry_of = |sql: &str| numbers::<1>(&file, sql)[0][0];
    let specimen = entry_of("SELECT seq FROM specimen WHERE number=1");
    let last = entry_of("SELECT MAX(seq) FROM entry");
    let mut changes = vec![
        ("UPDATE entry SET body=replace(body,'\"number\":1','\"number\":2') WHERE seq=4", 4),
        ("UPDATE entry SET utc='2026-01-01T00:00:00Z' WHERE seq=2", 2),
        ("UPDATE entry SET cell=cell+1 WHERE seq=1", 1),
        ("UPDATE entry SET author=zeroblob(32) WHERE seq=5", 5),
        ("DELETE FROM entry WHERE seq=4", 5),
        ("UPDATE entry SET hash=zeroblob(32) WHERE seq=2", 2),
        // What cannot be read at all.
        ("UPDATE entry SET world_key=zeroblob(8) WHERE seq=2", 2),
        ("UPDATE entry SET tick='soon' WHERE seq=3", 3),
        // What lies apart from the entries.
        ("UPDATE words SET value='{}' WHERE state='waiting'", last),
        ("UPDATE words SET salt=NULL WHERE state='waiting'", last),
        ("UPDATE words SET value=NULL,salt=NULL WHERE state='waiting'", last),
        ("UPDATE words SET state='seen' WHERE state='waiting'", last),
        ("DELETE FROM words WHERE state='waiting'", last),
        ("UPDATE specimen SET data=replace(data,'\"generation\":','\"generation\":1') WHERE number=1", specimen),
        ("UPDATE specimen SET organism=organism+1 WHERE number=1", specimen),
        ("UPDATE specimen SET birth_tick=birth_tick+1 WHERE number=1", specimen),
        ("DELETE FROM specimen WHERE number=1", specimen),
    ];
    if died.is_none() {
        let answered = entry_of("SELECT seq FROM entry WHERE kind='watch' AND json_extract(body,'$.track') IS NOT NULL");
        changes.push(("UPDATE track SET data=zeroblob(length(data))", answered));
        changes.push(("DELETE FROM track", answered));
    }
    for (n, (sql, seq)) in changes.iter().enumerate() {
        let changed = f.0.join(format!("changed{n}.sqlite"));
        std::fs::copy(&file, &changed).unwrap();
        let raw = rusqlite::Connection::open(&changed).unwrap();
        assert!(!sql.contains(" entry ") || raw.execute(sql, []).is_err(), "the log lets itself be changed");
        raw.execute_batch("DROP TRIGGER entry_is_not_changed; DROP TRIGGER entry_is_not_removed;").unwrap();
        assert_eq!(raw.execute(sql, []).unwrap(), 1, "{sql}");
        drop(raw);
        let found = holds(&People::open(&changed));
        assert_eq!((&found["holds"], &found["first_bad_seq"]), (&json!(false), &json!(seq)), "{sql}");
        if let Some((ok, said)) = check_log(&[changed.to_str().unwrap()]) {
            let named = said.lines().find(|l| l.starts_with("entry ")).unwrap_or("");
            assert!(!ok && named.starts_with(&format!("entry {seq}:")), "{sql}: {said}");
        }
    }
    // An end that was cut off shows only to somebody who noted the newest hash.
    let short = f.0.join("short.sqlite");
    std::fs::copy(&file, &short).unwrap();
    let raw = rusqlite::Connection::open(&short).unwrap();
    raw.execute_batch("DROP TRIGGER entry_is_not_removed; DELETE FROM words WHERE state='waiting'; DELETE FROM entry WHERE seq=(SELECT MAX(seq) FROM entry)")
        .unwrap();
    drop(raw);
    let newest = People::open(&file).newest().unwrap();
    assert_eq!((json!(newest.0), holds(&People::open(&short))["holds"].clone()), (entries, json!(true)));
    for (log, whole) in [(&file, true), (&short, false)] {
        if let Some((ok, said)) = check_log(&[log.to_str().unwrap(), "--contains", &newest.1]) {
            assert_eq!(ok, whole, "{said}");
        }
    }
    // The counts of looks are made again from the entries when they do not fit.
    let raw = rusqlite::Connection::open(&file).unwrap();
    raw.execute_batch("UPDATE look_place SET visits=7; DELETE FROM look_day").unwrap();
    drop(raw);
    let log = People::open(&file);
    assert_eq!(told(log.looks(&now)).unwrap()["visits"][951], 2);
    assert_eq!(told(log.log(&from_the_newest(), None)).unwrap()["look_days"][0]["places"], 1);
    recorder.finish(PATIENCE);
}

#[test]
fn a_request_that_comes_again_gets_its_first_answer() {
    let f = Folder::new("again");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    run_on(&mut db, &mut w, Some(&recorder), 1500, 1024);
    let origin = records.origin(0).unwrap();
    let view = View::new(w, 0);
    let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
    let file = people::path_of(&path);
    let log = People::open(&file);
    let (me, other) = (author(1), author(2));
    let (watches, answers, specimens, notes) = ("/api/watches", "/api/watch/2/answer", "/api/specimens", "/api/notes");
    // The same browser, address and body are the same request. `id`: two digits, sixteen times.
    let by = |who: Author, address: &str, id: &str, body: Value| {
        let mut body = body;
        body["request_id"] = id.repeat(16).into();
        By::of(who, address, body).unwrap()
    };
    let entries = |log: &People| log.newest().unwrap().0;
    let refused = |reply: people::Reply| told(reply).unwrap_err();

    // A watch: nobody draws a second body, and the tick at which it begins belongs to the answer.
    let open = by(me, watches, "a1", json!({"cell": null}));
    let (new, first) = told(log.open_watch(&here, open, None)).unwrap();
    assert!(new && first["seq"] == 2 && first.get("begin_from_tick").is_none());
    let mut followed = vec![];
    log.watched.take(&mut followed, |_| Some(&view));
    let first = log.with_begin(&open, first, Duration::ZERO);
    assert_eq!(first["begin_from_tick"], 1500);
    assert_eq!(told(log.open_watch(&here, open, None)).unwrap(), (false, first.clone()));
    assert_eq!(told(log.again(&open)).unwrap(), Some(first.clone()));
    let mut none = vec![];
    log.watched.take(&mut none, |_| Some(&view));
    assert!(none.is_empty() && entries(&log) == 2);
    // The id of another browser is another one, and one id is good for one request only.
    assert_eq!(told(log.again(&by(other, watches, "a1", json!({"cell": null})))).unwrap(), None);
    assert_eq!(told(log.again(&by(me, watches, "a1", json!({"cell": 7})))).unwrap_err(), Why::bad_parameter);
    assert_eq!(told(log.again(&by(me, specimens, "a1", json!({"cell": null})))).unwrap_err(), Why::bad_parameter);
    assert_eq!(told(log.again(&By::from(&me))).unwrap(), None);
    for bad in [json!("a1"), json!("g".repeat(32)), json!("a1".repeat(17)), json!(7)] {
        assert_eq!(By::of(me, notes, json!({"request_id": bad})).unwrap_err().why, Why::bad_parameter);
    }

    // The answer to a watch.
    let view_of = |key: &str, _: Option<u32>| (key == origin.key).then_some((0, &view));
    let answer = |log: &People, by: By| log.answer_watch(by, 2, &left(), &records, view_of);
    let leave = by(me, answers, "a2", json!({"answer": "not_finished"}));
    let (new, said) = told(answer(&log, leave)).unwrap();
    assert!(new && said["counts"]["not_finished"] == 1);
    assert_eq!(told(answer(&log, leave)).unwrap(), (false, said.clone()));
    assert_eq!(refused(answer(&log, by(me, answers, "a3", json!({"answer": "not_finished"})))), Why::already_answered);
    assert_eq!(refused(answer(&log, By::from(&me))), Why::already_answered);

    // Words: they are in the answer, and in the file only where they can be deleted.
    let organism = view.life.organisms[0].id;
    let fan = words("Grey fan", "Six parts in a ring.");
    let keep = |log: &People, by: By| log.keep(&here, by, organism, fan.as_ref(), &records);
    let kept = by(me, specimens, "a4", json!({"organism": organism, "name": "Grey fan"}));
    let card = told(keep(&log, kept)).unwrap().1;
    assert_eq!(card["words"]["name"], "Grey fan");
    assert_eq!(told(keep(&log, kept)).unwrap(), (false, card.clone()));
    assert_eq!(refused(keep(&log, by(me, specimens, "a5", json!({"organism": organism})))), Why::already_kept);

    // Many at once, and only one of them is stored.
    let write = |log: &People, by: By| {
        let note = Note { tick: None, cell: None, organism: None, about_seq: None, words: words("", "eleven of them") };
        told(log.note(&here, by, &note, &records))
    };
    let before = entries(&log);
    let same = by(me, notes, "a6", json!({"text": "eleven of them"}));
    let told_all: Vec<(bool, Value)> = std::thread::scope(|threads| {
        let all: Vec<_> = (0..8).map(|_| threads.spawn(|| write(&log, same).unwrap())).collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(told_all.iter().filter(|t| t.0).count(), 1);
    assert!(told_all.iter().all(|t| t.1 == told_all[0].1 && t.1["words"]["text"] == "eleven of them"));
    assert_eq!(entries(&log), before + 1);
    // No limit refuses what is stored already.
    for n in 0..19 {
        write(&log, by(me, notes, &format!("{n:02}"), json!({"n": n}))).unwrap();
    }
    assert_eq!(write(&log, by(me, notes, "a7", json!({}))).unwrap_err(), Why::limit_notes);
    assert_eq!(write(&log, same).unwrap(), (false, told_all[0].1.clone()));

    // After a restart nobody follows the body any more, and the answers are the same.
    let total = entries(&log);
    log.close();
    drop(log);
    let log = People::open(&file);
    for (by, first) in [(open, &first), (leave, &said), (kept, &card), (same, &told_all[0].1)] {
        assert_eq!(told(log.again(&by)).unwrap().as_ref(), Some(first));
    }
    assert_eq!(told(log.open_watch(&here, open, None)).unwrap(), (false, first.clone()));
    // Deleted words are in no answer, not even in one that is given again.
    told(log.delete_words(&me)).unwrap();
    let after = told(log.again(&kept)).unwrap().unwrap();
    assert_eq!(after["words"], json!({"state": "deleted", "name": null, "text": null, "signed": null}));
    assert_eq!((&after["number"], &after["digest"]), (&card["number"], &card["digest"]));
    assert_eq!((entries(&log), holds(&log)["holds"].clone()), (total, json!(true)));
    log.close();
    let stored = std::fs::read(&file).unwrap();
    assert!(!stored.windows(8).any(|b| b == b"Grey fan"));

    // A log from before there were ids and secrets goes on, and the script reads it without them.
    let raw = rusqlite::Connection::open(&file).unwrap();
    raw.execute_batch("DROP TABLE request; DROP TABLE secret").unwrap();
    drop(raw);
    if let Some((ok, said)) = check_log(&[file.to_str().unwrap()]) {
        assert!(ok, "{said}");
    }
    let log = People::open(&file);
    assert!(told(log.open_watch(&here, open, None)).unwrap().0);
    // The secret of that day is gone, so it could draw nothing more: another one took its place.
    let draws = holds(&log)["draws"].clone();
    assert_eq!(draws, json!({"checked": 0, "waiting": 1, "lost": 1}));
    recorder.finish(PATIENCE);
}

#[test]
fn the_log_takes_so_much_and_no_more() {
    let f = Folder::new("limits");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    run_on(&mut db, &mut w, Some(&recorder), 1500, 1024);
    let origin = records.origin(0).unwrap();
    let view = View::new(w, 0);
    let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
    let file = people::path_of(&path);
    // Each opening forgets the entries of the last minute, as a restart does.
    let open = || People::open(&file);
    let (me, other) = (author(1), author(2));

    let log = open();
    let draw = |log: &People, who: &Author, cell: Option<u64>| {
        told(log.open_watch(&here, who, cell)).map(|w| w.1["seq"].as_u64().unwrap())
    };
    let watch = |log: &People, who: &Author| draw(log, who, None);
    let view_of = |key: &str, _: Option<u32>| (key == origin.key).then_some((0, &view));
    let leave = |log: &People, who: &Author, seq: u64| told(log.answer_watch(who, seq, &left(), &records, view_of));
    // As many bodies at once as the simulation follows, and a few for each browser. Then one has to end
    // first, and the refusal says when that will be.
    let mut open_ones = vec![];
    for n in 0..watch::MOST {
        let who = author(100 + (n / people::OWN_WATCHES) as u8);
        open_ones.push((watch(&log, &who).unwrap(), who));
        if n + 1 == people::OWN_WATCHES {
            assert_eq!(watch(&log, &who).unwrap_err(), Why::try_again);
        }
    }
    let full = log.open_watch(&here, &other, None).unwrap().unwrap_err();
    let seconds = full.json()["error"]["values"]["seconds"].as_u64().unwrap();
    assert!(full.why == Why::try_again && (1500..=1800).contains(&seconds), "{seconds}");
    // An answer gives its place back at once, a watch without one when its time is over.
    leave(&log, &open_ones[0].1, open_ones[0].0).unwrap();
    watch(&log, &other).unwrap();
    assert_eq!(watch(&log, &other).unwrap_err(), Why::try_again);
    let mut followed = vec![];
    log.watched.take(&mut followed, |_| Some(&view));
    followed.iter().for_each(|f| f.end());
    watch(&log, &other).unwrap();

    // Forty a day for one browser. Each opening of the log forgets the last minute.
    let mut last = 0;
    for _ in 0..10 {
        let log = open();
        for _ in 0..4 {
            last = watch(&log, &me).unwrap();
        }
    }
    let log = open();
    assert_eq!(watch(&log, &me).unwrap_err(), Why::limit_watches);
    // The answer to an open watch is taken whatever the limits say.
    assert_eq!(leave(&log, &other, last).unwrap_err(), Why::not_your_watch);
    leave(&log, &me, last).unwrap();

    // Of one body drawn from all, only one answer counts for the share of bodies; of those drawn in a
    // chosen place none does.
    let counts = |log: &People| told(log.watches(&here, 366)).unwrap();
    let n = |of: &Value| of.as_object().unwrap().values().map(|v| v.as_u64().unwrap()).sum::<u64>();
    let (all, by_lot) = (n(&counts(&log)["counts"]), n(&counts(&log)["counts_by_lot"]));
    let cell = view.life.organisms[0].cell as u64;
    for who in [author(50), author(51)] {
        let seq = draw(&log, &who, Some(cell)).unwrap();
        leave(&log, &who, seq).unwrap();
    }
    let now = counts(&log);
    assert_eq!((n(&now["counts"]), n(&now["counts_by_lot"])), (all + 2, by_lot));

    let log = open();
    let ids: Vec<u64> = view.life.organisms.iter().map(|o| o.id).collect();
    for id in &ids[..20] {
        told(log.keep(&here, &me, *id, None, &records)).unwrap();
    }
    assert_eq!(told(log.keep(&here, &me, ids[20], None, &records)).unwrap_err(), Why::limit_specimens);
    told(log.keep(&here, &other, ids[20], None, &records)).unwrap();
    let note = |log: &People, who: &Author| {
        let note = Note { tick: Some(3), cell: None, organism: None, about_seq: None, words: words("", "x") };
        told(log.note(&here, who, &note, &records))
    };
    for _ in 20..30 {
        note(&log, &me).unwrap();
    }
    // Thirty in a minute from one browser, sixty from all together.
    assert_eq!(note(&log, &me).unwrap_err(), Why::log_busy);
    for n in 31..60 {
        note(&log, &author(60 + n % 2)).unwrap();
    }
    let visits = ["5b1f0c7e2a9d4438", "5b1f0c7e2a9d4439"];
    let look = |log: &People, n: u8, cell: u64| told(log.look(&here, &author(n), visits[0], cell));
    assert_eq!(look(&log, 3, 7).unwrap_err(), Why::log_busy);
    assert_eq!(told(log.place_looks(&here, 7)).unwrap()["visits"], 0);
    let log = open();
    for _ in 30..40 {
        note(&log, &me).unwrap();
    }
    assert_eq!(note(&log, &me).unwrap_err(), Why::limit_notes);
    // The refused look was not remembered as seen.
    assert_eq!(look(&log, 3, 7).unwrap().1["stored"], true);

    // Looks never take all the places of a minute, neither of one browser nor of all.
    let log = open();
    for cell in 0..12 {
        look(&log, 4, 100 + cell).unwrap();
    }
    assert_eq!(look(&log, 4, 112).unwrap_err(), Why::log_busy);
    for n in 12..40 {
        look(&log, 5 + (n / 12) as u8, 100 + n).unwrap();
    }
    assert_eq!(look(&log, 9, 200).unwrap_err(), Why::log_busy);
    note(&log, &author(9)).unwrap();
    let days = told(log.log(&from_the_newest(), None)).unwrap()["look_days"].clone();
    assert_eq!((&days[0]["looks"], &days[0]["places"]), (&json!(41), &json!(41)));

    // Watches opened long ago and never answered count as not finished.
    let raw = rusqlite::Connection::open(&file).unwrap();
    let before = counts(&log)["counts"]["not_finished"].as_u64().unwrap();
    raw.execute(
        "INSERT INTO entry SELECT (SELECT MAX(seq)+1 FROM entry),'2026-01-02T03:04:05Z',kind,world_key,tick,cell,organism,body,NULL,author,prev,hash
         FROM entry WHERE seq=2",
        [],
    )
    .unwrap();
    let now = counts(&log);
    assert_eq!(now["counts"]["not_finished"], before + 1);
    let days = |now: &Value| -> Vec<Value> {
        now["days"].as_array().unwrap().iter().map(|d| d["counts"]["not_finished"].clone()).collect()
    };
    assert_eq!(days(&now), [json!(1), json!(before)]);
    assert_eq!(told(log.watches(&here, 1)).unwrap()["days"].as_array().unwrap().len(), 1);
    // An answer that comes later is kept, and the numbers of that day stay.
    let old = numbers::<1>(&file, "SELECT MAX(seq) FROM entry")[0][0];
    let said = Answer { answer: "moved_by_itself".into(), from_tick: Some(1500), ..left() };
    // The world of that watch does not run here any more.
    let late = told(log.answer_watch(&open_ones[1].1, old, &said, &records, |_, _| None)).unwrap().1;
    assert_eq!((&late["late"], &late["answer"], &late["measured"]), (&json!(true), &json!("moved_by_itself"), &Value::Null));
    assert_eq!((&counts(&log)["counts"], days(&counts(&log))), (&now["counts"], days(&now)));

    // Without its file the log says so and keeps nothing. It is not begun anew.
    let nowhere = People::open(&f.0.join("no/such/folder.sqlite"));
    assert!(nowhere.is_offline());
    assert!(nowhere.look(&here, &me, "5b1f0c7e2a9d4438", 7).is_err() && nowhere.looks(&here).is_err());
    recorder.finish(PATIENCE);
}

#[test]
fn the_lines_of_specimens_are_counted_at_each_copy() {
    const EVERY: u64 = 1024;
    let f = Folder::new("collection");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    let origin = records.origin(0).unwrap();
    let log = People::open(&people::path_of(&path));
    let halt = Arc::<AtomicBool>::default();
    let card = |line_ended: bool| {
        let ask = Collection { before: record::ID_MAX, limit: 48, line_ended, world_key: Some(origin.key.clone()) };
        told(log.specimens(&ask, None, &[origin.key.clone()])).unwrap()
    };
    let mut seen = BTreeSet::new();
    std::thread::scope(|threads| {
        threads.spawn(|| log.tend(&records, &Stop::on(&halt)));
        for round in 1..=11 {
            run_on(&mut db, &mut w, Some(&recorder), round * EVERY, EVERY);
            // Some of these are kept while the count of this copy is still going on.
            let items = || card(false)["items"].as_array().unwrap().clone();
            let before: Vec<Value> = items();
            wait_until("the count of a copy", || {
                items().iter().all(|i| {
                    let kept_later = i["tick"] == w.tick && !before.contains(i);
                    let status = &i["status"];
                    kept_later || status["line_ended"] == true || status["at_tick"] == w.tick
                })
            });
            let births = numbers::<3>(&record::path_of(&path), "SELECT id,first_parent,second_parent FROM births ORDER BY id");
            for item in items() {
                let (id, status) = (item["organism"].as_u64().unwrap(), &item["status"]);
                let mut family = BTreeSet::from([id]);
                for [child, a, b] in &births {
                    if family.contains(a) || family.contains(b) {
                        family.insert(*child);
                    }
                }
                family.remove(&id);
                let awake: BTreeSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
                let dormant: BTreeSet<u64> = w.life.spores.iter().map(|s| s.id).collect();
                let (living, resting) = (family.intersection(&awake).count(), family.intersection(&dormant).count());
                let state = if awake.contains(&id) { "awake" } else if dormant.contains(&id) { "dormant" } else { "dead" };
                let ended = state == "dead" && living + resting == 0;
                assert_eq!((&status["living"], &status["dormant"]), (&json!(living), &json!(resting)), "{item}");
                assert_eq!((&status["state"], &status["line_ended"]), (&json!(state), &json!(ended)), "{item}");
                seen.insert((state, ended, living > 0));
            }
            // Five more: children with little energy, whose lines may end.
            let view = View::new(w.clone(), 0);
            let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
            let mut poor: Vec<_> = view.life.organisms.iter().collect();
            poor.sort_by_key(|o| (std::cmp::Reverse(o.birth_tick / 64), o.atp_uj, o.id));
            for o in &poor[..5] {
                let _ = log.keep(&here, &author(round as u8), o.id, None, &records).unwrap();
            }
        }
        halt.store(true, std::sync::atomic::Ordering::Release);
    });
    let (all, ended) = (card(false), card(true));
    assert!(all["total"].as_u64() > ended["total"].as_u64() && ended["total"].as_u64() > Some(0), "{seen:?}");
    assert!(ended["items"].as_array().unwrap().iter().all(|i| i["status"]["line_ended"] == true));
    assert!(seen.contains(&("dead", false, true)) && seen.contains(&("dead", true, false)), "{seen:?}");
    recorder.finish(PATIENCE);
    // What the collection says is in no entry, so the script counts it again from the family record.
    log.close();
    let (file, record) = (people::path_of(&path), record::path_of(&path));
    let check = || check_log(&[file.to_str().unwrap(), "--record", record.to_str().unwrap()]);
    if let Some((ok, said)) = check() {
        assert!(ok, "{said}");
        let raw = rusqlite::Connection::open(&file).unwrap();
        raw.execute("UPDATE standing SET living=living+1 WHERE number=1", []).unwrap();
        drop(raw);
        let (ok, said) = check().unwrap();
        assert!(!ok && said.contains("specimen 1: the collection says"), "{said}");
    }
}

#[test]
fn the_log_comes_back_after_a_fault() {
    const EVERY: u64 = 1024;
    let f = Folder::new("locked");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    let origin = records.origin(0).unwrap();
    let file = people::path_of(&path);
    let log = People::open(&file);
    run_on(&mut db, &mut w, Some(&recorder), EVERY, EVERY);
    let view = View::new(w.clone(), 0);
    let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
    told(log.keep(&here, &author(1), view.life.organisms[0].id, None, &records)).unwrap();
    let counted_at = || {
        let ask = Collection { before: record::ID_MAX, limit: 1, line_ended: false, world_key: None };
        told(log.specimens(&ask, None, &[])).unwrap()["items"][0]["status"]["at_tick"].clone()
    };
    let halt = Arc::<AtomicBool>::default();
    std::thread::scope(|threads| {
        threads.spawn(|| log.tend(&records, &Stop::on(&halt)));
        run_on(&mut db, &mut w, Some(&recorder), 2 * EVERY, EVERY);
        wait_until("the count of a copy", || counted_at() == 2 * EVERY);
        // Somebody holds the file for longer than a write waits, and a copy is stored meanwhile.
        let holder = rusqlite::Connection::open(&file).unwrap();
        holder.execute_batch("BEGIN IMMEDIATE").unwrap();
        run_on(&mut db, &mut w, Some(&recorder), 3 * EVERY, EVERY);
        assert!(log.look(&here, &author(1), "5b1f0c7e2a9d4438", 7).is_err());
        wait_until("a log that is offline", || log.is_offline());
        std::thread::sleep(Duration::from_secs(4));
        assert!(log.is_offline());
        assert_eq!(counted_at(), 2 * EVERY);
        // Nobody writes anything, and still it is open again, and the copy is counted.
        drop(holder);
        wait_until("an open log", || !log.is_offline());
        wait_until("the count of the copy", || counted_at() == 3 * EVERY);
        run_on(&mut db, &mut w, Some(&recorder), 4 * EVERY, EVERY);
        wait_until("the count of the next copy", || counted_at() == 4 * EVERY);
        halt.store(true, std::sync::atomic::Ordering::Release);
    });
    assert_eq!(told(log.look(&here, &author(1), "5b1f0c7e2a9d4438", 7)).unwrap().1["visits"], 1);
    assert_eq!(holds(&log)["holds"], true);
    recorder.finish(PATIENCE);
}

#[test]
fn a_locked_record_loses_nothing() {
    let f = Folder::new("held");
    let make = |name: &str, held: bool| {
        let path = f.0.join(format!("{name}.sqlite"));
        let file = record::path_of(&path);
        let mut db = History::open(&path).unwrap();
        let mut w = World::new(SEED).unwrap();
        db.create(0, "canonical", &w).unwrap();
        let (recorder, records, _) = take_up(&path, &mut db, true, false);
        run_on(&mut db, &mut w, Some(&recorder), 600, 256);
        records.reader(0, 600).unwrap();
        assert!(!records.is_offline(0));
        let holder = held.then(|| {
            let holder = rusqlite::Connection::open(&file).unwrap();
            holder.execute_batch("BEGIN IMMEDIATE").unwrap();
            holder
        });
        run_on(&mut db, &mut w, Some(&recorder), 1500, 256);
        if let Some(holder) = holder {
            wait_until("a record that is offline", || records.is_offline(0));
            // What is on record is still answered, the rest is refused without a long wait.
            assert!(records.reader(0, 600).is_ok());
            let asked = Instant::now();
            assert!(records.reader(0, 1500).is_err() && asked.elapsed() < Duration::from_secs(2));
            std::thread::sleep(Duration::from_secs(3));
            drop(holder);
            wait_until("a record that is open", || !records.is_offline(0));
        }
        run_on(&mut db, &mut w, Some(&recorder), 2300, 256);
        records.reader(0, 2300).unwrap();
        recorder.finish(PATIENCE);
        file
    };
    same_record(&make("free", false), &make("held", true));

    // One that is held until the end does not keep the server from ending.
    let path = f.0.join("late.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    records.reader(0, 0).unwrap();
    let holder = rusqlite::Connection::open(record::path_of(&path)).unwrap();
    holder.execute_batch("BEGIN IMMEDIATE").unwrap();
    run_on(&mut db, &mut w, Some(&recorder), 64, 256);
    let asked = Instant::now();
    recorder.finish(PATIENCE);
    assert!(asked.elapsed() < Duration::from_secs(30), "{:?}", asked.elapsed());
}

#[test]
fn genes_from_before_the_record_are_not_called_those_of_birth() {
    let f = Folder::new("genes");
    let path = f.0.join("w.sqlite");
    // A world that was at tick 3,000 when its history began. The engine knows its newest births only.
    let mut w = World::new(SEED).unwrap();
    w.advance(3000).unwrap();
    while w.life.lineage_log.len() > w.life.organisms.len() / 2 {
        w.life.lineage_log.pop_front();
    }
    let logged: BTreeSet<u64> = w.life.lineage_log.iter().map(|r| r.child_id).collect();
    let awake: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
    let (known, older): (Vec<u64>, Vec<u64>) = awake.iter().partition(|id| logged.contains(id));
    assert!(known.len() > 2 && older.len() > 2);
    // What a virus does: other genes, and a host that counts it.
    let infect = |w: &mut World, id: u64| {
        let o = w.life.organisms.iter_mut().find(|o| o.id == id).unwrap();
        o.genome.pigment_nm += 1;
        o.genome.loci[0].weights[0] += 1;
        w.patho.hosts.entry(id).or_default().total_transductions += 1;
    };
    infect(&mut w, older[0]);
    infect(&mut w, known[0]);
    let mut db = History::open(&path).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    let origin = records.origin(0).unwrap();
    let genes = |w: &World, id: u64| {
        let o = w.life.organisms.iter().find(|o| o.id == id).unwrap();
        format!("{:016x}", o.genome_hash())
    };
    let fate = |id: u64| records.fate(0, &origin, id, &w).unwrap().unwrap();
    let source = |id: u64| fate(id)["birth_genes"].clone();
    assert_eq!([source(older[0]), source(older[1]), source(known[0])], ["unknown", "first_copy", "recorded"]);
    assert_eq!(fate(older[1])["genome_hash"], genes(&w, older[1]));
    assert_ne!(fate(known[0])["genome_hash"], genes(&w, known[0]));
    let ask = LineAsk { id: older[0], second: false, from_step: 0, limit: 1 };
    let line = records.line(0, &origin, w.tick, &ask).unwrap().unwrap();
    assert_eq!((&line["steps"][0]["birth_genes"], &line["steps"][0]["genome_hash"]), (&json!("unknown"), &Value::Null));
    assert_eq!(fate(older[0])["genome_hash"], Value::Null, "nobody knows what it was born with");

    // Kept bodies say the same.
    let view = View::new(w.clone(), 0);
    let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
    let log = People::open(&people::path_of(&path));
    let keep = |id: u64| {
        let k = told(log.keep(&here, &author(1), id, None, &records)).unwrap().1;
        [k["birth_genes"].clone(), k["genes_changed_since_birth"].clone(), k["genes_match"].clone()]
    };
    assert_eq!(keep(older[0]), [json!("unknown"), json!(true), Value::Null]);
    assert_eq!(keep(older[1]), [json!("first_copy"), json!(false), json!(true)]);
    assert_eq!(keep(known[0]), [json!("recorded"), json!(true), json!(false)]);
    assert_eq!(keep(known[1]), [json!("recorded"), json!(false), json!(true)]);

    // A portrait shows the genes that the body had in that copy.
    let file = record::path_of(&path);
    let portrait = |w: &World, id: u64| {
        records.portrait(0, &origin, w.tick, w.tick, id).unwrap().unwrap()["genome_hash"].clone()
    };
    for id in [older[0], older[1], known[0], known[1]] {
        assert_eq!(portrait(&w, id), genes(&w, id));
    }
    recorder.finish(PATIENCE);

    // A record from before these tables gets the first one from the first copy.
    let raw = rusqlite::Connection::open(&file).unwrap();
    let all = table(&file, "SELECT * FROM first_genes ORDER BY id");
    raw.execute_batch("DELETE FROM first_genes").unwrap();
    drop(raw);
    let (recorder, records, _) = take_up(&path, &mut db, false, false);
    records.reader(0, w.tick).unwrap();
    assert_eq!(table(&file, "SELECT * FROM first_genes ORDER BY id"), all);
    recorder.finish(PATIENCE);
}

#[test]
fn what_people_did_to_a_copy_is_an_event() {
    let f = Folder::new("events");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    w.geo.trigger_impact(1);
    w.geo.solar_factor *= 0.75;
    db.create(0, "copy", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, false);
    run_on(&mut db, &mut w, Some(&recorder), 200, 128);
    let probe = Change { tick: 0, kind: PhysicalProbeKind::ThermalPulse, cell: 17, magnitude: 1.0 };
    db.change(0, &mut w, probe).unwrap();
    let origin = records.origin(0).unwrap();
    let series = records.series(0, &origin, 200, &Pages { from: 0, limit: 1 }).unwrap().unwrap();
    let events = series["events"].as_array().unwrap();
    let named: Vec<_> = events.iter().map(|e| (e["tick"].as_u64().unwrap(), e["kind"].as_str().unwrap())).collect();
    assert_eq!(named, [(0, "less_light"), (1, "impact"), (200, "field_probe")]);
    assert!(events.iter().all(|e| e["by_people"] == true));
    assert!(events[1]["cell"].is_u64() && events[0]["cell"].is_null());
    recorder.finish(PATIENCE);
}

#[test]
fn a_cell_from_a_vent_ends_the_line_of_its_descendants() {
    let f = Folder::new("vent");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    db.create(0, "canonical", &World::new(SEED).unwrap())
        .unwrap();
    let (recorder, records, mut w) = take_up(&path, &mut db, true, false);
    // The engine makes such a cell only after everything has died, so this one is put in by hand.
    let mut rows = Rows::after(&w);
    w.step().unwrap();
    let mut cell = w.life.organisms[0].clone();
    (cell.id, cell.parent, cell.second_parent) = (900, 0, 0);
    (cell.birth_tick, cell.generation) = (w.tick, 0);
    let mut child = cell.clone();
    (child.id, child.parent, child.generation) = (901, 900, 1);
    w.life.organisms.push(cell);
    w.life.abiogenesis_events += 1;
    rows.observe(&w);
    w.tick += 1;
    child.birth_tick = w.tick;
    w.life.lineage_log.push_back(sim_life::LineageRecord {
        child_id: 901,
        parent_a: 900,
        parent_b: 0,
        birth_tick: w.tick,
        generation: 1,
        genome_hash: child.genome_hash(),
    });
    w.life.organisms.push(child);
    rows.observe(&w);
    recorder.rows(0, rows);
    let origin = records.origin(0).unwrap();
    let ask = LineAsk {
        id: 901,
        second: true,
        from_step: 0,
        limit: 128,
    };
    let line = records.line(0, &origin, w.tick, &ask).unwrap().unwrap();
    let end = json!({"kind": "vent_cell", "id": 900, "tick": 1, "generation": 0, "founders": null, "missing_id": null});
    assert_eq!((&line["end"], &line["steps_back"]), (&end, &json!(1)));
    assert_eq!(line["births"], json!({"with_two_parents": 0, "total": 1}));
    let fate = records.fate(0, &origin, 900, &w).unwrap().unwrap();
    assert_eq!(fate["descendants"]["living"], 1);
    recorder.finish(PATIENCE);
}

/// Number of worlds whose record has a hole that was not looked into yet.
const HOLES: &str = "SELECT COUNT(hole_to) FROM world";

#[test]
fn a_record_that_is_put_back_keeps_its_hole() {
    let f = Folder::new("cut");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    db.create(0, "canonical", &World::new(SEED).unwrap())
        .unwrap();
    let (recorder, _, mut w) = take_up(&path, &mut db, true, false);
    run_on(&mut db, &mut w, Some(&recorder), 512, 256);
    recorder.finish(PATIENCE);
    let file = record::path_of(&path);
    for (from, to, tick, left) in [
        (100, 300, 400, "Integer(100)|Integer(300)|"),
        (100, 300, 200, "Integer(100)|Integer(200)|"),
        (150, 200, 100, "Null|Null|"),
    ] {
        rusqlite::Connection::open(&file)
            .unwrap()
            .execute("UPDATE world SET hole_from=?1,hole_to=?2", [from, to])
            .unwrap();
        let mut record = record::Record::open(&file, &db, false).unwrap();
        record.cut(0, tick).unwrap();
        assert_eq!(table(&file, "SELECT hole_from,hole_to FROM world"), [left]);
    }
}

#[test]
fn a_record_that_missed_ticks_completes_itself() {
    let f = Folder::new("holes");
    let make = |name: &str, recorded: &[(u64, bool)]| {
        let path = f.0.join(format!("{name}.sqlite"));
        let mut db = History::open(&path).unwrap();
        db.create(0, "canonical", &World::new(SEED).unwrap())
            .unwrap();
        let mut fresh = true;
        for &(end, with_record) in recorded {
            if with_record {
                let (recorder, records, mut w) = take_up(&path, &mut db, fresh, false);
                run_on(&mut db, &mut w, Some(&recorder), end, 256);
                records.reader(0, end).unwrap();
                let copies = db.copies(0).unwrap();
                wait_until("bodies of all copies", || {
                    records.reader(0, end).unwrap().copies(0, end).unwrap() == copies
                });
                wait_until("all deaths", || {
                    table(&record::path_of(&path), HOLES) == ["Integer(0)|"]
                });
                recorder.finish(PATIENCE);
                fresh = false;
            } else {
                let head = db.resume(0).unwrap();
                let mut w = db.restore(0, head).unwrap();
                run_on(&mut db, &mut w, None, end, 256);
            }
        }
        record::path_of(&path)
    };
    let whole = make("whole", &[(2300, true)]);
    assert_eq!(table(&whole, "SELECT tick FROM series"), ["Integer(0)|", "Integer(2048)|"]);
    // Stopped and started again, once with ticks and copies in between that nobody recorded.
    same_record(&whole, &make("restarted", &[(700, true), (2300, true)]));
    let holes = make("holes", &[(300, true), (2100, false), (2300, true)]);
    same_record(&whole, &holes);
    let world = "SELECT head,deaths_from,hole_from,hole_to,births,births_two,founders,start_count FROM world";
    assert_eq!(table(&whole, world), table(&holes, world));

    // So does a history from before there was a record: its ticks are few enough to compute again.
    let old = make("old", &[(2100, false), (2300, true)]);
    same_record(&whole, &old);
    assert_eq!(table(&whole, world), table(&old, world));
}

#[test]
fn an_older_history_says_which_deaths_it_does_not_know() {
    let f = Folder::new("old");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    run_on(&mut db, &mut w, None, 1024, 1024);
    // From here on it goes another way than this engine would, as after a change of the engine.
    w = World::new(SEED).unwrap();
    w.life.mutations_enabled = false;
    w.advance(1024).unwrap();
    run_on(&mut db, &mut w, None, 2048, 1024);
    let (recorder, records, w) = take_up(&path, &mut db, false, false);
    let origin = records.origin(0).unwrap();
    let alive: BTreeSet<u64> = w
        .life
        .organisms
        .iter()
        .map(|o| o.id)
        .chain(w.life.spores.iter().map(|s| s.id))
        .collect();
    let dead = (1..w.life.births)
        .find(|id| !alive.contains(id))
        .expect("somebody has died");
    // The older ticks are computed again, but do not lead to the stored copy of tick 2,048.
    let file = record::path_of(&path);
    wait_until("the end of the search", || {
        records.reader(0, 2048).unwrap();
        table(&file, HOLES) == ["Integer(0)|"]
    });
    assert_eq!(
        table(&file, "SELECT start_tick,deaths_from FROM world"),
        ["Integer(0)|Integer(2048)|"]
    );
    assert_eq!(
        records.reader(0, 2048).unwrap().deaths_from(0).unwrap(),
        2048
    );
    let fate = records.fate(0, &origin, dead, &w).unwrap().unwrap();
    assert_eq!(
        fate["death"],
        json!({"tick": null, "cause": "not_recorded"})
    );
    let view = View::new(w.clone(), 0);
    let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
    let log = People::open(&people::path_of(&path));
    let refused = log.keep(&here, &author(1), dead, None, &records).unwrap().unwrap_err();
    assert_eq!((refused.why, &refused.json()["error"]["values"]["from_tick"]), (Why::deaths_not_recorded, &json!(2048)));
    assert_eq!(
        (&fate["state"], &fate["cell"]),
        (&json!("dead"), &Value::Null)
    );
    recorder.finish(PATIENCE);

    // The database is replaced by another one: its record is put aside, not mixed in.
    drop(db);
    for name in ["w.sqlite", "w.sqlite-wal", "w.sqlite-shm"] {
        let _ = std::fs::remove_file(f.0.join(name));
    }
    let mut db = History::open(&path).unwrap();
    db.create(0, "canonical", &World::new(SEED + 1).unwrap())
        .unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, false, false);
    records.reader(0, 0).unwrap();
    assert_eq!(
        table(&file, "SELECT seed FROM world"),
        [format!("Integer({})|", SEED + 1)]
    );
    let kept = file.with_extension(format!("{}.sqlite", origin.key));
    assert_eq!(
        table(&kept, "SELECT seed FROM world"),
        [format!("Integer({SEED})|")]
    );
    recorder.finish(PATIENCE);
}

#[test]
fn thinned_copies_keep_their_bodies_and_can_be_computed_again() {
    let all: Vec<u64> = (0..200).map(|k| 40_000 + k * 8192).collect();
    let spare: BTreeSet<u64> = history::spare_copies(&all).collect();
    assert!(!spare.contains(&40_000) && all[168..].iter().all(|t| !spare.contains(t)));
    assert_eq!(spare.len(), 167);
    let on_grid: Vec<u64> = (0..100).map(|k| k * 8192).collect();
    let spare: Vec<u64> = history::spare_copies(&on_grid).collect();
    assert!(spare.iter().all(|t| t % 65_536 != 0));
    assert_eq!(spare.len(), 68 - 9);

    let f = Folder::new("thin");
    let path = f.0.join("w.sqlite");
    let mut db = History::open(&path).unwrap();
    let mut w = World::new(SEED).unwrap();
    db.create(0, "canonical", &w).unwrap();
    let (recorder, records, _) = take_up(&path, &mut db, true, true);
    run_on(&mut db, &mut w, Some(&recorder), 40 * 64, 64);
    recorder.finish(PATIENCE);
    let kept: Vec<u64> = [0].into_iter().chain((9..=40).map(|k| k * 64)).collect();
    assert_eq!(db.copies(0).unwrap(), kept);
    let reader = record::Reader::open(&record::path_of(&path)).unwrap();
    assert_eq!(reader.copies(0, u64::MAX).unwrap().len(), 41);
    let origin = records.origin(0).unwrap();
    let p = records
        .portrait(0, &origin, w.tick, 128, 1)
        .unwrap()
        .unwrap();
    assert_eq!((&p["tick"], &p["id"]), (&json!(128), &json!(1)));
    let mut again = World::new(SEED).unwrap();
    again.advance(500).unwrap();
    assert_eq!(
        db.restore(0, 500).unwrap().hash().unwrap(),
        again.hash().unwrap()
    );
}

/// CPU time of this thread, which other programs on the machine do not add to.
#[cfg(target_os = "linux")]
fn cpu() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) },
        0
    );
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

/// What recording costs the simulation thread, in pairs of 64 ticks from the same state, with and
/// without it, in alternating order. Prints the numbers and the state hash after the first pair.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "takes minutes and needs a mature world in GENESIS_BENCH_WORLD"]
fn recording_costs_the_simulation_less_than_one_percent() {
    let file = std::env::var("GENESIS_BENCH_WORLD").expect("GENESIS_BENCH_WORLD");
    let pairs = std::env::var("GENESIS_BENCH_PAIRS").map_or(8, |n| n.parse().unwrap());
    let f = Folder::new("bench");
    let path = f.0.join("w.sqlite");
    // All parallel work of the engine runs in the one thread whose time is taken.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let mut plain = history::unpack(&std::fs::read(&file).unwrap()).unwrap();
        let mut db = History::open(&path).unwrap();
        db.create(0, "canonical", &plain).unwrap();
        let (recorder, records, mut recorded) = take_up(&path, &mut db, true, false);
        let (mut without, mut with, mut own, mut watching) = (0.0, 0.0, 0.0, 0.0);
        let mut shares = vec![];
        // As many watches as the server follows at once.
        let origin = records.origin(0).unwrap();
        let mut followed = vec![];
        for pair in 0..pairs {
            if pair % 4 == 0 {
                followed.drain(..).for_each(|f: watch::Followed| f.end());
                // Opened again, since the log takes only so many entries a minute.
                let log = People::open(&people::path_of(&path));
                let view = View::new(recorded.clone(), 0);
                let here = Here { world: 0, origin: &origin, now: &view, runs: true, prepared: false };
                for n in 0..watch::MOST {
                    told(log.open_watch(&here, &author((pair + n) as u8), None)).unwrap();
                }
                log.watched.take(&mut followed, |_| Some(&recorded));
                assert_eq!(followed.len(), watch::MOST);
            }
            let mut legs = [0.0; 2];
            for leg in [pair % 2, 1 - pair % 2] {
                let start = cpu();
                if leg == 0 {
                    for _ in 0..64 {
                        plain.step().unwrap();
                    }
                } else {
                    let mut rows = Rows::after(&recorded);
                    for _ in 0..64 {
                        recorded.step().unwrap();
                        let before = cpu();
                        rows.observe(&recorded);
                        let between = cpu();
                        followed.iter_mut().for_each(|f| f.observe(&recorded));
                        own += between - before;
                        watching += cpu() - between;
                    }
                    let before = cpu();
                    recorder.rows(0, rows);
                    own += cpu() - before;
                }
                legs[leg] = cpu() - start;
            }
            without += legs[0];
            with += legs[1];
            shares.push(legs[1] / legs[0] - 1.0);
            if pair == 0 {
                println!(
                    "tick {}: without {}, with {}",
                    plain.tick,
                    plain.hash().unwrap(),
                    recorded.hash().unwrap()
                );
            }
            assert_eq!(plain.hash().unwrap(), recorded.hash().unwrap());
        }
        let start = cpu();
        for _ in 0..10 {
            std::hint::black_box(Bodies::of(&recorded));
        }
        let bodies = (cpu() - start) / 10.0;
        let ticks = pairs as f64 * 64.0;
        shares.sort_by(f64::total_cmp);
        println!(
            "{file}: {} awake, {} dormant",
            recorded.life.organisms.len(),
            recorded.life.spores.len()
        );
        println!(
            "{ticks} ticks: {:.3} ms a tick without, {:.3} ms with",
            1e3 * without / ticks,
            1e3 * with / ticks
        );
        println!(
            "median difference of the pairs {:+.3} %",
            100.0 * shares[shares.len() / 2]
        );
        println!(
            "following {} bodies {:.2} us a tick, {:.4} %",
            followed.len(),
            1e6 * watching / ticks,
            100.0 * watching / without
        );
        println!(
            "own time of recording {:.2} us a tick, {:.4} %",
            1e6 * own / ticks,
            100.0 * own / without
        );
        let share = bodies / 8192.0 / (without / ticks);
        println!(
            "bodies of a copy {:.1} ms every 8192 ticks, {:.4} %",
            1e3 * bodies,
            100.0 * share
        );
        assert!(own / without + share < 0.01);
        records.reader(0, recorded.tick).unwrap();
        recorder.finish(PATIENCE);
    });
}

// ------------------------------------------------------------------ the server

struct Server {
    child: Child,
    address: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(args: &[&str], key: Option<&str>) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_world-server"));
        command
            .env_remove("GENESIS_OWNER_KEY")
            .envs(key.map(|k| ("GENESIS_OWNER_KEY", k)));
        if !args.contains(&"--bind") {
            command.args(["--bind", "127.0.0.1:0"]);
        }
        let mut child = command.args(args).stdout(Stdio::piped()).spawn().unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let address = line
            .trim()
            .strip_prefix("Listening on ")
            .unwrap_or_else(|| panic!("{line:?}"));
        let address = address.replace("0.0.0.0", "127.0.0.1");
        Self { child, address }
    }

    fn send(
        &self,
        method: &str,
        target: &str,
        headers: &[(&str, &str)],
        body: &Value,
    ) -> (u16, Value) {
        let mut s = TcpStream::connect(&self.address).unwrap();
        s.set_read_timeout(Some(PATIENCE)).unwrap();
        let body = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        let host = headers.iter().find(|h| h.0 == "Host").map_or("genesis.test", |h| h.1);
        let extra: String = headers
            .iter()
            .filter(|h| h.0 != "Host")
            .map(|(k, v)| format!("{k}: {v}\r\n"))
            .collect();
        write!(
            s,
            "{method} {target} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut raw = vec![];
        s.read_to_end(&mut raw).unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8(raw[..split].to_vec()).unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        let body = &raw[split + 4..];
        let value =
            serde_json::from_slice(body).unwrap_or_else(|_| json!(String::from_utf8_lossy(body)));
        (status, value)
    }

    fn get(&self, target: &str) -> (u16, Value) {
        self.send("GET", target, &[], &Value::Null)
    }

    fn head(&self) -> u64 {
        self.get("/api/health").1["worlds"][0][2].as_u64().unwrap()
    }

    #[cfg(unix)]
    fn signal(&self, name: &str) {
        let pid = self.child.id().to_string();
        assert!(Command::new("kill")
            .args(["-s", name, &pid])
            .status()
            .unwrap()
            .success());
    }
}

/// A name under which the owner calls a server on their own computer.
const HERE: (&str, &str) = ("Host", "localhost:8080");

fn why(answer: &(u16, Value)) -> (u16, &str) {
    (
        answer.0,
        answer.1["error"]["text_key"]
            .as_str()
            .unwrap_or("no refusal"),
    )
}

/// The three addresses that change a world, with a request each that would succeed.
fn changes() -> [(&'static str, Value); 3] {
    [
        (
            "/api/probe",
            json!({"world": 0, "cell": 17, "kind": "thermal-pulse", "magnitude": 1.5}),
        ),
        (
            "/api/forks",
            json!({"world": 0, "tick": 0, "name": "twin", "scenario": "identical"}),
        ),
        ("/api/worlds", json!({"name": "other", "seed": 813})),
    ]
}

fn write_checkpoint(dir: &Path) {
    let mut w = World::new(SEED).unwrap();
    w.advance(20).unwrap();
    let entry = world_server::checkpoints::write(dir, "early", &w, "test").unwrap();
    std::fs::write(
        dir.join("index.json"),
        serde_json::to_vec(&[entry]).unwrap(),
    )
    .unwrap();
}

#[test]
fn only_the_owner_changes_worlds_and_only_from_the_own_page() {
    let f = Folder::new("owner");
    write_checkpoint(&f.0);
    let (db, dir) = (f.path("w.sqlite"), f.path(""));
    let args = [
        "--db",
        &db,
        "--checkpoints",
        &dir,
        "--ticks-per-second",
        "64",
    ];
    let server = Server::start(&args, Some("a long key"));
    let owner = ("X-Genesis-Owner", "a long key");
    let activate = "/api/qa/activate/early";
    for (target, body) in &changes() {
        assert_eq!(
            why(&server.send("POST", target, &[], body)),
            (401, "owner_only"),
            "{target}"
        );
        let wrong = [("X-Genesis-Owner", "another key")];
        assert_eq!(
            why(&server.send("POST", target, &wrong, body)),
            (401, "owner_only"),
            "{target}"
        );
    }
    assert_eq!(
        server.get("/api/health").1["worlds"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    // A page from elsewhere is refused even with the key; the own page and no page are not.
    for (target, body) in changes()
        .iter()
        .chain(&[(activate, json!({"paused": true}))])
    {
        let elsewhere = [owner, ("Origin", "https://example.com")];
        assert_eq!(
            why(&server.send("POST", target, &elsewhere, body)),
            (403, "other_origin"),
            "{target}"
        );
    }
    for (n, (target, body)) in changes().iter().enumerate() {
        let own = [owner, ("Origin", "https://genesis.test")];
        let (status, v) = server.send("POST", target, &own[..1 + n % 2], body);
        assert_eq!(status, 200, "{target}: {v}");
    }

    // Anybody may open a prepared world, once a minute for all, and may not advance it.
    assert_eq!(
        server
            .send("POST", "/api/qa/activate/absent", &[], &Value::Null)
            .0,
        404
    );
    let ahead = json!({"paused": true, "step_ticks": 1});
    assert_eq!(
        why(&server.send("POST", activate, &[], &ahead)),
        (401, "owner_only")
    );
    assert_eq!(
        server
            .send("POST", activate, &[], &json!({"paused": true}))
            .0,
        200
    );
    let again = server.send("POST", activate, &[], &json!({"paused": true}));
    assert_eq!(why(&again), (429, "try_again"));
    assert!((1..=60).contains(&again.1["error"]["values"]["seconds"].as_u64().unwrap()));
    assert_eq!(server.send("POST", activate, &[owner], &ahead).0, 200);
    let much = json!({"paused": true, "note": "x".repeat(20_000)});
    assert_eq!(
        why(&server.send("POST", activate, &[], &much)),
        (413, "too_large")
    );
    // The prepared world has no record.
    assert_eq!(why(&server.get("/api/line/999/1")), (404, "not_recorded"));
    drop(server);

    // Without a key the owner is whoever sits at this computer, and nobody once others can connect.
    let server = Server::start(&args, None);
    assert_eq!(
        server.send("POST", "/api/probe", &[HERE], &changes()[0].1).0,
        200
    );
    assert_eq!(server.send("GET", "/api/owner/waiting", &[HERE], &Value::Null).0, 200);
    // Under a foreign name that points here, a page from elsewhere could read what waits.
    assert_eq!(why(&server.get("/api/owner/waiting")), (401, "owner_only"));
    let passed_on = [HERE, ("X-Forwarded-For", "203.0.113.9")];
    assert_eq!(
        why(&server.send("POST", "/api/probe", &passed_on, &changes()[0].1)),
        (401, "owner_only")
    );
    drop(server);
    let open = [&args[..], &["--bind", "0.0.0.0:0"]].concat();
    let server = Server::start(&open, None);
    for (target, body) in &changes() {
        assert_eq!(
            why(&server.send("POST", target, &[], body)),
            (401, "owner_only"),
            "{target}"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_probed_world_continues_after_a_kill_as_if_nothing_happened() {
    let f = Folder::new("kill");
    let (db, twin) = (f.path("w.sqlite"), f.path("twin.sqlite"));
    let seed = World::new(sim_world::CANONICAL_SEED).unwrap();
    // The server probes and is killed in the middle of its work.
    let server = Server::start(&["--db", &db, "--ticks-per-second", "0"], None);
    wait_until("the first ticks", || server.head() >= 150);
    let (status, probe) = server.send("POST", "/api/probe", &[HERE], &changes()[0].1);
    assert_eq!(status, 200, "{probe}");
    let probed = probe["tick"].as_u64().unwrap();
    wait_until("ticks after the probe", || server.head() >= probed + 200);
    server.signal("KILL");
    drop(server);
    let end = History::reader(Path::new(&db)).unwrap().head(0).unwrap() + 100;

    // It goes on, and a second server cannot join in.
    let server = Server::start(&["--db", &db, "--ticks-per-second", "50"], None);
    let second = Command::new(env!("CARGO_BIN_EXE_world-server"))
        .args(["--bind", "127.0.0.1:0", "--db", &db])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&second.stderr).into_owned();
    assert!(
        !second.status.success() && said.contains("is in use by another world-server"),
        "{said}"
    );
    wait_until("ticks after the kill", || server.head() >= end);

    // The signal of service managers ends it as Ctrl-C does.
    server.signal("TERM");
    let mut server = server;
    assert_eq!(server.child.wait().unwrap().code(), Some(0));
    drop(server);

    let reader = History::reader(Path::new(&db)).unwrap();
    let head = reader.head(0).unwrap();
    let mut w = seed.clone();
    let mut db2 = History::open(Path::new(&twin)).unwrap();
    db2.create(0, "canonical", &w).unwrap();
    let (recorder, _, _) = take_up(Path::new(&twin), &mut db2, true, false);
    run_on(&mut db2, &mut w, Some(&recorder), probed, 8192);
    let c = Change {
        tick: probed,
        kind: PhysicalProbeKind::ThermalPulse,
        cell: 17,
        magnitude: 1.5,
    };
    db2.change(0, &mut w, c).unwrap();
    run_on(&mut db2, &mut w, Some(&recorder), head, 8192);
    recorder.finish(PATIENCE);
    assert_eq!(
        reader.restore(0, head).unwrap().hash().unwrap(),
        w.hash().unwrap()
    );
    // The record has every row exactly once, too.
    same_record(
        &record::path_of(Path::new(&db)),
        &record::path_of(Path::new(&twin)),
    );
}

#[test]
fn the_answers_of_a_running_server_fit_the_contract() {
    let f = Folder::new("answers");
    write_checkpoint(&f.0);
    let (db, dir) = (f.path("w.sqlite"), f.path(""));
    let path = Path::new(&db).to_path_buf();
    let mut w = World::new(SEED).unwrap();
    let mut history = History::open(&path).unwrap();
    history.create(0, "canonical", &w).unwrap();
    run_on(&mut history, &mut w, None, 4096, 1024);
    drop(history);
    let server = Server::start(
        &[
            "--db",
            &db,
            "--checkpoints",
            &dir,
            "--ticks-per-second",
            "8",
        ],
        None,
    );
    let (status, _) = server.send("POST", "/api/qa/activate/early", &[], &Value::Null);
    assert_eq!(status, 200);
    let bad = |target: &str| {
        let answer = server.get(target);
        let (status, key) = why(&answer);
        (status, key.to_string())
    };
    let is = |status: u16, key: &str| (status, key.to_string());
    // Its older copies were made without a record; their bodies follow in the background.
    wait_until("bodies of older copies", || {
        [1024, 2048, 3072]
            .iter()
            .all(|t| bad(&format!("/api/portrait/0/{t}/999999999")).0 != 503)
    });
    assert_eq!(bad("/api/line/7/1"), is(404, "unknown_world"));
    assert_eq!(bad("/api/line/x/1"), is(400, "bad_parameter"));
    assert_eq!(bad("/api/fate/0/0"), is(400, "bad_parameter"));
    assert_eq!(bad("/api/fate/0/999999999"), is(404, "not_on_record"));
    assert_eq!(bad("/api/line/0/1?limit=513"), is(400, "bad_parameter"));
    assert_eq!(bad("/api/line/0/1?follow=third"), is(400, "bad_parameter"));
    assert_eq!(bad("/api/line/0/1?from_step=9"), is(400, "bad_parameter"));
    assert_eq!(bad("/api/portrait/0/1000/1"), is(404, "no_copy"));
    assert_eq!(
        bad("/api/portrait/0/1024/999999999"),
        is(404, "not_on_record")
    );
    assert_eq!(bad("/api/organism/0/999999999"), is(404, "not_awake"));
    assert_eq!(bad("/api/nothing/here"), is(404, "unknown_address"));
    let restarted = server.get("/api/fate/0/1?world_key=0123456789abcdef");
    assert_eq!(why(&restarted), (409, "world_restarted"));
    let values = &restarted.1["error"]["values"];
    let key = values["world_key"].as_str().unwrap();
    assert!(values["started_utc"].as_str().unwrap().ends_with('Z') && values["date"].is_string());
    assert_eq!(server.get(&format!("/api/fate/0/1?world_key={key}")).0, 200);

    let status = server.get("/api/status/0").1;
    let sum = |keys: &[&str]| keys.iter().map(|k| status[*k].as_u64().unwrap()).sum::<u64>();
    assert_eq!(status["world_key"], key);
    assert_eq!(sum(&["founders", "births", "vent_cells"]), sum(&["living", "dormant", "deaths"]));
    assert_eq!((&status["kind"], &status["state"]), (&json!("main"), &json!("running")));
    assert_eq!((&status["newest_copy_tick"], &status["next_copy_tick"]), (&json!(4096), &json!(8192)));
    assert_eq!(status["ticks_per_s"], Value::Null);
    let paused = server.get("/api/status/999").1;
    assert_eq!((&paused["kind"], &paused["state"]), (&json!("prepared"), &json!("paused")));
    assert_eq!((&paused["founders"], &paused["ticks_per_s"]), (&Value::Null, &json!(0.0)));
    let prepared = server.get("/api/prepared").1;
    assert_eq!(prepared["open_world"], 999);
    let early = prepared["items"].as_array().unwrap().iter().find(|i| i["name"] == "early").unwrap();
    assert_eq!((&early["state"], &early["missing"]), (&json!("open"), &Value::Null));
    assert_eq!(bad("/api/series/999"), is(404, "not_recorded"));
    assert_eq!(bad("/api/series/0?from=999999999"), is(400, "tick_ahead"));
    assert_eq!(bad("/api/shares/0?limit=0"), is(400, "bad_parameter"));
    assert_eq!(bad("/api/since/0?tick=1024"), is(400, "bad_parameter"));
    assert_eq!(bad(&format!("/api/since/0?world_key={key}")), is(400, "bad_parameter"));
    let many = vec!["1"; 17].join(",");
    assert_eq!(bad(&format!("/api/since/0?tick=0&world_key={key}&ids={many}")), is(400, "bad_parameter"));
    assert_eq!(bad(&format!("/api/since/0?tick=99999999&world_key={key}")), is(400, "tick_ahead"));

    check_with_the_browser(&server, &[]);
}

/// The checks of the browser client, run by node on what this server answers.
fn check_with_the_browser(server: &Server, args: &[&str]) {
    let node = Command::new("node").arg("--version").output();
    let version = node.map_or(String::new(), |o| String::from_utf8_lossy(&o.stdout).into_owned());
    let major = version.trim_start_matches('v').split('.').next().and_then(|v| v.parse::<u32>().ok());
    if major.unwrap_or(0) < 22 {
        eprintln!("skipped: the contract check needs node 22 or newer, found {version:?}");
        return;
    }
    let out = Command::new("node")
        .args(["--experimental-strip-types", "--no-warnings"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/answers.mjs"))
        .arg(format!("http://{}", server.address))
        .args(args)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    println!("{said}");
}

#[test]
fn copies_have_keys_of_their_own_that_no_restart_changes() {
    let f = Folder::new("copies");
    let db = f.path("w.sqlite");
    let w = World::new(SEED).unwrap();
    let mut history = History::open(Path::new(&db)).unwrap();
    // Two copies and the main world itself, all alike and begun at the same tick.
    for (id, name) in [(0, "canonical"), (1, "one"), (2, "two")] {
        history.create(id, name, &w).unwrap();
    }
    drop(history);
    let args = ["--db", &db, "--ticks-per-second", "8"];
    let server = Server::start(&args, None);
    let keys = |server: &Server| [0, 1, 2].map(|n| server.get(&format!("/api/status/{n}")).1["world_key"].clone());
    let first = keys(&server);
    assert_eq!(first.iter().map(Value::to_string).collect::<BTreeSet<_>>().len(), 3, "{first:?}");
    // What somebody writes in one copy does not count for the other.
    let me = ("X-Genesis-Key", &*"0a".repeat(32));
    let body = |world: usize| json!({"world": world, "world_key": first[world], "cell": null});
    assert_eq!(server.send("POST", "/api/watches", &[me], &body(1)).0, 201);
    let crossed = json!({"world": 1, "world_key": first[2], "cell": null});
    assert_eq!(why(&server.send("POST", "/api/watches", &[me], &crossed)), (409, "world_restarted"));
    let log = |server: &Server, world: usize| {
        let page = server.get(&format!("/api/log?world_key={}", first[world].as_str().unwrap())).1;
        page["entries"].as_array().unwrap().len()
    };
    assert_eq!([0, 1, 2].map(|n| log(&server, n)), [0, 1, 0]);
    drop(server);
    assert_eq!(keys(&Server::start(&args, None)), first);
    // A program that was built from another commit goes on with the key that the record began with.
    let raw = rusqlite::Connection::open(record::path_of(Path::new(&db))).unwrap();
    let older = "0123456789abcdef";
    raw.execute("UPDATE world SET engine_commit=?1,key=?2 WHERE id=2", ["0".repeat(40).as_str(), older]).unwrap();
    drop(raw);
    assert_eq!(keys(&Server::start(&args, None)), [first[0].clone(), first[1].clone(), json!(older)]);
}

#[test]
fn the_log_of_a_running_server_fits_the_contract() {
    let f = Folder::new("log");
    write_checkpoint(&f.0);
    let (db, dir) = (f.path("w.sqlite"), f.path(""));
    let mut w = World::new(SEED).unwrap();
    let mut history = History::open(Path::new(&db)).unwrap();
    history.create(0, "canonical", &w).unwrap();
    run_on(&mut history, &mut w, None, 2048, 1024);
    drop(history);
    let args = ["--db", &db, "--checkpoints", &dir, "--ticks-per-second", "160"];
    let server = Server::start(&args, Some("owner"));
    assert_eq!(server.send("POST", "/api/qa/activate/early", &[], &Value::Null).0, 200);
    let status = server.get("/api/status/0").1;
    assert_eq!((&status["log"], &status["record"]), (&json!("open"), &json!("open")));
    let world_key = server.get("/api/status/0").1["world_key"].clone();
    let key = ("X-Genesis-Key", &*"0a".repeat(32));
    let look = json!({"world": 0, "world_key": world_key, "visit": "00112233445566aa", "cell": 5});
    let post = |target: &str, headers: &[(&str, &str)], body: &Value| {
        let answer = server.send("POST", target, headers, body);
        let (status, key) = why(&answer);
        (status, key.to_string())
    };
    let is = |status: u16, key: &str| (status, key.to_string());
    assert_eq!(post("/api/looks", &[key, ("Origin", "https://elsewhere.test")], &look), is(403, "other_origin"));
    assert_eq!(post("/api/looks", &[], &look), is(400, "bad_parameter"));
    assert_eq!(post("/api/looks", &[("X-Genesis-Key", "0a")], &look), is(400, "bad_parameter"));
    let mut long = look.clone();
    long["visit"] = "0".repeat(4096).into();
    let answer = server.send("POST", "/api/looks", &[key], &long);
    assert_eq!((why(&answer), &answer.1["error"]["values"]["bytes"]), ((413, "too_large"), &json!(4096)));
    for (body, refusal) in [
        (json!({"world": 7, "world_key": "0123456789abcdef", "visit": "00112233445566aa", "cell": 5}), is(404, "unknown_world")),
        (json!({"world": 0, "world_key": "0123456789abcdef", "visit": "00112233445566aa", "cell": 5}), is(409, "world_restarted")),
        (json!({"world": 0, "visit": "00112233445566aa", "cell": 5}), is(400, "bad_parameter")),
        (json!({"world": 0, "world_key": world_key, "visit": "00112233445566aa", "cell": -5}), is(400, "bad_parameter")),
    ] {
        assert_eq!(post("/api/looks", &[key], &body), refusal, "{body}");
    }
    let prepared = server.get("/api/status/999").1["world_key"].clone();
    let there = json!({"world": 999, "world_key": prepared, "visit": "00112233445566aa", "cell": 5});
    assert_eq!(post("/api/looks", &[key], &there), is(404, "not_recorded"));
    assert_eq!(post("/api/watches", &[key], &json!({"world": 999, "world_key": prepared, "cell": null})), is(409, "world_paused"));
    assert_eq!(why(&server.get("/api/owner/waiting")), (401, "owner_only"));
    assert_eq!(post("/api/owner/words", &[key], &json!({"seq": 1, "action": "show"})), is(401, "owner_only"));
    // The day of the lot has begun before anybody asked for a watch.
    wait_until("the day of the lot", || server.get("/api/log").1["total"] == 1);
    assert_eq!(server.get("/api/log").1["entries"][0]["kind"], "lot");
    check_with_the_browser(&server, &["0", "write", "owner"]);
    // The whole of it, checked from outside while the server runs.
    let record = record::path_of(Path::new(&db));
    if let Some((ok, said)) = check_log(&[&f.path("people.sqlite"), "--record", record.to_str().unwrap()]) {
        assert!(ok, "{said}");
    }
    let mut note = json!({"request_id": "b7".repeat(16), "world": 0, "world_key": world_key, "text": "It turned."});
    let first = server.send("POST", "/api/notes", &[key], &note);
    assert_eq!(first.0, 201);
    drop(server);

    // It goes on after a restart, and without its file the server runs and says that there is no log.
    let before = numbers::<1>(&f.0.join("people.sqlite"), "SELECT seq FROM entry").len() as u64;
    let server = Server::start(&args, Some("owner"));
    // Whoever did not get the answer before the restart gets it now.
    assert_eq!(server.send("POST", "/api/notes", &[key], &note), (200, first.1));
    note["text"] = json!("It sank.");
    assert_eq!(why(&server.send("POST", "/api/notes", &[key], &note)), (400, "bad_parameter"));
    let answer = server.send("POST", "/api/looks", &[key], &look);
    assert_eq!((answer.0, &answer.1["stored"]), (201, &json!(true)));
    assert_eq!(server.send("POST", "/api/looks", &[key], &look).0, 200);
    let log = server.get("/api/log").1;
    assert_eq!(log["total"], before + 1);
    drop(server);
    let nowhere = f.path("no/such/people.sqlite");
    let server = Server::start(&[&args[..], &["--people", &nowhere]].concat(), None);
    assert_eq!(server.get("/api/status/0").1["log"], "offline");
    assert_eq!(why(&server.get("/api/log")), (503, "log_offline"));
    assert_eq!(why(&server.send("POST", "/api/looks", &[key], &look)), (503, "log_offline"));
}
