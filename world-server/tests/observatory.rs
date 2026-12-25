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
    record::{self, Bodies, LineAsk, Recorder, Records, Rows},
    refusal::Why,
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
        .take_up(0, w.seed, rows.unwrap(), db, SystemTime::now())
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

const TABLES: [&str; 5] = [
    "SELECT * FROM births ORDER BY world,id",
    "SELECT * FROM deaths ORDER BY world,id",
    "SELECT * FROM copies ORDER BY world,tick",
    "SELECT * FROM bodies ORDER BY world,tick,id",
    "SELECT * FROM dormant ORDER BY world,id,since",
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
        record::world_key(SEED, &db.start(0).unwrap().1, record::ENGINE_COMMIT)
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
    let whole = make("whole", &[(1700, true)]);
    // Stopped and started again, once with ticks and copies in between that nobody recorded.
    same_record(&whole, &make("restarted", &[(700, true), (1700, true)]));
    let holes = make("holes", &[(300, true), (1100, false), (1700, true)]);
    same_record(&whole, &holes);
    let world = "SELECT head,deaths_from,hole_from,hole_to,births,births_two,founders,start_count FROM world";
    assert_eq!(table(&whole, world), table(&holes, world));

    // So does a history from before there was a record: its ticks are few enough to compute again.
    let old = make("old", &[(1500, false), (1700, true)]);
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
        let (mut without, mut with, mut own) = (0.0, 0.0, 0.0);
        let mut shares = vec![];
        for pair in 0..pairs {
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
                        own += cpu() - before;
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
        let extra: String = headers
            .iter()
            .map(|(k, v)| format!("{k}: {v}\r\n"))
            .collect();
        write!(
            s,
            "{method} {target} HTTP/1.1\r\nHost: genesis.test\r\nConnection: close\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\n\r\n{body}",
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
        server.send("POST", "/api/probe", &[], &changes()[0].1).0,
        200
    );
    let passed_on = [("X-Forwarded-For", "203.0.113.9")];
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
    let (status, probe) = server.send("POST", "/api/probe", &[], &changes()[0].1);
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

    // The checks of the browser client, run by node on what this server answers.
    let node = Command::new("node").arg("--version").output();
    let version = node.map_or(String::new(), |o| {
        String::from_utf8_lossy(&o.stdout).into_owned()
    });
    let major: u32 = version
        .trim_start_matches('v')
        .split('.')
        .next()
        .unwrap()
        .parse()
        .unwrap_or(0);
    if major < 22 {
        eprintln!("skipped: the contract check needs node 22 or newer, found {version:?}");
        return;
    }
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/answers.mjs");
    let out = Command::new("node")
        .args(["--experimental-strip-types", "--no-warnings"])
        .arg(script)
        .arg(format!("http://{}", server.address))
        .output()
        .unwrap();
    let said =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    println!("{said}");
}
