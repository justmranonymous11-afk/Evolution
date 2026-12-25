//! Runs the real binary and reads from it over HTTP and WebSocket while it simulates.
use protocol::wire::{Packet, PacketBody};
use serde_json::{json, Value};
use sim_world::{World, CANONICAL_SEED};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use world_server::checkpoints;

/// Generous for a shared machine; a reader that waited for whole batches would still exceed it
/// on a mature world, which `scripts/reader_latency.py` measures.
const READ_LIMIT: Duration = Duration::from_secs(5);

struct Folder(PathBuf);
impl Folder {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gns-server-{tag}-{}", std::process::id()));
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
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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
    fn start(args: &[&str]) -> Self {
        Self::start_logging(args, Stdio::inherit())
    }

    fn start_logging(args: &[&str], log: Stdio) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_world-server"))
            .args(["--bind", "127.0.0.1:0"])
            .args(args)
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let address = line
            .trim()
            .strip_prefix("Listening on ")
            .unwrap_or_else(|| panic!("server did not start: {line:?}"))
            .to_string();
        Self { child, address }
    }

    fn connect(&self) -> TcpStream {
        let s = TcpStream::connect(&self.address).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        s
    }

    /// Sends the target exactly as given; HTTP libraries would normalise dot segments away.
    /// Dropping the returned stream abandons the request.
    fn send(&self, method: &str, target: &str, body: Option<&Value>) -> TcpStream {
        let mut s = self.connect();
        let body = body.map_or(String::new(), Value::to_string);
        write!(
            s,
            "{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        s
    }

    fn request(&self, method: &str, target: &str, body: Option<&Value>) -> (u16, String, Vec<u8>) {
        let mut s = self.send(method, target, body);
        let mut raw = vec![];
        s.read_to_end(&mut raw).unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8(raw[..split].to_vec()).unwrap().to_lowercase();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, head, raw[split + 4..].to_vec())
    }

    fn get(&self, target: &str) -> Value {
        let (status, _, body) = self.request("GET", target, None);
        assert_eq!(status, 200, "{target}: {}", String::from_utf8_lossy(&body));
        serde_json::from_slice(&body).unwrap()
    }

    fn post(&self, target: &str, body: Value) -> (u16, Value) {
        let (status, _, body) = self.request("POST", target, Some(&body));
        let value = serde_json::from_slice(&body)
            .unwrap_or_else(|_| json!(String::from_utf8_lossy(&body).into_owned()));
        (status, value)
    }

    #[cfg(target_os = "linux")]
    fn threads(&self) -> usize {
        std::fs::read_dir(format!("/proc/{}/task", self.child.id()))
            .unwrap()
            .count()
    }

    fn head(&self, world: u64) -> u64 {
        self.get("/api/health")["worlds"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w[0] == world)
            .unwrap()[2]
            .as_u64()
            .unwrap()
    }

    fn wait_head(&self, world: u64, tick: u64) -> u64 {
        let start = Instant::now();
        loop {
            let head = self.head(world);
            if head >= tick {
                return head;
            }
            assert!(start.elapsed() < Duration::from_secs(300), "stuck at {head}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn socket(&self, target: &str) -> Socket {
        let mut s = self.connect();
        write!(
            s,
            "GET {target} HTTP/1.1\r\nHost: test\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        )
        .unwrap();
        let mut s = BufReader::new(s);
        let mut status = String::new();
        s.read_line(&mut status).unwrap();
        assert!(status.contains("101"), "{target}: {status}");
        loop {
            let mut line = String::new();
            s.read_line(&mut line).unwrap();
            if line == "\r\n" {
                return Socket(s);
            }
        }
    }
}

struct Socket(BufReader<TcpStream>);
impl Socket {
    /// Next binary message. The server sends unfragmented, unmasked frames.
    fn frame(&mut self) -> Vec<u8> {
        loop {
            let mut h = [0u8; 2];
            self.0.read_exact(&mut h).unwrap();
            let len = match h[1] {
                126 => {
                    let mut b = [0u8; 2];
                    self.0.read_exact(&mut b).unwrap();
                    u64::from(u16::from_be_bytes(b))
                }
                127 => {
                    let mut b = [0u8; 8];
                    self.0.read_exact(&mut b).unwrap();
                    u64::from_be_bytes(b)
                }
                n => n.into(),
            };
            let mut body = vec![0; len as usize];
            self.0.read_exact(&mut body).unwrap();
            if h[0] == 0x82 {
                return body;
            }
        }
    }

    fn organisms(&mut self) -> (u64, Vec<(u16, u64)>) {
        let p = Packet::decode(&self.frame()).unwrap();
        let PacketBody::Macro(m) = p.body else {
            panic!("not a macro frame")
        };
        (p.tick, m.organisms.iter().map(|o| (o.cell, o.id)).collect())
    }
}

fn hash_at(tick: u64) -> String {
    let mut w = World::new(CANONICAL_SEED).unwrap();
    w.advance(tick).unwrap();
    w.hash().unwrap()
}

/// Writes checkpoints and their manifest; returns the worlds as saved.
fn checkpoint_folder(dir: &Path, ticks: &[(&str, u64)]) -> Vec<World> {
    let mut entries = vec![];
    let worlds = ticks
        .iter()
        .map(|&(name, tick)| {
            let mut w = World::new(812).unwrap();
            w.advance(tick).unwrap();
            entries.push(checkpoints::write(dir, name, &w, "test run").unwrap());
            w
        })
        .collect();
    std::fs::write(dir.join("index.json"), serde_json::to_vec(&entries).unwrap()).unwrap();
    worlds
}

#[test]
fn readers_are_served_while_the_pump_runs_and_a_kill_loses_nothing() {
    let f = Folder::new("readers");
    let db = f.path("live/new.sqlite");
    let args = ["--db", db.as_str(), "--ticks-per-second", "0"];
    let server = Server::start(&args);
    std::thread::scope(|scope| {
        let (server, end) = (&server, Instant::now() + Duration::from_secs(4));
        for target in [
            "/api/organisms/0?limit=50",
            "/api/lab/causal?world=0",
            "/api/cells/0",
        ] {
            scope.spawn(move || {
                let (mut last, mut first) = (0, None);
                while Instant::now() < end {
                    let asked = Instant::now();
                    let v = server.get(target);
                    let waited = asked.elapsed();
                    assert!(waited < READ_LIMIT, "{target} took {waited:?}");
                    let tick = v["tick"].as_u64().unwrap();
                    assert!(tick >= last, "{target} went back from {last} to {tick}");
                    // Views show committed ticks only.
                    assert!(tick <= server.head(0), "{target}");
                    last = tick;
                    first.get_or_insert(tick);
                }
                assert!(Some(last) > first, "{target} never advanced");
            });
        }
        scope.spawn(move || {
            let mut socket = server.socket("/ws?world=0&channel=2&format=gns3&count=64");
            let mut last = None;
            while Instant::now() < end {
                let (tick, organisms) = socket.organisms();
                assert!(Some(tick) > last && !organisms.is_empty());
                assert!(organisms.windows(2).all(|p| p[0] < p[1]));
                last = Some(tick);
            }
        });
    });
    let seen = server.wait_head(0, 64);
    let check = seen.min(1500);
    let expected = hash_at(check);
    let target = format!("/api/history/0/{check}");
    assert_eq!(server.get(&target)["hash"], json!(expected));

    // `Drop` kills the process without a shutdown.
    drop(server);
    let server = Server::start(&args);
    assert!(server.head(0) >= seen);
    server.wait_head(0, seen + 1);
    assert_eq!(server.get(&target)["hash"], json!(expected));
}

#[test]
fn the_pump_reaches_the_same_state_as_a_plain_run() {
    let f = Folder::new("state");
    let db = f.path("w.sqlite");
    // It ends inside a batch, so nothing but the pump puts the snapshot on the 8,192-tick boundary.
    let mut server = Server::start(&["--db", &db, "--ticks-per-second", "0", "--until-tick", "8250"]);
    // Readers trigger as many copies as the pump allows.
    while server.child.try_wait().unwrap().is_none() {
        if let Ok(mut s) = TcpStream::connect(&server.address) {
            let _ = s.write_all(b"GET /api/cells/0 HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n");
            let _ = s.read_to_end(&mut vec![]);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let db = rusqlite::Connection::open(&db).unwrap();
    let ticks = |query: &str| -> Vec<u64> {
        let mut stmt = db.prepare(query).unwrap();
        let rows = stmt.query_map([], |r| r.get(0)).unwrap();
        rows.collect::<Result<_, _>>().unwrap()
    };
    // Batch sizes follow the machine, but the stored ticks do not.
    assert_eq!(ticks("SELECT tick FROM snapshots ORDER BY tick"), [0, 8192]);
    assert_eq!(
        ticks("SELECT tick FROM globe_frames ORDER BY tick"),
        [0, 2048, 4096, 6144, 8192]
    );
    assert!(ticks("SELECT first FROM chunks WHERE (first-1)/64 != (last-1)/64").is_empty());
    // This snapshot is the state in the memory of the pump, not a replay.
    let stored: String = db
        .query_row(
            "SELECT digest FROM snapshots WHERE world=0 AND tick=8192",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(stored, hash_at(8192));
}

#[test]
fn abandoned_history_reads_do_not_pile_up() {
    const TICK: u64 = 3000;
    let f = Folder::new("abandoned");
    let db = f.path("w.sqlite");
    let made = Server::start(&["--db", &db, "--ticks-per-second", "0"]);
    made.wait_head(0, TICK);
    drop(made);

    let server = Server::start(&["--db", &db, "--ticks-per-second", "64"]);
    let before = server.head(0);
    #[cfg(target_os = "linux")]
    let threads = server.threads();
    let target = format!("/api/history/0/{TICK}");
    let assay = format!("/api/lab/ancestry?world=0&ancestor_tick=0&present_tick={TICK}&steps=60000");
    for i in 0..24 {
        // Every one of them replays thousands of ticks, unless it is told to stop.
        drop(server.send("GET", if i % 4 == 0 { &assay } else { &target }, None));
        std::thread::sleep(Duration::from_millis(20));
        // One replay, one assay and a few short database reads.
        #[cfg(target_os = "linux")]
        assert!(server.threads() <= threads + 12, "{} threads", server.threads());
    }
    server.wait_head(0, before + 32);
    assert_eq!(server.get(&target)["hash"], json!(hash_at(TICK)));
    // A tick that does not exist yet is refused at once, also while a replay runs.
    let running = server.send("GET", &target, None);
    let asked = Instant::now();
    assert_eq!(server.request("GET", "/api/history/0/900000000", None).0, 400);
    assert!(asked.elapsed() < READ_LIMIT);
    drop(running);
}

#[test]
fn an_abandoned_activation_never_replaces_a_later_one() {
    let f = Folder::new("race");
    checkpoint_folder(&f.0, &[("early", 100), ("late", 200)]);
    let (db, dir) = (f.path("w.sqlite"), f.0.to_str().unwrap());
    let server = Server::start(&["--db", &db, "--checkpoints", dir, "--ticks-per-second", "8"]);
    let slow = server.send("POST", "/api/qa/activate/late", Some(&json!({"step_ticks": 8192})));
    let quick = || server.post("/api/qa/activate/early", json!({"step_ticks": 1}));
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(quick().0, 409);
    drop(slow);
    // The abandoned one stops at its next tick; until then the slot stays closed.
    let start = Instant::now();
    while quick().0 == 409 {
        assert!(start.elapsed() < READ_LIMIT, "the abandoned activation runs on");
        std::thread::sleep(Duration::from_millis(20));
    }
    for _ in 0..20 {
        let qa = server.get("/api/health")["qa"].clone();
        assert_eq!((&qa["name"], &qa["tick"]), (&json!("early"), &json!(101)));
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn a_fatal_error_is_printed_and_ends_the_process_during_long_work() {
    let f = Folder::new("fatal");
    checkpoint_folder(&f.0, &[("early", 100)]);
    let (db, dir) = (f.path("w.sqlite"), f.0.to_str().unwrap());
    // Any world exceeds a budget of 1 MB; the watchdog looks once per second.
    let mut server = Server::start_logging(
        &["--db", &db, "--checkpoints", dir, "--mem-budget", "1"],
        Stdio::piped(),
    );
    let _open = server.send("POST", "/api/qa/activate/early", Some(&json!({"step_ticks": 8192})));
    let mut log = BufReader::new(server.child.stderr.take().unwrap());
    let mut line = String::new();
    log.read_line(&mut line).unwrap();
    assert!(line.contains("simulation stopped") && line.contains("watchdog"), "{line}");
    let printed = Instant::now();
    while server.child.try_wait().unwrap().is_none() {
        assert!(printed.elapsed() < Duration::from_secs(15), "the process runs on");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!server.child.wait().unwrap().success());
}

#[test]
fn forks_probes_and_quarantine_leave_the_canonical_world_alone() {
    let f = Folder::new("forks");
    let db = f.path("w.sqlite");
    let server = Server::start(&[
        "--db",
        &db,
        "--forks",
        "1",
        "--panic-custom-at",
        "200",
        "--ticks-per-second",
        "0",
    ]);
    server.wait_head(0, 400);
    let worlds = server.get("/api/health")["worlds"].clone();
    assert_eq!(worlds[0][3], Value::Null);
    assert_eq!(worlds[1][3], "custom tick failure");
    // The failed batch was dropped, and readers see the last committed state.
    let head = worlds[1][2].as_u64().unwrap();
    assert!(head < 200, "{head}");
    assert_eq!(server.get("/api/lab/causal?world=1")["tick"], head);

    let (status, v) = server.post(
        "/api/forks",
        json!({"world": 0, "tick": 100, "name": "twin", "scenario": "identical"}),
    );
    assert_eq!((status, v), (200, json!({"world": 2})));
    server.wait_head(2, 300);
    for tick in [100, 300] {
        assert_eq!(
            server.get(&format!("/api/history/2/{tick}"))["hash"],
            server.get(&format!("/api/history/0/{tick}"))["hash"]
        );
    }

    let probe = |world: u32| {
        server.post(
            "/api/probe",
            json!({"world": world, "cell": 10, "kind": "acoustic-pulse", "magnitude": 1.0}),
        )
    };
    let asked = Instant::now();
    let (status, v) = probe(2);
    assert_eq!((status, &v["applied"]), (200, &json!(true)));
    // The cooldown is 200 ms from the first request; a busy machine may answer later than that.
    if asked.elapsed() < Duration::from_millis(100) {
        assert_eq!(probe(2).0, 429);
    }
    std::thread::sleep(Duration::from_millis(250));
    assert_eq!(probe(7).0, 400);

    let target = format!("/api/history/0/{}", server.head(0).min(1000));
    let tick = target.rsplit('/').next().unwrap().parse().unwrap();
    assert_eq!(server.get(&target)["hash"], json!(hash_at(tick)));
}

#[test]
fn a_missing_database_starts_from_the_bootstrap_checkpoint_and_then_resumes() {
    let f = Folder::new("bootstrap");
    checkpoint_folder(&f.0, &[("origin", 40)]);
    let (db, origin) = (f.path("absent/live.sqlite"), f.path("origin.gnsz"));
    let run = |until: &str, bootstrap: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_world-server"))
            .args(["--bind", "127.0.0.1:0", "--db", &db, "--bootstrap", bootstrap])
            .args(["--until-tick", until, "--ticks-per-second", "0"])
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    // An unusable checkpoint is reported and leaves no database behind.
    std::fs::write(f.0.join("broken.gnsz"), b"not a checkpoint").unwrap();
    for bad in ["broken.gnsz", "missing.gnsz"] {
        let (ok, err) = run("100", &f.path(bad));
        assert!(!ok && err.contains(bad), "{err}");
        assert!(!Path::new(&db).exists(), "{bad} left a database");
    }
    assert_eq!(run("100", &origin), (true, String::new()));
    // The world exists now, so the same command resumes and no longer reads the checkpoint.
    std::fs::remove_file(&origin).unwrap();
    let (ok, note) = run("150", &origin);
    assert!(ok && note.contains("resuming") && note.contains("tick 100"), "{note}");
    let h = world_server::history::History::reader(Path::new(&db)).unwrap();
    assert_eq!(h.head(0).unwrap(), 150);
    let mut w = World::new(812).unwrap();
    w.advance(150).unwrap();
    assert_eq!(h.restore(0, 150).unwrap().hash().unwrap(), w.hash().unwrap());
}

#[test]
fn static_files_share_the_port_with_the_api() {
    let f = Folder::new("static");
    std::fs::create_dir_all(f.0.join("dist/assets")).unwrap();
    std::fs::write(f.0.join("secret.txt"), "secret").unwrap();
    std::fs::write(f.0.join("dist/index.html"), "<!doctype html>").unwrap();
    std::fs::write(f.0.join("dist/assets/app-B1cD2eF3.js"), "1").unwrap();
    let (db, dist) = (f.path("w.sqlite"), f.path("dist"));
    let server = Server::start(&["--db", &db, "--static-dir", &dist, "--ticks-per-second", "8"]);
    for target in ["/", "/observatory", "/world/0"] {
        let (status, head, body) = server.request("GET", target, None);
        assert_eq!((status, body.as_slice()), (200, &b"<!doctype html>"[..]), "{target}");
        assert!(head.contains("content-type: text/html; charset=utf-8"), "{head}");
    }
    let (status, head, _) = server.request("GET", "/assets/app-B1cD2eF3.js", None);
    assert_eq!(status, 200);
    assert!(head.contains("content-type: text/javascript; charset=utf-8"), "{head}");
    for target in [
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/assets/../../secret.txt",
        "/missing.js",
        "/api/unknown",
        "/ws/unknown",
    ] {
        let (status, _, body) = server.request("GET", target, None);
        assert_eq!(status, 404, "{target}");
        assert!(!body.windows(6).any(|w| w == b"secret"), "{target}");
    }
    server.get("/api/health");
}

#[test]
fn the_qa_slot_is_paused_replaceable_and_apart_from_the_forks() {
    let f = Folder::new("qa");
    let saved = checkpoint_folder(&f.0, &[("early", 300), ("late", 900)]);
    let db = f.path("w.sqlite");
    let server = Server::start(&[
        "--db",
        &db,
        "--checkpoints",
        f.0.to_str().unwrap(),
        "--ticks-per-second",
        "64",
    ]);
    assert_eq!(server.request("GET", "/api/organisms/999", None).0, 400);
    assert_eq!(server.post("/api/qa/activate/absent", json!({})).0, 404);
    assert_eq!(server.post("/api/qa/activate/..%2fearly", json!({})).0, 404);
    assert_eq!(server.post("/api/qa/activate/early", json!({"paused": false})).0, 400);
    assert_eq!(server.post("/api/qa/activate/early", json!({"step_ticks": 1_000_000})).0, 400);

    // An empty body means paused, without extra ticks.
    let (status, _, _) = server.request("POST", "/api/qa/activate/early", None);
    assert_eq!(status, 200);
    let mut socket = server.socket("/ws?world=999&channel=2&format=gns3&count=512");
    assert_eq!(socket.organisms().0, 300);
    for (target, tick) in [
        ("/api/history/999/300", "/tick"),
        ("/api/globe/999/300", "/tick"),
        ("/api/timeline/999/300", "/tick"),
        ("/api/drill/999/300/17", "/tick"),
        ("/api/slowmo/999/300", "/sample/tick"),
        ("/api/organisms/999", "/tick"),
        ("/api/cells/999", "/tick"),
        ("/api/lab/causal?world=999", "/tick"),
    ] {
        assert_eq!(server.get(target).pointer(tick), Some(&json!(300)), "{target}");
    }
    let hash = json!(saved[0].hash().unwrap());
    assert_eq!(server.get("/api/history/999/300")["hash"], hash);
    assert!(server.get("/api/site/999/300/17")["temperature_k"].is_number());
    assert!(!server.get("/api/phylogeny/999")["rows"].as_array().unwrap().is_empty());
    let id = server.get("/api/organisms/999")["organisms"][0]["id"].clone();
    assert_eq!(server.get(&format!("/api/organism/999/{id}"))["tick"], 300);
    let (status, v) = server.post(
        "/api/microscopy/confocal",
        json!({"world": 999, "host_id": id, "probe_a": 1, "probe_b": "2"}),
    );
    assert_eq!((status, &v["tick"]), (200, &json!(300)));
    let (status, v) = server.post(
        "/api/lab/imagination",
        json!({"world": 999, "action_plan": [[0.5, 0.1, 0.0, 0.0]]}),
    );
    assert_eq!((status, &v["tick"]), (200, &json!(300)));
    // It holds one tick only, and it does not advance.
    assert_eq!(server.request("GET", "/api/history/999/299", None).0, 400);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(server.get("/api/cells/999")["tick"], 300);

    // Replacement reaches the open socket; extra ticks match an ordinary run.
    let (status, v) = server.post("/api/qa/activate/late", json!({"paused": true, "step_ticks": 5}));
    assert_eq!(status, 200, "{v}");
    let mut expected = World::new(812).unwrap();
    expected.advance(905).unwrap();
    assert_eq!(v["state_blake3"], json!(expected.hash().unwrap()));
    assert_eq!(socket.organisms().0, 905);
    assert_eq!(server.get("/api/health")["qa"]["name"], "late");

    // The slot does not use up a fork, and the fork limit is unchanged.
    let fork = |name: &str| {
        server.post(
            "/api/forks",
            json!({"world": 0, "tick": 0, "name": name, "scenario": "identical"}),
        )
    };
    for id in 1..=3 {
        assert_eq!(fork(&format!("twin-{id}")), (200, json!({"world": id})));
    }
    let (status, v) = fork("one-too-many");
    assert_eq!(status, 400);
    assert!(v.as_str().unwrap().contains("limit"));
    assert_eq!(server.get("/api/health")["worlds"].as_array().unwrap().len(), 4);
}

#[test]
fn macro_frames_start_near_the_requested_cell() {
    let f = Folder::new("aoi");
    let saved = checkpoint_folder(&f.0, &[("early", 600)]);
    let mut all: Vec<(u16, u64)> = saved[0]
        .life
        .organisms
        .iter()
        .map(|o| (o.cell as u16, o.id))
        .collect();
    all.sort_unstable();
    assert!(all.len() >= 12, "{} organisms are too few for this test", all.len());
    let db = f.path("w.sqlite");
    let server = Server::start(&[
        "--db",
        &db,
        "--checkpoints",
        f.0.to_str().unwrap(),
        "--ticks-per-second",
        "8",
    ]);
    assert_eq!(server.post("/api/qa/activate/early", json!({})).0, 200);
    let frame = |query: String| {
        server
            .socket(&format!("/ws?world=999&channel=2&format=gns3&count=8&{query}"))
            .organisms()
            .1
    };
    assert_eq!(frame(String::new()), all[..8]);
    for cell in [0, all[all.len() / 2].0, all[all.len() - 1].0, 2561] {
        // Two of the eight places go to the organisms before the cell.
        let first = all.partition_point(|o| o.0 < cell).saturating_sub(2);
        let expected = |skip: usize| {
            let from = (first + skip).min(all.len());
            &all[from..(from + 8).min(all.len())]
        };
        assert_eq!(frame(format!("aoi_cell={cell}")), expected(0), "{cell}");
        assert_eq!(frame(format!("aoi_cell={cell}&start=3")), expected(3), "{cell}");
    }
    // The lead follows the 512 organisms a frame can hold, not the larger count asked for.
    let last = all[all.len() - 1].0;
    let wide = server
        .socket(&format!(
            "/ws?world=999&channel=2&format=gns3&count=2562&aoi_cell={last}"
        ))
        .organisms()
        .1;
    assert!(wide.iter().any(|o| o.0 == last));
    for bad in [
        "/ws?world=999&channel=2&format=gns3&aoi_cell=2562",
        "/ws?world=999&channel=1&format=gns3&aoi_cell=1",
        "/ws?world=999&channel=2&aoi_cell=1",
    ] {
        let mut s = server.connect();
        write!(
            s,
            "GET {bad} HTTP/1.1\r\nHost: test\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        )
        .unwrap();
        let mut status = String::new();
        BufReader::new(s).read_line(&mut status).unwrap();
        assert!(status.contains("400"), "{bad}: {status}");
    }
}

#[test]
fn a_full_orbital_stream_keeps_to_the_gate_bandwidth() {
    let f = Folder::new("pace");
    let db = f.path("w.sqlite");
    let server = Server::start(&["--db", &db, "--ticks-per-second", "0"]);
    let mut socket = server.socket("/ws?world=0&channel=1&format=gns3&count=2562");
    // The time from the first to the last frame has to pay for all frames but the last.
    let mut last = socket.frame().len();
    let start = Instant::now();
    let mut paid = 0;
    for _ in 0..4 {
        paid += last;
        last = socket.frame().len();
        assert!(last > 40_000, "a frame of {last} bytes does not test the limit");
    }
    let bps = paid as f64 * 8.0 / start.elapsed().as_secs_f64();
    // The margin is for late delivery on a busy machine; without pacing this is six to eight times
    // the limit.
    assert!(bps < 1.25 * 256_000.0, "{bps:.0} bit/s");
}
