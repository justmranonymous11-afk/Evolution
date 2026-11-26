use anyhow::{anyhow, ensure, Result};
use axum::{
    extract::{
        ws::{Message, WebSocketUpgrade},
        Path, Query, State,
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use protocol::wire::{Channel, Frame};
use serde::Deserialize;
use serde_json::{json, Value};
use sim_world::{World, CANONICAL_SEED};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, RwLock,
    },
    time::{Duration, Instant},
};
use world_server::{
    checkpoints,
    history::{unpack, History, Trace},
};
#[derive(Parser, Clone)]
struct Args {
    #[arg(long, default_value = "artifacts/canonical.sqlite")]
    db: PathBuf,
    #[arg(long, default_value = "artifacts/qa_checkpoints")]
    checkpoints: PathBuf,
    #[arg(long, default_value = "0.0.0.0:8080")]
    bind: SocketAddr,
    #[arg(long, default_value_t = 512)]
    ticks_per_second: u64,
    #[arg(long, default_value_t = 3500)]
    mem_budget: u64,
    #[arg(long, default_value_t = 0)]
    forks: u32,
    #[arg(long)]
    bootstrap: Option<PathBuf>,
    #[arg(long)]
    until_tick: Option<u64>,
    #[arg(long)]
    panic_custom_at: Option<u64>,
    #[arg(long)]
    planet_only: bool,
    #[arg(long, default_value_t = 20000)]
    model_years: u64,
}
type SharedWorld = Arc<Mutex<World>>;
struct App {
    db: PathBuf,
    dir: PathBuf,
    rate: u64,
    requests: mpsc::SyncSender<ForkCommand>,
    worlds: RwLock<BTreeMap<u32, SharedWorld>>,
    ring: Mutex<BTreeMap<u32, VecDeque<Trace>>>,
}
type HttpResult = Result<Json<Value>, (StatusCode, String)>;
fn bad(e: impl std::fmt::Display) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, e.to_string())
}
async fn health(State(s): State<Arc<App>>) -> HttpResult {
    let h = History::reader(&s.db).map_err(bad)?;
    Ok(Json(
        json!({"worlds":h.ids().map_err(bad)?,"rss_bytes":rss(),"wire_version":1}),
    ))
}
async fn catalog(State(s): State<Arc<App>>) -> HttpResult {
    Ok(Json(json!(checkpoints::list(&s.dir).map_err(bad)?)))
}
async fn checkpoint(
    State(s): State<Arc<App>>,
    Path(name): Path<String>,
) -> Result<Response, (StatusCode, String)> {
    let e = checkpoints::list(&s.dir)
        .map_err(bad)?
        .into_iter()
        .find(|x| x.name == name)
        .ok_or((StatusCode::NOT_FOUND, "unknown checkpoint".into()))?;
    checkpoints::load(&s.dir, &e).map_err(bad)?;
    Ok((
        [("content-type", "application/octet-stream")],
        fs::read(s.dir.join(e.file)).map_err(bad)?,
    )
        .into_response())
}
async fn point(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    if let Some(t) = s
        .ring
        .lock()
        .map_err(bad)?
        .get(&id)
        .and_then(|r| {
            r.front()
                .and_then(|first| tick.checked_sub(first.tick))
                .and_then(|offset| r.get(offset as usize))
        })
        .copied()
    {
        return Ok(Json(json!({"source":"ram","sample":t})));
    }
    let t = History::reader(&s.db)
        .and_then(|h| h.trace(id, tick))
        .map_err(bad)?;
    Ok(Json(json!({"source":"disk","sample":t})))
}
async fn inspect(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    let w = load_at(s, id, tick).await?;
    Ok(Json(
        json!({"tick":w.tick,"hash":w.hash().map_err(bad)?,"frame":w.frame,"time_scales":w.clocks,"life":w.life.metrics(),"pending":w.geo.pending_commits(),"ledger":w.ledger.totals().map(|i|i.to_string())}),
    ))
}
async fn globe(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    let w = load_at(s, id, tick).await?;
    let sites = (0..w.geo.cell_count())
        .map(|i| w.geo.site(i, tick))
        .collect::<Vec<_>>();
    Ok(Json(json!({"tick":tick,"sites":sites})))
}
async fn time_lapse(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    let globe = tokio::task::spawn_blocking(move || History::reader(&s.db)?.globe(id, tick))
        .await
        .map_err(bad)?
        .map_err(bad)?;
    Ok(Json(json!(globe)))
}
async fn site(
    State(s): State<Arc<App>>,
    Path((id, tick, cell)): Path<(u32, u64, usize)>,
) -> HttpResult {
    let w = load_at(s, id, tick).await?;
    Ok(Json(json!(w
        .geo
        .site(cell, tick)
        .ok_or_else(|| bad("unknown cell"))?)))
}
async fn load_at(s: Arc<App>, id: u32, tick: u64) -> Result<World, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || History::reader(&s.db)?.restore(id, tick))
        .await
        .map_err(bad)?
        .map_err(bad)
}
#[derive(Deserialize)]
struct Sub {
    world: Option<u32>,
    channel: Option<u8>,
    start: Option<usize>,
    count: Option<usize>,
}
async fn ws(
    State(s): State<Arc<App>>,
    Query(q): Query<Sub>,
    upgrade: WebSocketUpgrade,
) -> Result<Response, (StatusCode, String)> {
    let id = q.world.unwrap_or(0);
    let ch = Channel::try_from(q.channel.unwrap_or(1)).map_err(bad)?;
    let w = s
        .worlds
        .read()
        .map_err(bad)?
        .get(&id)
        .cloned()
        .ok_or_else(|| bad("unknown world"))?;
    let start = q.start.unwrap_or(0);
    let count = q.count.unwrap_or(32).min(256);
    Ok(upgrade.on_upgrade(move|mut socket|async move{let mut interval=tokio::time::interval(Duration::from_millis(200));let mut previous=None;
 loop{tokio::select!{ incoming=socket.recv()=>match incoming{None|Some(Err(_))|Some(Ok(Message::Close(_)))=>break,_=>continue}, _=interval.tick()=>{
 let frame={let Ok(w)=w.lock()else{break};if previous==Some(w.tick){continue}previous=Some(w.tick);Frame{channel:ch,world:id,tick:w.tick,samples:w.samples(ch,start,count)}.encode()};
 match frame{Ok(b)=>if socket.send(Message::Binary(b.into())).await.is_err(){break},Err(_)=>break}
 }}}}).into_response())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ForkArgs {
    world: u32,
    tick: u64,
    name: String,
    scenario: Scenario,
}
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Scenario {
    Identical,
    Impact,
    Lip,
    LowLuminosity,
    Salted,
}
struct ForkCommand {
    args: ForkArgs,
    reply: tokio::sync::oneshot::Sender<Result<u32, String>>,
}
async fn fork(State(s): State<Arc<App>>, Json(args): Json<ForkArgs>) -> HttpResult {
    let (reply, rx) = tokio::sync::oneshot::channel();
    s.requests
        .try_send(ForkCommand { args, reply })
        .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
    let id = rx.await.map_err(bad)?.map_err(bad)?;
    Ok(Json(json!({"world":id})))
}
fn create_fork(db: &mut History, app: &App, args: ForkArgs) -> Result<u32> {
    ensure!(
        !args.name.is_empty()
            && args.name.len() <= 64
            && args
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-'),
        "invalid fork name"
    );
    let ids = db.ids()?;
    ensure!(ids.len() < 4, "custom world limit reached");
    let id = ids.iter().map(|r| r.0).max().unwrap_or(0) + 1;
    let mut w = db.restore(args.world, args.tick)?;
    match args.scenario {
        Scenario::Identical => (),
        Scenario::Impact => w.geo.trigger_impact(w.tick + 1),
        Scenario::Lip => w.geo.trigger_lip(w.tick + 1),
        Scenario::LowLuminosity => w.geo.solar_factor *= 0.75,
        Scenario::Salted => {
            let seed = protocol::draw(w.seed, w.tick, id.into(), 0);
            w.seed = seed;
            w.geo.seed = seed;
            w.life.seed = seed
        }
    }
    ensure!(
        bincode::serialized_size(&w)? <= 384_000_000,
        "custom state exceeds checkpoint budget"
    );
    db.create(id, &args.name, &w)?;
    app.worlds
        .write()
        .map_err(|_| anyhow!("world registry"))?
        .insert(id, Arc::new(Mutex::new(w)));
    Ok(id)
}
#[derive(Deserialize)]
struct Replay {
    world: u32,
    from: u64,
    rate: f64,
}
async fn replay(
    State(s): State<Arc<App>>,
    Query(q): Query<Replay>,
    upgrade: WebSocketUpgrade,
) -> Result<Response, (StatusCode, String)> {
    if !q.rate.is_finite() || !(0.05..=1.).contains(&q.rate) {
        return Err(bad("playback rate outside 0.05 to 1"));
    }
    let history = History::reader(&s.db).map_err(bad)?;
    history.trace(q.world, q.from).map_err(bad)?;
    drop(history);
    // Playback clock is independent of disk latency and of the head of the live world.
    let ticks_s = if s.rate == 0 { 512 } else { s.rate };
    Ok(upgrade.on_upgrade(move|mut socket|async move{
 let mut interval=tokio::time::interval(Duration::from_millis(50));let origin=Instant::now();let mut last=None;
 loop{tokio::select!{incoming=socket.recv()=>match incoming{None|Some(Err(_))|Some(Ok(Message::Close(_)))=>break,_=>continue},_=interval.tick()=>{
 let position=q.from as f64+origin.elapsed().as_secs_f64()*ticks_s as f64*q.rate;let tick=position.floor() as u64;if last==Some(tick){continue}
 let state=s.clone();let res=tokio::task::spawn_blocking(move||->Result<(Trace,Trace,u64)>{let h=History::reader(&state.db)?;let head=h.head(q.world)?;let t=tick.min(head);Ok((h.trace(q.world,t)?,h.trace(q.world,t.saturating_add(1).min(head))?,head))}).await;
 let Ok(Ok((a,b,head)))=res else{break};if last==Some(a.tick){continue}last=Some(a.tick);let f=position.fract();let lerp=|x:f64,y:f64|x+(y-x)*f;let data=json!({"tick":a.tick,"live_tick":head,"rate":q.rate,"par":lerp(a.par,b.par),"temperature_k":lerp(a.temperature_k,b.temperature_k),"sea_level_m":lerp(a.sea_level_m,b.sea_level_m)});
 if socket.send(Message::Text(data.to_string().into())).await.is_err(){break}
 }}}}).into_response())
}
#[derive(Deserialize)]
struct AssayQuery {
    world: u32,
    ancestor_tick: u64,
    present_tick: u64,
    steps: u64,
}
async fn ancestry(State(s): State<Arc<App>>, Query(q): Query<AssayQuery>) -> HttpResult {
    if q.ancestor_tick > q.present_tick
        || q.present_tick - q.ancestor_tick > 524288
        || !(1..=60000).contains(&q.steps)
    {
        return Err(bad("assay tick range outside lab budget"));
    }
    let result = tokio::task::spawn_blocking(move || -> Result<Value> {
        let h = History::reader(&s.db)?;
        let old = h.restore(q.world, q.ancestor_tick)?;
        let current = h.restore(q.world, q.present_tick)?;
        world_server::ancestry::assay(&old, &current, q.steps)
    })
    .await
    .map_err(bad)?
    .map_err(bad)?;
    Ok(Json(result))
}
fn rss() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|s| s.starts_with("VmRSS:"))
                .and_then(|s| s.split_whitespace().nth(1))
                .and_then(|x| x.parse::<u64>().ok())
        })
        .unwrap_or(0)
        * 1024
}
fn pump(
    a: Args,
    s: Arc<App>,
    halt: Arc<AtomicBool>,
    quarantined: Vec<u32>,
    requests: mpsc::Receiver<ForkCommand>,
    mut db: History,
) -> Result<()> {
    let mut stopped = quarantined;
    let mut last_mem = Instant::now();
    let mut deadline = Instant::now();
    loop {
        if halt.load(Ordering::Acquire) {
            break;
        }
        let mut advanced = 0;
        while let Ok(request) = requests.try_recv() {
            let result = create_fork(&mut db, &s, request.args);
            let _ = request.reply.send(result.map_err(|e| e.to_string()));
        }
        let slots = s
            .worlds
            .read()
            .map_err(|_| anyhow!("world registry"))?
            .clone();
        for (id, slot) in slots {
            if stopped.contains(&id) {
                continue;
            }
            let mut w = slot.lock().map_err(|_| anyhow!("world mutex poisoned"))?;
            let n = 64.min(a.until_tick.unwrap_or(u64::MAX).saturating_sub(w.tick));
            if n == 0 {
                continue;
            }
            let span =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Vec<Trace>> {
                    let mut batch = Vec::with_capacity(n as usize);
                    for _ in 0..n {
                        if id == 1 && a.panic_custom_at == Some(w.tick + 1) {
                            panic!("requested quarantine fixture")
                        }
                        w.step().map_err(anyhow::Error::msg)?;
                        batch.push(Trace::observe(&w));
                    }
                    Ok(batch)
                }));
            let batch = match span {
                Ok(Ok(b)) => b,
                _ if id > 0 => {
                    db.quarantine(id, "custom tick failure")?;
                    *w = db.restore(id, db.head(id)?)?;
                    stopped.push(id);
                    continue;
                }
                _ => return Err(anyhow!("canonical tick failure at {}", w.tick)),
            };
            let checkpoint =
                w.tick % 8192 < n || batch.iter().any(|b| b.tick % protocol::YEAR == 0);
            db.commit(id, &w, &batch, checkpoint)?;
            let mut rings = s.ring.lock().map_err(|_| anyhow!("ring mutex"))?;
            let ring = rings.entry(id).or_default();
            for f in batch {
                if ring.len() >= 4096 {
                    ring.pop_front();
                }
                ring.push_back(f)
            }
            advanced = advanced.max(n);
        }
        if advanced == 0 {
            break;
        }
        if last_mem.elapsed() >= Duration::from_secs(1) {
            ensure!(
                rss() <= a.mem_budget * 900000,
                "RSS exceeds 90% watchdog at {} bytes",
                rss()
            );
            last_mem = Instant::now()
        }
        if a.ticks_per_second > 0 {
            deadline += Duration::from_secs_f64(advanced as f64 / a.ticks_per_second as f64);
            if let Some(d) = deadline.checked_duration_since(Instant::now()) {
                std::thread::sleep(d)
            }
        }
    }
    db.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // Bounded arenas keep the CPU and database workers from retaining separate
    // large heaps after infrequent geological jobs and historical inspections.
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 2);
    }
    run()
}
#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn run() -> Result<()> {
    let a = Args::parse();
    ensure!(
        a.forks <= 3 && a.mem_budget > 0 && a.mem_budget <= 3500,
        "invalid memory/fork configuration"
    );
    rayon::ThreadPoolBuilder::new()
        .stack_size(8 * 1024 * 1024)
        .build_global()?;
    if a.planet_only {
        let mut w = World::new(CANONICAL_SEED).map_err(anyhow::Error::msg)?;
        let end = a
            .model_years
            .checked_mul(protocol::YEAR)
            .ok_or_else(|| anyhow!("year overflow"))?;
        w.geo
            .planet_only(&mut w.ledger, 0, end)
            .map_err(anyhow::Error::msg)?;
        w.audit().map_err(anyhow::Error::msg)?;
        println!(
            "{}",
            json!({"model_years":a.model_years,"geological_years":w.geo.geological_years,"orbital_years":w.geo.orbital_years,"ledger":w.ledger.totals().map(|n|n.to_string()),"temperature_k":w.geo.temperature_k()})
        );
        return Ok(());
    }
    if let Some(p) = a.db.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?
        }
    }
    let mut db = History::open(&a.db)?;
    if db.ids()?.is_empty() {
        let w = if let Some(p) = &a.bootstrap {
            unpack(&fs::read(p)?)?
        } else {
            World::new(CANONICAL_SEED).map_err(anyhow::Error::msg)?
        };
        db.create(0, "canonical", &w)?
    }
    let original = db.restore(0, db.head(0)?)?;
    for id in 1..=a.forks {
        if db.ids()?.iter().any(|r| r.0 == id) {
            continue;
        }
        let mut w = original.clone();
        let name = match id {
            1 => {
                w.clocks.geo_accel = 200000;
                w.geo.geo_accel = 200000;
                w.geo.trigger_impact(w.tick + 1);
                "impact-custom"
            }
            2 => {
                w.prevalence.memory = true;
                w.prevalence.pulse(0.02).map_err(anyhow::Error::msg)?;
                "population-ecology"
            }
            _ => "twin",
        };
        db.create(id, name, &w)?
    }
    let mut worlds = BTreeMap::new();
    let mut quarantine = vec![];
    for (id, _, head, error) in db.ids()? {
        if error.is_some() {
            quarantine.push(id)
        }
        worlds.insert(id, Arc::new(Mutex::new(db.restore(id, head)?)));
    }

    let (requests, incoming) = mpsc::sync_channel(3);
    let state = Arc::new(App {
        requests,
        rate: a.ticks_per_second,
        db: a.db.clone(),
        dir: a.checkpoints.clone(),
        worlds: RwLock::new(worlds),
        ring: Default::default(),
    });
    let halt = Arc::new(AtomicBool::new(false));
    let (ended, rx) = tokio::sync::oneshot::channel();
    let app = Router::new()
        .route("/api/health", get(health))
        .route("/api/qa/checkpoints", get(catalog))
        .route("/api/qa/checkpoints/{name}", get(checkpoint))
        .route("/api/history/{world}/{tick}", get(inspect))
        .route("/api/globe/{world}/{tick}", get(globe))
        .route("/api/site/{world}/{tick}/{cell}", get(site))
        .route("/api/slowmo/{world}/{tick}", get(point))
        .route("/api/forks", post(fork))
        .route("/api/lab/ancestry", get(ancestry))
        .route("/api/timeline/{world}/{tick}", get(time_lapse))
        .route("/ws/replay", get(replay))
        .route("/ws", get(ws))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind(a.bind).await?;
    println!("Listening on {}", listener.local_addr()?);
    let stop = halt.clone();
    let worker = std::thread::spawn(move || {
        let result = pump(a, state, stop, quarantine, incoming, db);
        let _ = ended.send(());
        result
    });
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {_=tokio::signal::ctrl_c()=>(),_=rx=>()}
            halt.store(true, Ordering::Release);
        })
        .await?;
    worker
        .join()
        .map_err(|_| anyhow!("simulation thread panicked"))??;
    Ok(())
}
