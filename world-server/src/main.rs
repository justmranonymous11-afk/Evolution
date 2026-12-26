use anyhow::{anyhow, ensure, Context, Result};
use axum::{
    body::Bytes,
    extract::{
        ws::{Message, WebSocketUpgrade},
        Path, Query, Request, State,
    },
    http::{header, HeaderMap, StatusCode, Uri},
    middleware::{from_fn_with_state, Next},
    response::{IntoResponse, Response},
    routing::{any, get, post},
    Json, Router,
};
use clap::Parser;
use protocol::{
    chemistry::{Pool, Species},
    wire::{Channel, Frame, PacketBody},
    CustomPhysics, Genome, SimilarityFrame, TimeScales,
};
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use sim_life::LifeMetrics;
use sim_patho::packet_probe_totals;
use sim_world::{PhysicalProbeKind, World, CANONICAL_SEED};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fs,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, RwLock,
    },
    time::{Duration, Instant, SystemTime},
};
use tokio::sync::Semaphore;
use world_server::{
    about,
    access::{self, Access},
    checkpoints,
    globe::Globe,
    history::{pack, unpack, Change, History, Trace},
    jobs::{self, Gate, Stop},
    people::{self, Answer, Author, By, Collection, Here, Note, People},
    question,
    record::{self, Bodies, LineAsk, Origin, Recorder, Records, Rows},
    refusal::{Refusal, Why},
    series::Pages,
    static_files::StaticDir,
    views::{self, Slot, View},
    watch::Followed,
};

/// World ID of the replaceable, always paused QA checkpoint.
const QA_WORLD: u32 = 999;
/// Longest QA advance: the snapshot interval, which already bounds the replay behind a history read.
const QA_STEP_MAX: u64 = SNAPSHOT_TICKS;
/// Most ticks in one committed batch.
const BATCH_TICKS: u64 = 64;
/// Slow worlds commit shorter batches, so that the head follows them about this closely.
/// At the default 512 ticks/s this is one full batch.
const ROUND_TIME: Duration = Duration::from_millis(125);
/// Ticks between full snapshots.
const SNAPSHOT_TICKS: u64 = 8192;
// A batch never crosses a multiple of `BATCH_TICKS`, so these intervals end a batch exactly.
const _: () = assert!(
    SNAPSHOT_TICKS % BATCH_TICKS == 0 && protocol::YEAR % SNAPSHOT_TICKS == 0,
    "a snapshot or a year would fall inside a batch"
);
/// Time for open requests to finish once the server stops, and then for background work.
const CLOSE_TIME: Duration = Duration::from_secs(5);
const END_TIME: Duration = Duration::from_secs(3);
/// Longest time that the answer to a new watch waits until the watch can begin.
const WATCH_READY: Duration = Duration::from_secs(4);
/// When to come back if too many requests of one kind wait already.
const COME_BACK: u64 = 5;
/// A round lasts at least this many times its commits, so a slow disk costs at most about 5%.
const COMMIT_SPACING: u32 = 20;
/// Requests that change something and are open at the same time, of the owner and of all others.
const OPEN_CHANGES: usize = 4;
/// Longest time for the body of such a request to arrive, and its size for all but the owner.
const BODY_TIME: Duration = Duration::from_secs(10);
const BODY_MAX: usize = 16 * 1024;
const OWNER_BODY_MAX: usize = 2 * 1024 * 1024;
/// Largest body for the people log.
const LOG_BODY_MAX: usize = 4096;
/// Time between two prepared worlds opened by anybody but the owner.
const ACTIVATE_SPACING: Duration = Duration::from_secs(60);

#[derive(Parser, Clone)]
struct Args {
    #[arg(long, default_value = "artifacts/canonical.sqlite")]
    db: PathBuf,
    #[arg(long, default_value = "artifacts/qa_checkpoints")]
    checkpoints: PathBuf,
    /// Address to listen on. Other computers reach the server only when this is not a loopback
    /// address; then set GENESIS_OWNER_KEY, or nobody can change its worlds.
    #[arg(long, default_value = "127.0.0.1:8080")]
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
    /// Folder with the built browser client (`index.html` and assets), served on the same port.
    #[arg(long)]
    static_dir: Option<PathBuf>,
    /// Keep only the first full copy, the newest 32 and every 65,536th tick. Births, deaths and bodies
    /// all stay. Without this every full copy is kept.
    #[arg(long)]
    thin_copies: bool,
    /// File of the people log. Left out: `people.sqlite` next to the database.
    #[arg(long)]
    people: Option<PathBuf>,
    /// Experimental runtime scale tier: `standard` (frozen Gate 1/3 limits) or `high` (64 GB workstations).
    #[arg(long, default_value = "standard")]
    scale_tier: String,
}

enum AdminCommand {
    Fork {
        args: ForkArgs,
        reply: tokio::sync::oneshot::Sender<Result<u32, String>>,
    },
    CreateWorld {
        args: CreateWorldArgs,
        reply: tokio::sync::oneshot::Sender<Result<u32, String>>,
    },
    Probe {
        args: ProbeArgs,
        reply: tokio::sync::oneshot::Sender<Result<Value, String>>,
    },
}

struct App {
    db: PathBuf,
    dir: PathBuf,
    rate: u64,
    scale_tier: String,
    requests: mpsc::SyncSender<AdminCommand>,
    worlds: RwLock<BTreeMap<u32, Arc<Slot>>>,
    qa: RwLock<Option<Arc<QaWorld>>>,
    // Work that holds whole worlds in memory, one of each kind at a time.
    activations: Gate,
    replays: Gate,
    /// Apart from `replays`, because an assay may run for hours while others look at history.
    assays: Gate,
    downloads: Gate,
    ring: Mutex<BTreeMap<u32, VecDeque<Trace>>>,
    last_probe: Mutex<Instant>,
    access: Access,
    owner_changes: Semaphore,
    open_changes: Semaphore,
    log_changes: Semaphore,
    /// When a visitor last opened a prepared world.
    opened: Mutex<Option<Instant>>,
    records: Arc<Records>,
    /// Counts for returning visitors go through millions of births, so one at a time.
    visits: Gate,
    /// The chain of the people log is computed again by one at a time.
    checks: Gate,
    /// Pages of the people log.
    pages: Gate,
    question: question::Kept,
    /// Put together once, at the start.
    about: Bytes,
    prepared: Vec<Value>,
    people: Arc<People>,
    /// When a fault of the record or of the log was last printed.
    told: Mutex<BTreeMap<&'static str, Instant>>,
}

/// A checkpoint held under `QA_WORLD`. It never advances after activation and has no history.
struct QaWorld {
    name: String,
    /// Digest of the state as loaded and advanced, before the view re-sorts its organisms.
    state_blake3: String,
    origin: Arc<Origin>,
    view: Arc<View>,
}

/// A world and its committed state that is public now.
struct Seen {
    id: u32,
    origin: Arc<Origin>,
    view: Arc<View>,
    /// None for the prepared world.
    slot: Option<Arc<Slot>>,
}

type HttpError = (StatusCode, String);
type HttpResult = Result<Json<Value>, HttpError>;
/// A refusal of an address that had plain-text ones before it got new ones.
enum Fault {
    Plain(HttpError),
    Told(Refusal),
}
impl From<HttpError> for Fault {
    fn from(e: HttpError) -> Self {
        Self::Plain(e)
    }
}
impl From<Refusal> for Fault {
    fn from(r: Refusal) -> Self {
        Self::Told(r)
    }
}
impl IntoResponse for Fault {
    fn into_response(self) -> Response {
        match self {
            Self::Plain(e) => e.into_response(),
            Self::Told(r) => r.into_response(),
        }
    }
}
fn bad(e: impl std::fmt::Display) -> HttpError {
    (StatusCode::BAD_REQUEST, e.to_string())
}

impl Seen {
    /// The same for the people log.
    fn here(&self) -> Here<'_> {
        Here {
            world: self.id,
            origin: &self.origin,
            now: &self.view,
            runs: self.slot.as_deref().is_some_and(|slot| !slot.is_stopped()),
            prepared: self.slot.is_none(),
        }
    }
}

impl App {
    /// Shared lookup of every endpoint that reads current state: live worlds and the QA slot.
    fn view(&self, id: u32) -> Result<Arc<View>, HttpError> {
        if id == QA_WORLD {
            return Ok(self.qa()?.view.clone());
        }
        let slot = self.worlds.read().map_err(bad)?.get(&id).cloned();
        Ok(slot.ok_or_else(|| bad("unknown world"))?.read())
    }

    fn qa(&self) -> Result<Arc<QaWorld>, HttpError> {
        self.qa
            .read()
            .map_err(bad)?
            .clone()
            .ok_or_else(|| bad("no QA checkpoint is active in world 999"))
    }

    /// The world with this number as everybody sees it now, unless `key` is that of another one.
    fn seen(&self, id: u32, key: Option<&str>) -> Result<Seen, Refusal> {
        let (origin, view, slot) = match id {
            QA_WORLD => {
                let qa = self.qa().map_err(|_| Why::unknown_world)?;
                (qa.origin.clone(), qa.view.clone(), None)
            }
            _ => {
                let worlds = self.worlds.read().unwrap_or_else(|e| e.into_inner());
                let slot = worlds.get(&id).cloned().ok_or(Why::unknown_world)?;
                let origin = self.records.origin(id).ok_or(Why::record_offline)?;
                (origin, slot.read(), Some(slot))
            }
        };
        origin.same_world(key)?;
        Ok(Seen { id, origin, view, slot })
    }

    /// The QA world at `tick`. Its slot holds a single tick, so any other tick is an error.
    fn qa_at(&self, tick: u64) -> Result<Arc<QaWorld>, HttpError> {
        let qa = self.qa()?;
        if qa.view.tick != tick {
            return Err(bad(format!(
                "world {QA_WORLD} holds only tick {}",
                qa.view.tick
            )));
        }
        Ok(qa)
    }

    /// Prints why something gave no answer. Once a minute is enough: anybody can ask as often as they
    /// like.
    fn complain(&self, who: &'static str, e: &anyhow::Error) {
        let mut told = self.told.lock().unwrap_or_else(|e| e.into_inner());
        if told.get(who).is_none_or(|t| t.elapsed() >= Duration::from_secs(60)) {
            told.insert(who, Instant::now());
            eprintln!("[world-server] {who} gave no answer: {e:#}");
        }
    }

    /// Runs a short database read on its own connection, so no reader waits for another one.
    async fn query<T: Send + 'static>(
        self: &Arc<Self>,
        f: impl FnOnce(&History) -> Result<T> + Send + 'static,
    ) -> Result<T, HttpError> {
        let state = self.clone();
        tokio::task::spawn_blocking(move || f(&History::reader(&state.db)?))
            .await
            .map_err(bad)?
            .map_err(bad)
    }
}

/// Stands before every address that changes something: from the own page only, from the owner only
/// where `owner` says so, not longer than `most` bytes and not too many at once.
async fn guard(
    s: &App,
    owner: bool,
    (places, most): (&Semaphore, usize),
    request: Request,
    next: Next,
) -> Response {
    let may = access::own_page(request.headers()).and_then(|()| match owner {
        true => s.access.owner(request.headers()),
        false => Ok(()),
    });
    if let Err(refusal) = may {
        return refusal.into_response();
    }
    // The body comes first, so that a slow sender does not hold a place.
    let (head, body) = request.into_parts();
    let body = match tokio::time::timeout(BODY_TIME, axum::body::to_bytes(body, most)).await {
        Ok(Ok(body)) => body,
        Ok(Err(_)) => return Refusal::new(Why::too_large).with("bytes", most).into_response(),
        Err(_) => return StatusCode::REQUEST_TIMEOUT.into_response(),
    };
    let Ok(_place) = places.try_acquire() else {
        return try_again(Duration::from_secs(1)).into_response();
    };
    next.run(Request::from_parts(head, body.into())).await
}

async fn guard_owner(State(s): State<Arc<App>>, request: Request, next: Next) -> Response {
    guard(&s, true, (&s.owner_changes, OWNER_BODY_MAX), request, next).await
}

async fn guard_open(State(s): State<Arc<App>>, request: Request, next: Next) -> Response {
    guard(&s, false, (&s.open_changes, BODY_MAX), request, next).await
}

async fn guard_log(State(s): State<Arc<App>>, request: Request, next: Next) -> Response {
    guard(&s, false, (&s.log_changes, LOG_BODY_MAX), request, next).await
}

fn try_again(after: Duration) -> Refusal {
    let seconds = after.as_millis().div_ceil(1000).max(1) as u64;
    Refusal::new(Why::try_again).with("seconds", seconds)
}

async fn unknown_address() -> Refusal {
    Why::unknown_address.into()
}

async fn health(State(s): State<Arc<App>>) -> HttpResult {
    let ids = s.query(|h| h.ids()).await?;
    let qa = s.qa.read().map_err(bad)?.as_ref().map(|q| {
        json!({
            "world": QA_WORLD,
            "name": q.name,
            "tick": q.view.tick,
            "paused": true
        })
    });
    Ok(Json(json!({
        "worlds": ids,
        "qa": qa,
        "rss_bytes": rss(),
        "wire_version": protocol::wire::GNS3_VERSION,
        "macro_wire_version": protocol::wire::GNS3_MACRO_VERSION,
        "wire_formats": ["gns2", "gns3"],
        "scale_tier": s.scale_tier
    })))
}

async fn static_file(State(site): State<Arc<StaticDir>>, uri: Uri, headers: HeaderMap) -> Response {
    tokio::task::spawn_blocking(move || site.respond(&uri, &headers))
        .await
        .unwrap_or_else(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response())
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
    let dir = s.dir.clone();
    let body = s
        .downloads
        .run(move |_| {
            checkpoints::load(&dir, &e)?;
            Ok(fs::read(dir.join(&e.file))?)
        })
        .await
        .map_err(bad)?;
    Ok(([("content-type", "application/octet-stream")], body).into_response())
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct QaArgs {
    paused: Option<bool>,
    step_ticks: Option<u64>,
}

/// Replaces the QA world by a freshly loaded checkpoint, advanced by `step_ticks`. The same name
/// and step count always give the same state, whatever was active before. The slot is written before
/// the turn passes on, so the last activation that was accepted is the one that stays.
/// Anybody may open one, once a minute for the whole server; only the owner may advance it.
async fn activate_qa(
    State(s): State<Arc<App>>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>, Response> {
    let owner = s.access.owner(&headers);
    if owner.is_ok() {
        return activate(s, name, body, true).await.map_err(IntoResponse::into_response);
    }
    // Its place in time is given back when nothing was opened.
    let before = {
        let mut opened = s.opened.lock().map_err(|e| bad(e).into_response())?;
        let since = opened.map_or(ACTIVATE_SPACING, |t| t.elapsed());
        if since < ACTIVATE_SPACING {
            return Err(try_again(ACTIVATE_SPACING - since).into_response());
        }
        opened.replace(Instant::now())
    };
    let result = activate(s.clone(), name, body, false).await;
    if result.is_err() {
        *s.opened.lock().map_err(|e| bad(e).into_response())? = before;
    }
    result.map_err(IntoResponse::into_response)
}

async fn activate(s: Arc<App>, name: String, body: Bytes, owner: bool) -> Result<Json<Value>, Fault> {
    let args: QaArgs = if body.is_empty() {
        QaArgs::default()
    } else {
        serde_json::from_slice(&body).map_err(bad)?
    };
    if args.step_ticks.is_some() && !owner {
        return Err(Refusal::new(Why::owner_only).into());
    }
    let step_ticks = args.step_ticks.unwrap_or(0);
    if args.paused == Some(false) {
        return Err(bad("the QA world is always paused; use step_ticks to advance it").into());
    }
    if step_ticks > QA_STEP_MAX {
        return Err(bad(format!("step_ticks must be at most {QA_STEP_MAX}")).into());
    }
    let entry = checkpoints::list(&s.dir)
        .map_err(bad)?
        .into_iter()
        .find(|e| e.name == name)
        .ok_or((StatusCode::NOT_FOUND, "unknown checkpoint".into()))?;
    let state = s.clone();
    let activated = s.activations.try_run(move |stop| -> Result<Value> {
        let loaded = checkpoints::load_with_provenance(&state.dir, &entry)?;
        let mut w = loaded.world;
        let end = w
            .tick
            .checked_add(step_ticks)
            .ok_or_else(|| anyhow!("tick overflow"))?;
        jobs::advance(&mut w, end, stop)?;
        let state_blake3 = w.hash().map_err(anyhow::Error::msg)?;
        stop.check()?;
        let mut slot = state.qa.write().map_err(|_| anyhow!("QA slot"))?;
        let epoch = slot.as_ref().map_or(1, |q| q.view.epoch + 1);
        let out = json!({
            "world": QA_WORLD,
            "name": entry.name,
            "tick": w.tick,
            "checkpoint_tick": entry.tick,
            "paused": true,
            "state_blake3": state_blake3,
            "provenance": entry.provenance,
            "certified": entry.certified,
            "format_version": loaded.format_version,
            "load_notes": loaded.provenance_notes
        });
        *slot = Some(Arc::new(QaWorld {
            name: entry.name,
            origin: Origin::new(QA_WORLD, w.seed, &state_blake3, w.tick, SystemTime::now()).into(),
            state_blake3,
            view: Arc::new(View::new(w, epoch)),
        }));
        Ok(out)
    });
    activated
        .await
        .ok_or_else(|| {
            (
                StatusCode::CONFLICT,
                "another QA activation is running".to_string(),
            )
        })?
        .map_err(|e| bad(format!("{e:#}")).into())
        .map(Json)
}

async fn point(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    if id == QA_WORLD {
        let sample = Trace::observe(&s.qa_at(tick)?.view);
        return Ok(Json(json!({"source":"qa","sample":sample})));
    }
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
    let stored = s.query(move |h| h.stored_trace(id, tick)).await?;
    let t = or_snapshot(s, id, tick, stored).await?;
    Ok(Json(json!({"source":"disk","sample":t})))
}

fn patho_snapshot_json(w: &World, include_immune: bool, include_counters: bool) -> Value {
    let prev = w.live_viral_prevalence();
    let mut map = serde_json::Map::new();
    map.insert("active_strains".to_string(), json!(w.patho.arena.active_count()));
    map.insert(
        "extant_viral_strains".to_string(),
        json!(w.patho.extant_viral_strain_count()),
    );
    map.insert("infected_hosts".to_string(), json!(prev.live_infected));
    map.insert("live_infected_hosts".to_string(), json!(prev.live_infected));
    map.insert(
        "dormant_infected_spores".to_string(),
        json!(prev.dormant_infected),
    );
    map.insert("prevalence".to_string(), json!(prev.live_prevalence));
    map.insert("viral_mass_umol".to_string(), json!(w.patho.viral_mass_total()));
    map.insert("particle_umol".to_string(), json!(w.patho.particle_total()));
    if include_immune {
        map.insert("immune_enabled".to_string(), json!(w.patho.immune_enabled));
    }
    if include_counters {
        map.insert("excisions".to_string(), json!(w.patho.total_excisions));
        map.insert("transductions".to_string(), json!(w.patho.total_transductions));
        map.insert("clearances".to_string(), json!(w.patho.total_clearances));
    }
    map.insert("omega_epi".to_string(), json!(w.patho.arena.omega_summary()));
    Value::Object(map)
}

async fn inspect(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    at_tick(s, id, tick, |w| {
        let (hash, life) = match w {
            Past::Replayed(w) => (w.hash().map_err(anyhow::Error::msg)?, w.life.metrics()),
            Past::Qa(q) => (q.state_blake3.clone(), q.view.life_metrics().clone()),
        };
        Ok(json!({
            "tick": w.tick,
            "hash": hash,
            "frame": w.frame,
            "time_scales": w.clocks,
            "life": life,
            "patho": patho_snapshot_json(w, true, false),
            "pending": w.geo.pending_commits(),
            "ledger": w.ledger.totals().map(|i| i.to_string())
        }))
    })
    .await
    .map(Json)
}

async fn globe(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    at_tick(s, id, tick, move |w| {
        let sites = (0..w.geo.cell_count())
            .map(|i| w.geo.site(i, tick))
            .collect::<Vec<_>>();
        Ok(json!({"tick": tick, "sites": sites}))
    })
    .await
    .map(Json)
}

async fn time_lapse(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    let globe = if id == QA_WORLD {
        Globe::capture(&s.qa_at(tick)?.view)
    } else {
        s.query(move |h| h.globe(id, tick)).await?
    };
    Ok(Json(json!(globe)))
}

async fn site(
    State(s): State<Arc<App>>,
    Path((id, tick, cell)): Path<(u32, u64, usize)>,
) -> HttpResult {
    if cell >= views::CELLS {
        return Err(bad("unknown cell"));
    }
    at_tick(s, id, tick, move |w| {
        Ok(json!(w.geo.site(cell, tick).context("unknown cell")?))
    })
    .await
    .map(Json)
}

async fn drill_core(
    State(s): State<Arc<App>>,
    Path((id, tick, cell)): Path<(u32, u64, usize)>,
) -> HttpResult {
    if cell >= views::CELLS {
        return Err(bad("unknown cell"));
    }
    at_tick(s, id, tick, move |w| {
        let layers = w.geo.drill_core(cell);
        let site = w.geo.site(cell, tick).context("unknown cell")?;
        let total_ir: i64 = layers.iter().map(|l| i64::from(l.ir_umol)).sum();
        let fossil_count = layers.iter().filter(|l| l.fossil.is_some()).count();
        Ok(json!({
            "world": id,
            "tick": tick,
            "cell": cell,
            "site": site,
            "layer_count": layers.len(),
            "total_strata_ir_umol": total_ir,
            "fossil_count": fossil_count,
            "layers": layers
        }))
    })
    .await
    .map(Json)
}

#[derive(Deserialize)]
struct PhylogenyQuery {
    limit: Option<usize>,
}

async fn phylogeny(
    State(s): State<Arc<App>>,
    Path(id): Path<u32>,
    Query(q): Query<PhylogenyQuery>,
) -> HttpResult {
    let limit = q.limit.unwrap_or(512).min(4096);
    let view = s.view(id).ok();
    let rows = match &view {
        Some(v) if id == QA_WORLD => v.phylogeny(limit),
        _ => s.query(move |h| h.phylogeny(id, limit)).await?,
    };
    let (live_count, isolated_clades, max_generation) = view.map_or((0, 0, 0), |w| {
        let m = tokio::task::block_in_place(|| w.life_metrics());
        (m.population, m.isolated_clades, m.max_generation)
    });
    Ok(Json(json!({
        "world": id,
        "live_population": live_count,
        "isolated_clades": isolated_clades,
        "max_generation": max_generation,
        "rows": rows
    })))
}

async fn organism_detail(
    State(s): State<Arc<App>>,
    Path((id, org_id)): Path<(u32, u64)>,
) -> Result<Json<Value>, Fault> {
    let w = s.view(id)?;
    let Some(org) = w.life.organisms.iter().find(|o| o.id == org_id) else {
        let (records, now) = (s.records.clone(), w.clone());
        let state = tokio::task::spawn_blocking(move || match id {
            QA_WORLD if now.life.spores.iter().any(|s| s.id == org_id) => "dormant",
            QA_WORLD => "unknown",
            _ => records.not_awake(id, org_id, &now).unwrap_or("unknown"),
        });
        return Err(Refusal::new(Why::not_awake)
            .with("id", org_id)
            .with("state", state.await.map_err(bad)?)
            .into());
    };
    let world_key = match id {
        QA_WORLD => Some(s.qa()?.origin.key.clone()),
        _ => s.records.origin(id).map(|o| o.key.clone()),
    };
    let patho_state = w.patho.hosts.get(&org.id);
    Ok(Json(json!({
        "world": id,
        "tick": w.tick,
        "id": org.id,
        "parent": org.parent,
        "second_parent": org.second_parent,
        "generation": org.generation,
        "cell": org.cell,
        "biomass": org.biomass,
        "atp_uj": org.atp_uj,
        "nodes": org.nodes,
        "position": org.position,
        "heading_rad": org.heading_rad,
        "pigment_nm": org.genome.pigment_nm,
        "surface_tags": org.genome.surface_tags,
        "self_tag": org.genome.self_tag,
        "plan_horizon": org.genome.plan_horizon,
        "phenotype": org.phenotype(),
        "tissue_simplex": org.expr.tissue_simplex,
        "brain_mse": org.brain.mse(),
        "patho": patho_state,
        "world_key": world_key,
        "birth_tick": org.birth_tick,
        "genome_hash": format!("{:016x}", org.genome_hash()),
        "own_speed_mm_s": org.active_speed_ms * 1000.0,
        "drift_speed_mm_s": org.drift_speed_ms * 1000.0,
        "holds_bed": org.sessile_anchored,
        "gut_fill": org.gut_fill
    })))
}

type Words = HashMap<String, String>;

/// A whole number from the path or the query of a new address.
fn number(name: &str, text: &str, from: u64, to: u64) -> Result<u64, Refusal> {
    let n = text.parse().ok().filter(|n| (from..=to).contains(n));
    n.ok_or_else(|| {
        Refusal::parameter(
            name,
            match to {
                record::ID_MAX => format!("it is a whole number from {from} on"),
                _ => format!("it is a whole number from {from} to {to}"),
            },
        )
    })
}

/// The same for one that may be left out.
fn word(query: &Words, name: &str, default: u64, from: u64, to: u64) -> Result<u64, Refusal> {
    query.get(name).map_or(Ok(default), |text| number(name, text, from, to))
}

/// The world that an address names, or the refusal of its `world_key`.
fn asked(s: &App, world: &str, query: &Words) -> Result<Seen, Refusal> {
    let id = number("world", world, 0, u32::MAX.into())? as u32;
    s.seen(id, query.get("world_key").map(String::as_str))
}

/// Answers from the family record about the committed state that everybody sees now.
async fn recorded(
    s: Arc<App>,
    world: &str,
    query: &Words,
    f: impl FnOnce(&Records, u32, &Origin, &View) -> record::Reply + Send + 'static,
) -> Result<Json<Value>, Refusal> {
    let w = asked(&s, world, query)?;
    if w.slot.is_none() {
        return Err(Why::not_recorded.into());
    }
    let records = s.records.clone();
    let answer = tokio::task::spawn_blocking(move || f(&records, w.id, &w.origin, &w.view)).await;
    answered(&s, answer.map_err(anyhow::Error::from).flatten())
}

fn too_many() -> Refusal {
    Refusal::new(Why::try_again).with("seconds", COME_BACK)
}

fn answered(s: &App, answer: record::Reply) -> Result<Json<Value>, Refusal> {
    match answer {
        Ok(answer) => answer.map(Json),
        Err(e) => {
            s.complain("the family record", &e);
            Err(Why::record_offline.into())
        }
    }
}

async fn line(
    State(s): State<Arc<App>>,
    Path((world, id)): Path<(String, String)>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let ask = LineAsk {
        id: number("id", &id, 1, record::ID_MAX)?,
        second: match q.get("follow").map(String::as_str) {
            None | Some("first") => false,
            Some("second") => true,
            Some(_) => return Err(Refusal::parameter("follow", "it is first or second")),
        },
        from_step: word(&q, "from_step", 0, 0, record::ID_MAX)?,
        limit: word(&q, "limit", 128, 1, 512)?,
    };
    recorded(s, &world, &q, move |r, world, origin, now| r.line(world, origin, now.tick, &ask)).await
}

async fn fate(
    State(s): State<Arc<App>>,
    Path((world, id)): Path<(String, String)>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let id = number("id", &id, 1, record::ID_MAX)?;
    recorded(s, &world, &q, move |r, world, origin, now| r.fate(world, origin, id, now)).await
}

async fn portrait(
    State(s): State<Arc<App>>,
    Path((world, tick, id)): Path<(String, String, String)>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let at = number("tick", &tick, 0, record::ID_MAX)?;
    let id = number("id", &id, 1, record::ID_MAX)?;
    recorded(s, &world, &q, move |r, world, origin, now| {
        r.portrait(world, origin, now.tick, at, id)
    })
    .await
}

async fn status(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let seen = asked(&s, &world, &q)?;
    let (w, life) = (&seen.view, &seen.view.life);
    let (living, dormant) = (life.organisms.len() as u64, life.spores.len() as u64);
    // No body comes or goes without being counted, so this is the same at any tick.
    let founders = (living + dormant + life.deaths).checked_sub(life.births + life.abiogenesis_events);
    let slot = seen.slot.as_deref();
    let (kind, state) = match slot {
        None => ("prepared", "paused"),
        Some(slot) => (
            if seen.id == 0 { "main" } else { "copy" },
            if slot.is_stopped() { "stopped" } else { "running" },
        ),
    };
    let name = match slot {
        Some(slot) => slot.name.clone(),
        None => s.qa().map_err(|_| Why::unknown_world)?.name.clone(),
    };
    Ok(Json(json!({
        "world": seen.id,
        "world_key": seen.origin.key,
        "tick": w.tick,
        "name": name,
        "kind": kind,
        "state": state,
        "stopped_reason": (state == "stopped").then_some("A step of this world failed, so the server stopped it."),
        "seed": seen.origin.seed,
        "started_utc": seen.origin.started_utc,
        "record_from_tick": seen.origin.start_tick,
        "founders": slot.and(founders).filter(|&n| n > 0),
        "living": living,
        "dormant": dormant,
        "births": life.births,
        "deaths": life.deaths,
        "vent_cells": life.abiogenesis_events,
        "caps": {"living": protocol::FREE_CAP, "dormant": protocol::SPORE_CAP},
        "ticks_per_s": slot.map_or(Some(0.0), Slot::pace).map(|t| (t * 100.0).round() / 100.0),
        "copy_every_ticks": SNAPSHOT_TICKS,
        "newest_copy_tick": slot.and_then(|slot| slot.newest_stored(w.tick)),
        "next_copy_tick": (state == "running").then_some((w.tick / SNAPSHOT_TICKS + 1) * SNAPSHOT_TICKS),
        "log": if s.people.is_offline() { "offline" } else { "open" },
        "record": if seen.slot.is_some() && s.records.is_offline(seen.id) { "offline" } else { "open" }
    })))
}

async fn about_all(State(s): State<Arc<App>>) -> Response {
    ([("content-type", "application/json")], s.about.clone()).into_response()
}

async fn prepared_worlds(State(s): State<Arc<App>>) -> Json<Value> {
    let qa = s.qa().ok();
    let mut items = s.prepared.clone();
    for item in items.iter_mut().filter(|i| qa.as_ref().is_some_and(|qa| i["name"] == qa.name.as_str())) {
        item["state"] = "open".into();
        item["missing"] = Value::Null;
    }
    Json(json!({"items": items, "open_world": qa.map(|_| QA_WORLD)}))
}

fn pages(q: &Words) -> Result<Pages, Refusal> {
    Ok(Pages {
        from: word(q, "from", 0, 0, record::ID_MAX)?,
        limit: word(q, "limit", 1024, 1, 2048)?,
    })
}

async fn series(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let page = pages(&q)?;
    recorded(s, &world, &q, move |r, world, origin, now| r.series(world, origin, now.tick, &page)).await
}

async fn shares(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let page = pages(&q)?;
    recorded(s, &world, &q, move |r, world, origin, now| r.shares(world, origin, now.tick, &page)).await
}

/// Most organisms that a visitor can ask about at once.
const FOLLOWED_MAX: usize = 16;

async fn since(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let needed = |name: &str| q.get(name).ok_or_else(|| Refusal::parameter(name, "it is needed"));
    needed("world_key")?;
    let from = number("tick", needed("tick")?, 0, record::ID_MAX)?;
    let ids = q.get("ids").map_or("", String::as_str).split(',').filter(|id| !id.is_empty());
    let ids: Vec<u64> = ids.map(|id| number("ids", id, 1, record::ID_MAX)).collect::<Result<_, _>>()?;
    if ids.len() > FOLLOWED_MAX {
        return Err(Refusal::parameter("ids", format!("there are more than {FOLLOWED_MAX}")));
    }
    let w = asked(&s, &world, &q)?;
    if w.slot.is_none() {
        return Err(Why::not_recorded.into());
    }
    let records = s.records.clone();
    let answer = s.visits.run_soon(move |stop| Ok(records.since(w.id, &w.origin, &w.view, from, &ids, stop)));
    answered(&s, answer.await.ok_or_else(too_many)?.flatten())
}

// ------------------------------------------------------------------ the people log

/// Whoever asks, when their browser sent its key.
fn reader(headers: &HeaderMap) -> Result<Option<Author>, Refusal> {
    let key = headers.get(people::KEY_HEADER);
    key.map(|k| Author::of(k.to_str().unwrap_or(""))).transpose()
}

fn author(headers: &HeaderMap) -> Result<Author, Refusal> {
    reader(headers)?.ok_or_else(|| Refusal::parameter("X-Genesis-Key", "it is needed"))
}

fn sent<T: DeserializeOwned>(body: &Bytes) -> Result<T, Refusal> {
    serde_json::from_slice(body).map_err(|e| Refusal::parameter("body", e.to_string()))
}

/// Works with the log on a thread that may wait.
async fn logged<T: Send + 'static>(
    s: Arc<App>,
    f: impl FnOnce(&App) -> Result<Result<T, Refusal>> + Send + 'static,
) -> Result<T, Refusal> {
    let state = s.clone();
    let answer = tokio::task::spawn_blocking(move || f(&state)).await;
    answer.map_err(anyhow::Error::from).flatten().unwrap_or_else(|e| {
        s.complain("the people log", &e);
        Err(Why::log_offline.into())
    })
}

/// 201 when something new was stored.
fn stored((new, answer): (bool, Value)) -> Response {
    let status = if new { StatusCode::CREATED } else { StatusCode::OK };
    (status, Json(answer)).into_response()
}

/// Who writes to `address`, and under which id of theirs.
fn writer(headers: &HeaderMap, address: &str, body: &Bytes) -> Result<By, Refusal> {
    By::of(author(headers)?, address, sent(body)?)
}

/// Stores something once, however often the same request comes. A request that was stored keeps its first
/// answer, so nothing that has changed since then can refuse it: not a limit, not an end of its world.
fn once(s: &App, by: By, f: impl FnOnce() -> Result<people::Reply, Refusal>) -> people::Reply {
    let again = || s.people.again(&by);
    let refusal = match again()? {
        Ok(Some(first)) => return Ok(Ok((false, first))),
        Err(refusal) => return Ok(Err(refusal)),
        Ok(None) => match f() {
            Ok(reply) => match reply? {
                Ok(stored) => return Ok(Ok(stored)),
                Err(refusal) => refusal,
            },
            Err(refusal) => refusal,
        },
    };
    // The same request may have been stored meanwhile, and that is why this one was refused.
    Ok(match again()? {
        Ok(Some(first)) => Ok((false, first)),
        _ => Err(refusal),
    })
}

/// The same for a request that names nothing but its world.
async fn added(
    s: Arc<App>,
    by: By,
    f: impl FnOnce(&App) -> Result<people::Reply, Refusal> + Send + 'static,
) -> Result<Response, Refusal> {
    logged(s, move |s| once(s, by, || f(s))).await.map(stored)
}

/// What everybody sends who writes about a world, and what they add to it.
#[derive(Deserialize)]
struct Sent<T> {
    world: u32,
    world_key: String,
    #[serde(flatten)]
    rest: T,
}

impl<T: DeserializeOwned> Sent<T> {
    fn read(s: &App, body: &Bytes) -> Result<(Seen, T), Refusal> {
        let sent: Self = sent(body)?;
        Ok((s.seen(sent.world, Some(&sent.world_key))?, sent.rest))
    }
}

#[derive(Deserialize)]
struct LookBody {
    visit: String,
    cell: u64,
}

async fn look(State(s): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Result<Response, Refusal> {
    let by = author(&headers)?;
    let (seen, look) = Sent::<LookBody>::read(&s, &body)?;
    logged(s, move |s| s.people.look(&seen.here(), &by, &look.visit, look.cell)).await.map(stored)
}

async fn looks(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let seen = asked(&s, &world, &q)?;
    logged(s, move |s| s.people.looks(&seen.here())).await.map(Json)
}

async fn place_looks(
    State(s): State<Arc<App>>,
    Path((world, cell)): Path<(String, String)>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let cell = number("cell", &cell, 0, views::CELLS as u64 - 1)?;
    let seen = asked(&s, &world, &q)?;
    logged(s, move |s| s.people.place_looks(&seen.here(), cell)).await.map(Json)
}

#[derive(Deserialize)]
struct WatchBody {
    #[serde(default)]
    cell: Option<u64>,
}

async fn open_watch(State(s): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Result<Response, Refusal> {
    let by = writer(&headers, "/api/watches", &body)?;
    let opened = logged(s, move |s| {
        let end = Instant::now() + WATCH_READY;
        let opened = once(s, by, || {
            let (seen, watch) = Sent::<WatchBody>::read(s, &body)?;
            Ok(s.people.open_watch(&seen.here(), by, watch.cell))
        })?;
        Ok(opened.map(|(new, answer)| {
            let answer = s.people.with_begin(&by, answer, WATCH_READY);
            // The next picture this visitor asks for must not be older than the way.
            let world = answer["world"].as_u64().and_then(|id| s.seen(id as u32, None).ok());
            let slot = world.as_ref().and_then(|w| w.slot.as_deref());
            let shown = |slot: &Slot| answer["begin_from_tick"].as_u64().is_none_or(|begin| slot.read().tick >= begin);
            while slot.is_some_and(|slot| !slot.is_stopped() && !shown(slot)) && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(10));
            }
            (new, answer)
        }))
    });
    opened.await.map(stored)
}

#[derive(Deserialize)]
struct AnswerBody {
    answer: String,
    #[serde(default)]
    from_tick: Option<u64>,
    #[serde(default)]
    to_tick: Option<u64>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    signed: Option<String>,
}

async fn answer_watch(
    State(s): State<Arc<App>>,
    Path(seq): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, Refusal> {
    let seq = number("seq", &seq, 1, record::ID_MAX)?;
    let by = writer(&headers, &format!("/api/watch/{seq}/answer"), &body)?;
    let body: AnswerBody = sent(&body)?;
    let answer = Answer {
        words: written(None, &body.text, &body.signed)?,
        answer: body.answer,
        from_tick: body.from_tick,
        to_tick: body.to_tick,
    };
    added(s, by, move |s| {
        let worlds: Vec<(u32, Arc<View>)> = {
            let slots = s.worlds.read().unwrap_or_else(|e| e.into_inner());
            slots.iter().map(|(id, slot)| (*id, slot.read())).collect()
        };
        Ok(s.people.answer_watch(by, seq, &answer, &s.records, |key, first| {
            let is = |id: u32| s.records.origin(id).is_some_and(|o| o.key == key);
            let all = || worlds.iter().filter(|w| is(w.0));
            // In a record from before the key held the number of a copy, two copies can have the same.
            let found = all().find(|w| Some(w.0) == first).or_else(|| all().next());
            found.map(|(id, view)| (*id, &**view))
        }))
    })
    .await
}

fn written(
    name: Option<&str>,
    text: &Option<String>,
    signed: &Option<String>,
) -> Result<Option<people::Words>, Refusal> {
    let or_nothing = |t: &Option<String>| t.clone().unwrap_or_default();
    people::Words::new(name.unwrap_or(""), &or_nothing(text), &or_nothing(signed))
}

async fn watches(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let days = word(&q, "days", 30, 1, 366)?;
    let seen = asked(&s, &world, &q)?;
    logged(s, move |s| s.people.watches(&seen.here(), days)).await.map(Json)
}

#[derive(Deserialize)]
struct KeepBody {
    organism: u64,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    signed: Option<String>,
}

async fn keep(State(s): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Result<Response, Refusal> {
    let by = writer(&headers, "/api/specimens", &body)?;
    added(s, by, move |s| {
        let (seen, kept) = Sent::<KeepBody>::read(s, &body)?;
        let words = written(kept.name.as_deref(), &kept.text, &kept.signed)?;
        Ok(s.people.keep(&seen.here(), by, kept.organism, words.as_ref(), &s.records))
    })
    .await
}

async fn specimens(
    State(s): State<Arc<App>>,
    headers: HeaderMap,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let by = reader(&headers)?;
    let ask = Collection {
        before: word(&q, "before", record::ID_MAX, 1, record::ID_MAX)?,
        limit: word(&q, "limit", 24, 1, 48)?,
        line_ended: match q.get("line_ended").map(String::as_str) {
            None | Some("false") => false,
            Some("true") => true,
            Some(_) => return Err(Refusal::parameter("line_ended", "it is true or false")),
        },
        world_key: q.get("world_key").cloned(),
    };
    let running: Vec<String> = {
        let slots = s.worlds.read().unwrap_or_else(|e| e.into_inner());
        let running = slots.iter().filter(|(_, slot)| !slot.is_stopped());
        running.filter_map(|(id, _)| Some(s.records.origin(*id)?.key.clone())).collect()
    };
    logged(s, move |s| s.people.specimens(&ask, by.as_ref(), &running)).await.map(Json)
}

async fn specimen(
    State(s): State<Arc<App>>,
    headers: HeaderMap,
    Path(n): Path<String>,
) -> Result<Response, Refusal> {
    let (by, n) = (reader(&headers)?, number("number", &n, 1, record::ID_MAX)?);
    let body = logged(s, move |s| s.people.specimen(n, by.as_ref())).await?;
    let name = format!("attachment; filename=\"genesis-specimen-{n}.json\"");
    let head = [("content-type", "application/json"), ("content-disposition", name.as_str())];
    Ok((head, body).into_response())
}

#[derive(Deserialize)]
struct NoteBody {
    #[serde(default)]
    tick: Option<u64>,
    #[serde(default)]
    cell: Option<u64>,
    #[serde(default)]
    organism: Option<u64>,
    #[serde(default)]
    about_seq: Option<u64>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    signed: Option<String>,
}

async fn note(State(s): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Result<Response, Refusal> {
    let by = writer(&headers, "/api/notes", &body)?;
    added(s, by, move |s| {
        let (seen, body) = Sent::<NoteBody>::read(s, &body)?;
        if body.text.as_deref().is_none_or(|t| t.trim().is_empty()) {
            return Err(Refusal::parameter("text", "it is empty"));
        }
        let note = Note {
            tick: body.tick,
            cell: body.cell,
            organism: body.organism,
            about_seq: body.about_seq,
            words: written(None, &body.text, &body.signed)?,
        };
        Ok(s.people.note(&seen.here(), by, &note, &s.records))
    })
    .await
}

async fn log(
    State(s): State<Arc<App>>,
    headers: HeaderMap,
    Query(q): Query<Words>,
) -> Result<Json<Value>, Refusal> {
    let by = reader(&headers)?;
    let kinds = q.get("kind").map_or("", String::as_str).split(',');
    let ask = people::Pages {
        before: word(&q, "before", people::FROM_THE_NEWEST, 1, people::FROM_THE_NEWEST)?,
        limit: word(&q, "limit", 50, 1, 200)?,
        kinds: kinds.filter(|k| !k.is_empty()).map(String::from).collect(),
        world_key: q.get("world_key").cloned(),
    };
    let people = s.people.clone();
    let answer = s.pages.run_soon(move |_| Ok(people.log(&ask, by.as_ref()))).await.ok_or_else(too_many)?;
    from_the_log(&s, answer.flatten())
}

async fn entry(
    State(s): State<Arc<App>>,
    headers: HeaderMap,
    Path(seq): Path<String>,
) -> Result<Json<Value>, Refusal> {
    let (by, seq) = (reader(&headers)?, number("seq", &seq, 1, record::ID_MAX)?);
    logged(s, move |s| s.people.entry(seq, by.as_ref())).await.map(Json)
}

async fn check_log(State(s): State<Arc<App>>) -> Result<Json<Value>, Refusal> {
    let people = s.people.clone();
    // One pass at a time; whoever comes meanwhile waits for its answer.
    let answer = s.checks.run_soon(move |stop| Ok(people.check(stop))).await.ok_or_else(too_many)?;
    from_the_log(&s, answer.flatten())
}

fn from_the_log(s: &App, answer: record::Reply) -> Result<Json<Value>, Refusal> {
    match answer {
        Ok(answer) => answer.map(Json),
        Err(e) => {
            s.complain("the people log", &e);
            Err(Why::log_offline.into())
        }
    }
}

async fn mine(State(s): State<Arc<App>>, headers: HeaderMap) -> Result<Json<Value>, Refusal> {
    let by = author(&headers)?;
    logged(s, move |s| s.people.mine(&by)).await.map(Json)
}

async fn delete_words(State(s): State<Arc<App>>, headers: HeaderMap) -> Result<Json<Value>, Refusal> {
    let by = author(&headers)?;
    logged(s, move |s| s.people.delete_words(&by)).await.map(Json)
}

async fn waiting(State(s): State<Arc<App>>, Query(q): Query<Words>) -> Result<Json<Value>, Refusal> {
    let before = word(&q, "before", record::ID_MAX, 1, record::ID_MAX)?;
    let limit = word(&q, "limit", 50, 1, 200)?;
    logged(s, move |s| s.people.waiting(before, limit)).await.map(Json)
}

#[derive(Deserialize)]
struct DecideBody {
    seq: u64,
    action: String,
}

async fn decide(State(s): State<Arc<App>>, body: Bytes) -> Result<Json<Value>, Refusal> {
    let DecideBody { seq, action } = sent(&body)?;
    logged(s, move |s| s.people.decide(seq, &action)).await.map(Json)
}

// ------------------------------------------------------------------ the question

async fn question_of(
    State(s): State<Arc<App>>,
    Path(world): Path<String>,
    Query(q): Query<Words>,
) -> Result<impl IntoResponse, Refusal> {
    let w = asked(&s, &world, &q)?;
    let state = s.clone();
    let answer = tokio::task::spawn_blocking(move || {
        let records = &state.records;
        let own = match w.slot {
            Some(_) => records.reader(w.id, w.view.tick)?.tests(w.id, w.view.tick)?,
            None => vec![],
        };
        let runs = w.slot.as_deref().is_some_and(|slot| !slot.is_stopped());
        state.question.answer(w.id, &w.origin, w.view.tick, runs, &own)
    });
    match answer.await.map_err(anyhow::Error::from).flatten() {
        Ok(text) => Ok(([(header::CONTENT_TYPE, "application/json")], text)),
        Err(e) => {
            s.complain("the family record", &e);
            Err(Why::record_offline.into())
        }
    }
}

async fn swim_test(State(s): State<Arc<App>>, Path(id): Path<String>) -> Result<Json<Value>, Refusal> {
    let worlds: Vec<u32> = s.worlds.read().unwrap_or_else(|e| e.into_inner()).keys().copied().collect();
    let records = s.records.clone();
    let known = tokio::task::spawn_blocking(move || {
        let mut known = question::is_stored(&id);
        for w in worlds {
            known = known || records.reader(w, 0)?.tests(w, u64::MAX)?.iter().any(|t| t["id"] == id.as_str());
        }
        // No test so far kept its paths.
        Ok(Err(if known { Why::paths_not_stored } else { Why::no_such_test }.into()))
    });
    answered(&s, known.await.map_err(anyhow::Error::from).flatten())
}

/// The fields of `body` and the world they belong to, in one object.
fn in_world(world: u32, body: impl Serialize) -> HttpResult {
    let mut out = serde_json::to_value(body).map_err(bad)?;
    out["world"] = json!(world);
    Ok(Json(out))
}

#[derive(Deserialize)]
struct OrganismsQuery {
    cell: Option<usize>,
    offset: Option<usize>,
    limit: Option<usize>,
}

async fn organism_list(
    State(s): State<Arc<App>>,
    Path(id): Path<u32>,
    Query(q): Query<OrganismsQuery>,
) -> HttpResult {
    if q.cell.is_some_and(|c| c >= views::CELLS) {
        return Err(bad("unknown cell"));
    }
    let page = s.view(id)?.organisms(
        q.cell,
        q.offset.unwrap_or(0),
        q.limit.unwrap_or(views::PAGE_DEFAULT),
    );
    in_world(id, page)
}

async fn cell_counts(State(s): State<Arc<App>>, Path(id): Path<u32>) -> HttpResult {
    in_world(id, s.view(id)?.cell_counts())
}

/// Accepts a 64-bit value as a number or as decimal text. Browsers round numbers above 2^53.
fn number_or_text<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Value64 {
        Number(u64),
        Text(String),
    }
    match Value64::deserialize(d)? {
        Value64::Number(n) => Ok(n),
        Value64::Text(t) => t.parse().map_err(serde::de::Error::custom),
    }
}

#[derive(Deserialize)]
struct ConfocalArgs {
    world: Option<u32>,
    host_id: Option<u64>,
    #[serde(deserialize_with = "number_or_text")]
    probe_a: u64,
    #[serde(deserialize_with = "number_or_text")]
    probe_b: u64,
}

async fn microscopy_confocal(State(s): State<Arc<App>>, Json(q): Json<ConfocalArgs>) -> HttpResult {
    let wid = q.world.unwrap_or(0);
    let w = s.view(wid)?;
    let pkt = w.packet(
        Channel::Microscopy,
        wid,
        0,
        64,
        q.host_id,
        q.probe_a,
        q.probe_b,
        false,
    );
    let PacketBody::Microscopy(micro) = pkt.body else {
        return Err(bad("unexpected packet variant"));
    };
    let (fluor_a, fluor_b) = packet_probe_totals(&micro);
    Ok(Json(json!({
        "world": wid,
        "tick": w.tick,
        "host_id": micro.host_id,
        "probe_a": micro.probe_a,
        "probe_b": micro.probe_b,
        "fluorescence_a": fluor_a,
        "fluorescence_b": fluor_b,
        "voxel_count": micro.voxels.len(),
        "packet": micro
    })))
}

#[derive(Deserialize)]
struct ImaginationArgs {
    world: Option<u32>,
    organism_id: Option<u64>,
    action_plan: Vec<[f64; 4]>,
}

async fn lab_imagination(State(s): State<Arc<App>>, Json(q): Json<ImaginationArgs>) -> HttpResult {
    if q.action_plan.is_empty() || q.action_plan.len() > 32 {
        return Err(bad("action_plan length must be 1..=32"));
    }
    let wid = q.world.unwrap_or(0);
    let w = s.view(wid)?;
    let org = q
        .organism_id
        .and_then(|id| w.life.organisms.iter().find(|o| o.id == id))
        .or_else(|| w.life.organisms.first())
        .ok_or_else(|| bad("no organism available"))?;
    // Strictly read-only: clone brain into sandbox before imagination rollout.
    let brain_clone = org.brain.clone();
    let horizon = org.genome.plan_horizon.max(1).min(3);
    let (best_action, predicted_s_hat) = brain_clone.imagine_rollout(&q.action_plan, horizon);
    Ok(Json(json!({
        "world": wid,
        "tick": w.tick,
        "organism_id": org.id,
        "horizon": horizon,
        "sandboxed": true,
        "best_action": best_action,
        "predicted_s_hat": predicted_s_hat
    })))
}

#[derive(Deserialize)]
struct CausalQuery {
    world: Option<u32>,
    baseline: Option<u32>,
}

fn causal_snapshot(wid: u32, w: &World, life: &LifeMetrics) -> Value {
    json!({
        "world": wid,
        "tick": w.tick,
        "temperature_k": w.geo.temperature_k(),
        "sea_level_m": w.geo.sea_level_m(w.tick),
        "par": w.geo.par(w.tick),
        "uv_transmittance": w.geo.uv_transmittance(&w.ledger),
        "dust_tau": w.geo.dust_tau(w.tick),
        "sulfate_tau": w.geo.events.sulfate(w.tick),
        "ocean_omega": w.geo.ocean_omega(&w.ledger),
        "air_co2": w.ledger.amount(Pool::Air, Species::Co2),
        "air_o2": w.ledger.amount(Pool::Air, Species::O2),
        "air_ch4": w.ledger.amount(Pool::Air, Species::Ch4),
        "ocean_o2": w.ledger.amount(Pool::Ocean, Species::O2),
        "ocean_co2": w.ledger.amount(Pool::Ocean, Species::Co2),
        "ocean_np": w.ledger.amount(Pool::Ocean, Species::Np),
        "sediment_ir": w.ledger.amount(Pool::Sediment, Species::Ir),
        "life": life,
        "patho": patho_snapshot_json(w, false, true),
    })
}

async fn lab_causal(State(s): State<Arc<App>>, Query(q): Query<CausalQuery>) -> HttpResult {
    let wid = q.world.unwrap_or(0);
    let base_id = q.baseline.or_else(|| (wid > 0).then_some(0));
    let snapshot = |id: u32, v: Arc<View>| {
        tokio::task::block_in_place(|| causal_snapshot(id, &v, v.life_metrics()))
    };
    let mut out = snapshot(wid, s.view(wid)?);
    let base = base_id
        .filter(|bid| *bid != wid)
        .and_then(|bid| Some((bid, s.view(bid).ok()?)));
    if let Some((bid, bw)) = base {
        let base_snap = snapshot(bid, bw);
        let f = |v: &Value, k: &str| v[k].as_f64().unwrap_or(0.0);
        let i = |v: &Value, k: &str| v[k].as_i64().unwrap_or(0);
        let deltas = json!({
            "delta_temperature_k": f(&out, "temperature_k") - f(&base_snap, "temperature_k"),
            "delta_sea_level_m": f(&out, "sea_level_m") - f(&base_snap, "sea_level_m"),
            "delta_par": f(&out, "par") - f(&base_snap, "par"),
            "delta_dust_tau": f(&out, "dust_tau") - f(&base_snap, "dust_tau"),
            "delta_sulfate_tau": f(&out, "sulfate_tau") - f(&base_snap, "sulfate_tau"),
            "delta_ocean_omega": f(&out, "ocean_omega") - f(&base_snap, "ocean_omega"),
            "delta_air_co2": i(&out, "air_co2") - i(&base_snap, "air_co2"),
            "delta_air_o2": i(&out, "air_o2") - i(&base_snap, "air_o2"),
            "delta_sediment_ir": i(&out, "sediment_ir") - i(&base_snap, "sediment_ir"),
            "delta_biomass": i(&out["life"], "biomass") - i(&base_snap["life"], "biomass"),
            "delta_population": i(&out["life"], "population") - i(&base_snap["life"], "population"),
            "delta_npp": f(&out["life"], "npp_last_interval") - f(&base_snap["life"], "npp_last_interval"),
            "delta_clades": i(&out["life"], "isolated_clades") - i(&base_snap["life"], "isolated_clades")
        });
        if let Some(obj) = out.as_object_mut() {
            obj.insert("baseline_world".into(), json!(bid));
            obj.insert("baseline".into(), base_snap);
            obj.insert("deltas".into(), deltas);
        }
    }
    Ok(Json(out))
}

/// State at one committed tick: replayed from history, or the paused QA world.
enum Past {
    Replayed(Box<World>),
    Qa(Arc<QaWorld>),
}

impl std::ops::Deref for Past {
    type Target = World;
    fn deref(&self) -> &World {
        match self {
            Self::Replayed(w) => w,
            Self::Qa(q) => &q.view,
        }
    }
}

/// Evaluates `f` on the state at one committed tick. A replayed world never leaves the thread that
/// holds the turn, so there is only one in memory, however many requests come and go.
async fn at_tick<T: Send + 'static>(
    s: Arc<App>,
    id: u32,
    tick: u64,
    f: impl FnOnce(&Past) -> Result<T> + Send + 'static,
) -> Result<T, HttpError> {
    if id == QA_WORLD {
        let qa = Past::Qa(s.qa_at(tick)?);
        return tokio::task::spawn_blocking(move || f(&qa))
            .await
            .map_err(bad)?
            .map_err(bad);
    }
    // An impossible tick is refused here, not after the replays ahead of it.
    s.query(move |h| {
        ensure!(tick <= h.head(id)?, "tick is beyond committed history");
        // Only where copies were thinned out can there be more ticks between two of them.
        let copy = h.copy_before(id, tick)?;
        ensure!(
            tick - copy <= SNAPSHOT_TICKS,
            "the copy before tick {tick} is that of tick {copy}, which is too far away"
        );
        Ok(())
    })
    .await?;
    let db = s.db.clone();
    s.replays
        .run(move |stop| {
            let w = History::reader(&db)?.restore_unless(id, tick, stop)?;
            f(&Past::Replayed(Box::new(w)))
        })
        .await
        .map_err(bad)
}

/// A tick without a stored trace is the one its world was created at, which has a snapshot.
async fn or_snapshot(
    s: Arc<App>,
    id: u32,
    tick: u64,
    stored: Option<Trace>,
) -> Result<Trace, HttpError> {
    match stored {
        Some(t) => Ok(t),
        None => at_tick(s, id, tick, |w| Ok(Trace::observe(w))).await,
    }
}

#[derive(Deserialize)]
struct Sub {
    world: Option<u32>,
    channel: Option<u8>,
    start: Option<usize>,
    count: Option<usize>,
    format: Option<String>,
    organism: Option<u64>,
    probe_a: Option<u64>,
    probe_b: Option<u64>,
    /// Macro frames only: list organisms around this cell; `start` then counts from there.
    aoi_cell: Option<u16>,
}

/// Most bits per second one socket may carry, from Gate 3 (`orbital_bps_max`, `macro_bps_max`).
/// Whole structured frames every 200 ms would exceed both on a mature world.
fn stream_limit(ch: Channel) -> Option<f64> {
    match ch {
        Channel::Orbital => Some(256_000.0),
        Channel::Macro => Some(2_000_000.0),
        _ => None,
    }
}

/// How long a sent frame of `bytes` uses up the limit of its channel.
fn frame_time(ch: Channel, bytes: usize) -> Duration {
    stream_limit(ch).map_or(Duration::ZERO, |bps| {
        Duration::from_secs_f64((bytes + 10) as f64 * 8.0 / bps)
    })
}

async fn ws(
    State(s): State<Arc<App>>,
    Query(q): Query<Sub>,
    upgrade: WebSocketUpgrade,
) -> Result<Response, (StatusCode, String)> {
    let id = q.world.unwrap_or(0);
    let ch = Channel::try_from(q.channel.unwrap_or(1)).map_err(bad)?;
    let use_gns3 = matches!(q.format.as_deref(), Some("gns3") | Some("v2"));
    s.view(id)?;
    let start = q.start.unwrap_or(0);
    let aoi = q.aoi_cell.map(usize::from);
    if aoi.is_some() && !(use_gns3 && matches!(ch, Channel::Macro)) {
        return Err(bad("aoi_cell needs channel=2 and format=gns3"));
    }
    if aoi.is_some_and(|c| c >= views::CELLS) {
        return Err(bad("unknown cell"));
    }
    let count = q.count.unwrap_or(32).min(if use_gns3 { 2562 } else { 256 });
    // A quarter of the frame shows the cells before the one asked for.
    let lead = count.min(protocol::wire::MAX_MACRO_ORGS) / 4;
    let organism = q.organism;
    let probe_a = q.probe_a.unwrap_or(protocol::DEFAULT_SURFACE_TAGS[0]);
    let probe_b = q.probe_b.unwrap_or(protocol::DEFAULT_SURFACE_TAGS[1]);
    Ok(upgrade
        .on_upgrade(move |mut socket| async move {
            let mut interval = tokio::time::interval(Duration::from_millis(200));
            let mut previous = None;
            let mut meta_epoch = None;
            let mut free_at = Instant::now();
            loop {
                tokio::select! {
                    incoming = socket.recv() => match incoming {
                        None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
                        _ => continue,
                    },
                    _ = interval.tick() => {
                        let now = Instant::now();
                        if now < free_at {
                            continue;
                        }
                        let frame = {
                            let Ok(w) = s.view(id) else { break };
                            if previous == Some((w.epoch, w.tick)) {
                                continue;
                            }
                            previous = Some((w.epoch, w.tick));
                            if use_gns3 {
                                let include_meta = meta_epoch != Some(w.epoch);
                                meta_epoch = Some(w.epoch);
                                let first: usize = aoi
                                    .map_or(0, |c| w.first_in_cell(c).saturating_sub(lead))
                                    .saturating_add(start);
                                w.packet(ch, id, first, count, organism, probe_a, probe_b, include_meta).encode()
                            } else {
                                Frame {
                                    channel: ch,
                                    world: id,
                                    tick: w.tick,
                                    samples: w.samples(ch, start, count),
                                }
                                .encode()
                            }
                        };
                        match frame {
                            Ok(b) => {
                                free_at = now + frame_time(ch, b.len());
                                if socket.send(Message::Binary(b.into())).await.is_err() {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        })
        .into_response())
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
    Viral,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateWorldArgs {
    name: String,
    seed: u64,
    frame: Option<SimilarityFrame>,
    clocks: Option<TimeScales>,
    physics: Option<CustomPhysics>,
    founder_genome: Option<Genome>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeArgs {
    world: u32,
    cell: usize,
    kind: PhysicalProbeKind,
    magnitude: f64,
}

async fn fork(State(s): State<Arc<App>>, Json(args): Json<ForkArgs>) -> HttpResult {
    let (reply, rx) = tokio::sync::oneshot::channel();
    s.requests
        .try_send(AdminCommand::Fork { args, reply })
        .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
    let id = rx.await.map_err(bad)?.map_err(bad)?;
    Ok(Json(json!({"world": id})))
}

async fn create_custom_world(
    State(s): State<Arc<App>>,
    Json(args): Json<CreateWorldArgs>,
) -> HttpResult {
    let (reply, rx) = tokio::sync::oneshot::channel();
    s.requests
        .try_send(AdminCommand::CreateWorld { args, reply })
        .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
    let id = rx.await.map_err(bad)?.map_err(bad)?;
    Ok(Json(json!({"world": id})))
}

async fn field_probe(State(s): State<Arc<App>>, Json(args): Json<ProbeArgs>) -> HttpResult {
    {
        let mut last = s.last_probe.lock().map_err(bad)?;
        if last.elapsed() < Duration::from_millis(200) {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                "field probe cooldown active (200ms)".into(),
            ));
        }
        *last = Instant::now();
    }
    let (reply, rx) = tokio::sync::oneshot::channel();
    s.requests
        .try_send(AdminCommand::Probe { args, reply })
        .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
    let out = rx.await.map_err(bad)?.map_err(bad)?;
    Ok(Json(out))
}

fn validate_world_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-'),
        "invalid world name"
    );
    Ok(())
}

fn create_fork(db: &mut History, args: ForkArgs, stop: &Stop) -> Result<(u32, World)> {
    validate_world_name(&args.name)?;
    let ids = db.ids()?;
    ensure!(ids.len() < 4, "custom world limit reached");
    let id = ids.iter().map(|r| r.0).max().unwrap_or(0) + 1;
    let mut w = db.restore_unless(args.world, args.tick, stop)?;
    match args.scenario {
        Scenario::Identical => (),
        Scenario::Impact => w.geo.trigger_impact(w.tick + 1),
        Scenario::Lip => w.geo.trigger_lip(w.tick + 1),
        Scenario::LowLuminosity => w.geo.solar_factor *= 0.75,
        Scenario::Salted => {
            let seed = protocol::draw(w.seed, w.tick, id.into(), 0);
            w.seed = seed;
            w.geo.seed = seed;
            w.life.seed = seed;
        }
        Scenario::Viral => {
            w.patho.set_immune_enabled(true);
            w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
        }
    }
    ensure!(
        bincode::serialized_size(&w)? <= 384_000_000,
        "custom state exceeds checkpoint budget"
    );
    db.create(id, &args.name, &w)?;
    Ok((id, w))
}

fn create_world_cmd(db: &mut History, args: CreateWorldArgs) -> Result<(u32, World)> {
    validate_world_name(&args.name)?;
    let ids = db.ids()?;
    ensure!(ids.len() < 4, "custom world limit reached");
    let id = ids.iter().map(|r| r.0).max().unwrap_or(0) + 1;
    let frame = args.frame.unwrap_or_default();
    let clocks = args.clocks.unwrap_or_default();
    let physics = args.physics.unwrap_or_default();
    let w = World::new_custom_with_physics(args.seed, frame, clocks, physics, args.founder_genome)
        .map_err(anyhow::Error::msg)?;
    ensure!(
        bincode::serialized_size(&w)? <= 384_000_000,
        "custom state exceeds checkpoint budget"
    );
    db.create(id, &args.name, &w)?;
    Ok((id, w))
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
    if !q.rate.is_finite() || !(0.05..=1.0).contains(&q.rate) {
        return Err(bad("playback rate outside 0.05 to 1"));
    }
    if q.world == QA_WORLD {
        return Err(bad("the QA world has no history to play back"));
    }
    let stored = s.query(move |h| h.stored_trace(q.world, q.from)).await?;
    or_snapshot(s.clone(), q.world, q.from, stored).await?;
    let ticks_s = if s.rate == 0 { 512 } else { s.rate };
    Ok(upgrade
        .on_upgrade(move |mut socket| async move {
            let mut interval = tokio::time::interval(Duration::from_millis(50));
            let origin = Instant::now();
            let mut last = None;
            loop {
                tokio::select! {
                    incoming = socket.recv() => match incoming {
                        None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
                        _ => continue,
                    },
                    _ = interval.tick() => {
                        let position = q.from as f64 + origin.elapsed().as_secs_f64() * ticks_s as f64 * q.rate;
                        let tick = position.floor() as u64;
                        if last == Some(tick) {
                            continue;
                        }
                        let res = s.query(move |h| {
                            let head = h.head(q.world)?;
                            let t = tick.min(head);
                            let next = t.saturating_add(1).min(head);
                            Ok((
                                (t, h.stored_trace(q.world, t)?),
                                (next, h.stored_trace(q.world, next)?),
                                head,
                            ))
                        })
                        .await;
                        let Ok(((t, a), (next, b), head)) = res else { break };
                        let Ok(a) = or_snapshot(s.clone(), q.world, t, a).await else { break };
                        let Ok(b) = or_snapshot(s.clone(), q.world, next, b).await else { break };
                        if last == Some(a.tick) {
                            continue;
                        }
                        last = Some(a.tick);
                        let f = position.fract();
                        let lerp = |x: f64, y: f64| x + (y - x) * f;
                        let mut poses = Vec::with_capacity(usize::from(a.pose_count));
                        for pa in a.poses.iter().take(usize::from(a.pose_count)) {
                            let pb = b
                                .poses
                                .iter()
                                .take(usize::from(b.pose_count))
                                .find(|p| p.id == pa.id && p.cell == pa.cell);
                            let (px, py, pz, heading) = if let Some(pb) = pb {
                                let mut dh = f64::from(pb.heading) - f64::from(pa.heading);
                                while dh > std::f64::consts::PI {
                                    dh -= std::f64::consts::TAU;
                                }
                                while dh < -std::f64::consts::PI {
                                    dh += std::f64::consts::TAU;
                                }
                                (
                                    lerp(f64::from(pa.pos[0]), f64::from(pb.pos[0])),
                                    lerp(f64::from(pa.pos[1]), f64::from(pb.pos[1])),
                                    lerp(f64::from(pa.pos[2]), f64::from(pb.pos[2])),
                                    (f64::from(pa.heading) + dh * f).rem_euclid(std::f64::consts::TAU),
                                )
                            } else {
                                (
                                    f64::from(pa.pos[0]),
                                    f64::from(pa.pos[1]),
                                    f64::from(pa.pos[2]),
                                    f64::from(pa.heading),
                                )
                            };
                            poses.push(json!({
                                "id": pa.id,
                                "cell": pa.cell,
                                "nodes": pa.nodes,
                                "pos": [px, py, pz],
                                "heading_rad": heading
                            }));
                        }
                        let data = json!({
                            "tick": a.tick,
                            "live_tick": head,
                            "rate": q.rate,
                            "par": lerp(a.par, b.par),
                            "temperature_k": lerp(a.temperature_k, b.temperature_k),
                            "sea_level_m": lerp(a.sea_level_m, b.sea_level_m),
                            "poses": poses
                        });
                        if socket.send(Message::Text(data.to_string().into())).await.is_err() {
                            break;
                        }
                    }
                }
            }
        })
        .into_response())
}

#[derive(Deserialize)]
struct AssayQuery {
    world: u32,
    ancestor_tick: u64,
    present_tick: u64,
    steps: u64,
    ancestor_id: Option<u64>,
    present_id: Option<u64>,
}

async fn ancestry(State(s): State<Arc<App>>, Query(q): Query<AssayQuery>) -> HttpResult {
    if q.ancestor_tick > q.present_tick
        || q.present_tick - q.ancestor_tick > 524_288
        || !(1..=60_000).contains(&q.steps)
    {
        return Err(bad("assay tick range outside lab budget"));
    }
    let db = s.db.clone();
    let assay = s.assays.run(move |stop| {
        let h = History::reader(&db)?;
        let old = h.restore_unless(q.world, q.ancestor_tick, stop)?;
        let current = h.restore_unless(q.world, q.present_tick, stop)?;
        let ids = (q.ancestor_id, q.present_id);
        world_server::ancestry::assay_selected(&old, &current, q.steps, ids.0, ids.1, stop)
    });
    assay.await.map_err(bad).map(Json)
}

#[cfg(windows)]
fn rss() -> u64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            ppsmemcounters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut pmc = std::mem::MaybeUninit::<ProcessMemoryCounters>::zeroed();
    let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    unsafe {
        (*pmc.as_mut_ptr()).cb = cb;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), pmc.as_mut_ptr(), cb) != 0 {
            return pmc.assume_init().working_set_size as u64;
        }
    }
    0
}

#[cfg(not(windows))]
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

/// Pre-fault Rayon worker stacks, Drainage/Cryo async job arenas, world step scratch buffers,
/// and zstd/bincode compressor arenas BEFORE HTTP readiness so RSS stays flat across long soaks.
fn prewarm_runtime(sample_world: &World) {
    let z = vec![-1000i32; sim_geo::mesh::CELLS];
    let rain = vec![100i64; sim_geo::mesh::CELLS];
    rayon::broadcast(|_| {
        let d = sim_geo::hydrology::Drainage::route(&z, 0);
        let _ = d.accumulate(&rain);
    });
    // Warm rayon::spawn path (used by L3/L4/L5 async jobs at tick % STRIDE == 0) + a live step.
    let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
    rayon::spawn(move || {
        let d = sim_geo::hydrology::Drainage::route(&vec![-1000i32; sim_geo::mesh::CELLS], 0);
        let _ = d.accumulate(&vec![100i64; sim_geo::mesh::CELLS]);
        let _ = tx.send(());
    });
    let _ = rx.recv();
    let mut warm = sample_world.clone();
    let _ = warm.step();
    let _ = pack(&warm);
}

/// A world owned by the simulation thread, and the slot where its copies are published.
struct Live {
    id: u32,
    world: World,
    slot: Arc<Slot>,
    stopped: bool,
}

/// Advances a world by `n` ticks. A panic inside a tick is reported like any other tick failure.
fn step_batch(
    id: u32,
    w: &mut World,
    n: u64,
    panic_at: Option<u64>,
    followed: &mut [Followed],
) -> Option<(Vec<Trace>, Rows)> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut batch = Vec::with_capacity(n as usize);
        let mut rows = Rows::after(w);
        for _ in 0..n {
            if id == 1 && panic_at == Some(w.tick + 1) {
                panic!("requested quarantine fixture")
            }
            w.step().ok()?;
            batch.push(Trace::observe(w));
            rows.observe(w);
            followed.iter_mut().filter(|f| f.world() == id).for_each(|f| f.observe(w));
        }
        Some((batch, rows))
    }))
    .ok()
    .flatten()
}

fn admin(
    command: AdminCommand,
    s: &App,
    db: &mut History,
    recorder: &Recorder,
    worlds: &mut Vec<Live>,
    stop: &Stop,
) {
    let mut add = |db: &History, name: &str, virus: bool, made: Result<(u32, World)>| -> Result<u32, String> {
        let (id, mut world) = made.map_err(|e| e.to_string())?;
        recorder
            .take_up(id, world.seed, Rows::from(&world), db, SystemTime::now(), virus)
            .map_err(|e| e.to_string())?;
        let slot = Arc::new(Slot::new(&mut world, name));
        slot.stored(world.tick);
        s.worlds
            .write()
            .map_err(|_| "world registry".to_string())?
            .insert(id, slot.clone());
        worlds.push(Live {
            id,
            world,
            slot,
            stopped: false,
        });
        Ok(id)
    };
    match command {
        AdminCommand::Fork { args, reply } => {
            let (name, virus) = (args.name.clone(), matches!(args.scenario, Scenario::Viral));
            let made = create_fork(db, args, stop);
            let _ = reply.send(add(db, &name, virus, made));
        }
        AdminCommand::CreateWorld { args, reply } => {
            let name = args.name.clone();
            let made = create_world_cmd(db, args);
            let _ = reply.send(add(db, &name, false, made));
        }
        AdminCommand::Probe { args, reply } => {
            let result = (|| -> Result<Value> {
                let live = worlds
                    .iter_mut()
                    .find(|l| l.id == args.world)
                    .ok_or_else(|| anyhow!("unknown world"))?;
                let change = Change {
                    tick: live.world.tick,
                    kind: args.kind,
                    cell: args.cell,
                    magnitude: args.magnitude,
                };
                if let Err(e) = db.change(live.id, &mut live.world, change) {
                    if live.world.faulted {
                        live.world = db.restore(live.id, live.world.tick)?;
                    }
                    return Err(e);
                }
                live.slot.publish(&mut live.world);
                Ok(json!({
                    "world": args.world,
                    "tick": live.world.tick,
                    "cell": args.cell,
                    "kind": args.kind,
                    "applied": true
                }))
            })();
            let _ = reply.send(result.map_err(|e| e.to_string()));
        }
    }
}

/// Ticks of the next batch, when the last ones took `per_tick` each and `commits` to store.
fn batch_ticks(per_tick: Duration, commits: Duration, rate: u64) -> u64 {
    let round = ROUND_TIME.max(commits * COMMIT_SPACING).as_nanos();
    let by_speed = round / per_tick.as_nanos().max(1);
    let by_rate = match rate {
        0 => u128::from(BATCH_TICKS),
        r => round * u128::from(r) / 1_000_000_000,
    };
    by_speed.min(by_rate).clamp(1, BATCH_TICKS.into()) as u64
}

/// The only thread that steps worlds and writes history. Readers never lock a world: they see the
/// copies published here, always after the batch that ends at that tick was committed.
fn pump(
    a: Args,
    s: Arc<App>,
    halt: Arc<AtomicBool>,
    mut worlds: Vec<Live>,
    requests: mpsc::Receiver<AdminCommand>,
    mut db: History,
    recorder: &Recorder,
) -> Result<()> {
    let mut last_mem = Instant::now();
    let mut deadline = Instant::now();
    let mut batch = 1;
    let mut followed = vec![];
    // 90% of configured MiB budget (1 MiB = 1,048,576 bytes -> 0.9 * 1,048,576 = 943,718).
    let watchdog_bytes = a.mem_budget.saturating_mul(943_718);

    loop {
        if halt.load(Ordering::Acquire) {
            break;
        }
        while let Ok(command) = requests.try_recv() {
            admin(command, &s, &mut db, recorder, &mut worlds, &Stop::on(&halt));
        }
        s.people.watched.take(&mut followed, |id| {
            worlds.iter().find(|l| l.id == id && !l.stopped).map(|l| &l.world)
        });
        let mut advanced = 0;
        let round = Instant::now();
        let mut commits = Duration::ZERO;
        let count = worlds.len() as u32;
        for live in worlds.iter_mut().filter(|l| !l.stopped) {
            let (id, w) = (live.id, &mut live.world);
            // Whatever its size, a batch ends at the next multiple of 64, so that snapshots and
            // globe frames are stored at the same ticks on every machine.
            let n = batch
                .min(BATCH_TICKS - w.tick % BATCH_TICKS)
                .min(a.until_tick.unwrap_or(u64::MAX).saturating_sub(w.tick));
            if n == 0 {
                continue;
            }
            let Some((traces, rows)) = step_batch(id, w, n, a.panic_custom_at, &mut followed) else {
                ensure!(id > 0, "canonical tick failure at {}", w.tick);
                db.quarantine(id, "custom tick failure")?;
                *w = db.restore(id, db.head(id)?)?;
                live.stopped = true;
                live.slot.stop();
                live.slot.publish(w);
                followed.retain(|f: &Followed| {
                    let ends = f.world() == id;
                    if ends {
                        f.end();
                    }
                    !ends
                });
                continue;
            };
            let checkpoint = w.tick % SNAPSHOT_TICKS == 0;
            let start = Instant::now();
            db.commit(id, w, &traces, checkpoint)?;
            if !checkpoint {
                commits += start.elapsed();
            }
            recorder.rows(id, rows);
            if checkpoint {
                recorder.bodies(id, Bodies::of(w));
                live.slot.stored(w.tick);
            }
            {
                let mut rings = s.ring.lock().map_err(|_| anyhow!("ring mutex"))?;
                let ring = rings
                    .entry(id)
                    .or_insert_with(|| VecDeque::with_capacity(4096));
                for f in traces {
                    if ring.len() >= 4096 {
                        ring.pop_front();
                    }
                    ring.push_back(f);
                }
            }
            // Handed over before the picture, so that whoever sees a tick can ask about it.
            followed.retain_mut(|f| f.world() != id || f.hand_over(w.tick));
            if live.slot.due(count) {
                live.slot.publish(w);
            }
            advanced = advanced.max(n);
        }
        if advanced == 0 {
            break;
        }
        batch = batch_ticks(round.elapsed() / advanced as u32, commits, a.ticks_per_second);
        if last_mem.elapsed() >= Duration::from_secs(1) {
            let mut current_rss = rss();
            if current_rss > watchdog_bytes {
                // Freed memory is kept until here: the next published copy of a world needs it again.
                jobs::release_memory();
                current_rss = rss();
            }
            ensure!(
                current_rss <= watchdog_bytes,
                "RSS exceeds 90% watchdog at {} bytes (limit {} bytes)",
                current_rss,
                watchdog_bytes
            );
            last_mem = Instant::now();
        }
        if a.ticks_per_second > 0 {
            deadline += Duration::from_secs_f64(advanced as f64 / a.ticks_per_second as f64);
            if let Some(d) = deadline.checked_duration_since(Instant::now()) {
                std::thread::sleep(d);
            }
        }
    }
    db.flush()?;
    Ok(())
}

/// Keeps a second server away from the same database: two would write two futures into it. The
/// system gives the lock back when this process ends, however it ends. The file itself stays.
fn lock_database(db: &std::path::Path) -> Result<()> {
    let real = db.canonicalize().unwrap_or_else(|_| db.into());
    let mut name = real.file_name().context("--db names no file")?.to_os_string();
    name.push(".server.lock");
    let path = real.with_file_name(name);
    let file = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| path.display().to_string())?;
    match file.try_lock() {
        Ok(()) => {
            std::mem::forget(file);
            Ok(())
        }
        Err(fs::TryLockError::WouldBlock) => Err(anyhow!(
            "{} is in use by another world-server. Stop that one first, or give this one another --db",
            db.display()
        )),
        Err(fs::TryLockError::Error(e)) => Err(e).with_context(|| path.display().to_string()),
    }
}

/// When a database was made. Its own times are all there is to tell it for one from before the
/// record.
fn made(db: &std::path::Path) -> SystemTime {
    let times = fs::metadata(db).and_then(|m| m.created().or_else(|_| m.modified()));
    times.unwrap_or_else(|_| SystemTime::now())
}

/// Ends on Ctrl-C and on the signal by which service managers and containers stop a process.
async fn told_to_stop() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => (),
                _ = term.recv() => ()
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// World 0 of a new database.
fn first_world(a: &Args) -> Result<World> {
    let Some(p) = &a.bootstrap else {
        return World::new(CANONICAL_SEED).map_err(anyhow::Error::msg);
    };
    fs::read(p)
        .map_err(anyhow::Error::from)
        .and_then(|b| unpack(&b))
        .with_context(|| format!("--bootstrap {}", p.display()))
}

fn main() -> Result<()> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 2);
        libc::mallopt(libc::M_MMAP_THRESHOLD, 131_072);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        // Everything that answers readers runs there. The worlds have threads of their own.
        .on_thread_start(jobs::give_way)
        .build()?;
    let result = runtime.block_on(run());
    // Dropping the runtime would wait for background work however long it takes.
    runtime.shutdown_timeout(END_TIME);
    result
}

async fn run() -> Result<()> {
    let a = Args::parse();
    let (max_forks, max_mem_mb) = match a.scale_tier.as_str() {
        "standard" => (3u32, 3500u64),
        "high" => (12u32, 32768u64),
        other => {
            return Err(anyhow!(
                "invalid --scale-tier '{}': expected 'standard' or 'high'",
                other
            ))
        }
    };
    ensure!(
        a.forks <= max_forks && a.mem_budget > 0 && a.mem_budget <= max_mem_mb,
        "invalid memory/fork configuration for scale_tier={}",
        a.scale_tier
    );
    if a.scale_tier == "high" {
        eprintln!(
            "[world-server] experimental --scale-tier high active (max_forks={}, mem_budget={} MB)",
            max_forks, a.mem_budget
        );
    }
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
            json!({
                "model_years": a.model_years,
                "geological_years": w.geo.geological_years,
                "orbital_years": w.geo.orbital_years,
                "ledger": w.ledger.totals().map(|n| n.to_string()),
                "temperature_k": w.geo.temperature_k()
            })
        );
        return Ok(());
    }
    let web = a.static_dir.as_deref().map(StaticDir::new).transpose()?;
    if let Some(p) = a.db.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    lock_database(&a.db)?;
    // Loaded before the database exists, so that a bad checkpoint does not leave an empty file.
    let first = if a.db.exists() {
        None
    } else {
        Some(first_world(&a)?)
    };
    let mut db = History::open(&a.db)?;
    let fresh = db.ids()?.is_empty();
    if fresh {
        let w = first.map_or_else(|| first_world(&a), Ok)?;
        db.create(0, "canonical", &w)?;
    } else if a.bootstrap.is_some() {
        eprintln!(
            "[world-server] resuming {} at tick {}; --bootstrap is only read for a new database",
            a.db.display(),
            db.head(0)?
        );
    }
    // Restored only for copies: a grown world takes minutes to step from its last full copy to its head.
    let mut original = None;
    let mut new_virus = false;
    for id in 1..=a.forks {
        if db.ids()?.iter().any(|r| r.0 == id) {
            continue;
        }
        if original.is_none() {
            original = Some(db.restore(0, db.head(0)?)?);
        }
        let mut w = original.clone().context("no world 0")?;
        let name = match id {
            1 => {
                w.clocks.geo_accel = 200_000;
                w.geo.geo_accel = 200_000;
                w.geo.trigger_impact(w.tick + 1);
                "impact-custom"
            }
            2 => {
                w.patho.set_immune_enabled(true);
                w.seed_viral_strains(2).map_err(anyhow::Error::msg)?;
                new_virus = true;
                "molecular-viral-fork"
            }
            _ => "twin",
        };
        db.create(id, name, &w)?;
    }
    let halt = Arc::new(AtomicBool::new(false));
    let made = if fresh { SystemTime::now() } else { made(&a.db) };
    let (recorder, records) = Recorder::start(&a.db, &db, fresh, a.thin_copies, &halt);
    let mut worlds = vec![];
    let mut slots = BTreeMap::new();
    let mut rings = BTreeMap::new();
    for (id, name, _, error) in db.ids()? {
        let head = db.resume(id)?;
        let mut rows = None;
        let mut world = db.restore_seen(id, head, &Stop::default(), &mut |w| Rows::see(&mut rows, w))?;
        let rows = rows.unwrap_or_else(|| Rows::from(&world));
        recorder.take_up(id, world.seed, rows, &db, made, new_virus && id == 2)?;
        let slot = Arc::new(Slot::new(&mut world, &name));
        db.copies(id)?.into_iter().for_each(|t| slot.stored(t));
        if error.is_some() {
            slot.stop();
        }
        slots.insert(id, slot.clone());
        rings.insert(id, VecDeque::with_capacity(4096));
        worlds.push(Live {
            id,
            world,
            slot,
            stopped: error.is_some(),
        });
    }

    recorder.mend();

    // Pre-warm worker pool, priority-flood scratch memory, and compressor arenas before HTTP ready.
    let main = &worlds.first().context("the database has no world")?.world;
    prewarm_runtime(main);

    let (requests, incoming) = mpsc::sync_channel(8);
    let owner_key = std::env::var(access::OWNER_ENV).ok();
    let about = about::about(main)?.to_string().into();
    let prepared = about::prepared(&a.checkpoints).unwrap_or_else(|e| {
        eprintln!("[world-server] the list of prepared worlds cannot be read: {e:#}");
        vec![]
    });
    let people = Arc::new(People::open(&a.people.clone().unwrap_or_else(|| people::path_of(&a.db))));
    let (kept, copies, stop) = (people.clone(), records.clone(), Stop::on(&halt));
    let caretaker = std::thread::spawn(move || {
        jobs::give_way();
        kept.tend(&copies, &stop);
    });
    let state = Arc::new(App {
        requests,
        rate: a.ticks_per_second,
        scale_tier: a.scale_tier.clone(),
        db: a.db.clone(),
        dir: a.checkpoints.clone(),
        worlds: RwLock::new(slots),
        qa: RwLock::new(None),
        activations: Gate::new(&halt),
        replays: Gate::new(&halt),
        assays: Gate::new(&halt),
        downloads: Gate::new(&halt),
        ring: Mutex::new(rings),
        last_probe: Mutex::new(Instant::now() - Duration::from_secs(1)),
        access: Access::new(owner_key.as_deref(), a.bind.ip()),
        owner_changes: Semaphore::new(OPEN_CHANGES),
        open_changes: Semaphore::new(OPEN_CHANGES),
        log_changes: Semaphore::new(OPEN_CHANGES),
        opened: Mutex::new(None),
        records,
        visits: Gate::of_readers(&halt, 1),
        checks: Gate::of_readers(&halt, 1),
        pages: Gate::of_readers(&halt, 2),
        question: question::Kept::default(),
        about,
        prepared,
        people: people.clone(),
        told: Mutex::default(),
    });
    let (ended, rx) = tokio::sync::oneshot::channel();
    let for_the_owner = Router::new()
        .route("/api/forks", post(fork))
        .route("/api/worlds", post(create_custom_world))
        .route("/api/probe", post(field_probe))
        .route("/api/owner/waiting", get(waiting))
        .route("/api/owner/words", post(decide))
        .route_layer(from_fn_with_state(state.clone(), guard_owner));
    let for_everybody = Router::new()
        .route("/api/qa/activate/{name}", post(activate_qa))
        .route_layer(from_fn_with_state(state.clone(), guard_open));
    let for_the_log = Router::new()
        .route("/api/looks", post(look))
        .route("/api/watches", post(open_watch))
        .route("/api/watch/{seq}/answer", post(answer_watch))
        .route("/api/notes", post(note))
        .route("/api/mine/delete_words", post(delete_words))
        .route("/api/specimens", post(keep))
        .route_layer(from_fn_with_state(state.clone(), guard_log));
    let mut app = Router::new()
        .route("/api/health", get(health))
        .route("/api/qa/checkpoints", get(catalog))
        .route("/api/qa/checkpoints/{name}", get(checkpoint))
        .route("/api/history/{world}/{tick}", get(inspect))
        .route("/api/globe/{world}/{tick}", get(globe))
        .route("/api/site/{world}/{tick}/{cell}", get(site))
        .route("/api/drill/{world}/{tick}/{cell}", get(drill_core))
        .route("/api/phylogeny/{world}", get(phylogeny))
        .route("/api/organism/{world}/{id}", get(organism_detail))
        .route("/api/organisms/{world}", get(organism_list))
        .route("/api/cells/{world}", get(cell_counts))
        .route("/api/slowmo/{world}/{tick}", get(point))
        .route("/api/timeline/{world}/{tick}", get(time_lapse))
        .route("/api/line/{world}/{id}", get(line))
        .route("/api/fate/{world}/{id}", get(fate))
        .route("/api/portrait/{world}/{tick}/{id}", get(portrait))
        .route("/api/status/{world}", get(status))
        .route("/api/about", get(about_all))
        .route("/api/series/{world}", get(series))
        .route("/api/since/{world}", get(since))
        .route("/api/shares/{world}", get(shares))
        .route("/api/prepared", get(prepared_worlds))
        .route("/api/looks/{world}", get(looks))
        .route("/api/looks/{world}/{cell}", get(place_looks))
        .route("/api/watches/{world}", get(watches))
        .route("/api/specimens", get(specimens))
        .route("/api/specimen/{number}", get(specimen))
        .route("/api/log", get(log))
        .route("/api/log/check", get(check_log))
        .route("/api/entry/{seq}", get(entry))
        .route("/api/mine", get(mine))
        .route("/api/question/{world}", get(question_of))
        .route("/api/test/{id}", get(swim_test))
        .route("/api/microscopy/confocal", post(microscopy_confocal))
        .route("/api/lab/ancestry", get(ancestry))
        .route("/api/lab/imagination", post(lab_imagination))
        .route("/api/lab/causal", get(lab_causal))
        .route("/ws/replay", get(replay))
        .route("/ws", get(ws))
        .route("/api/{*rest}", any(unknown_address))
        .merge(for_the_owner)
        .merge(for_everybody)
        .merge(for_the_log)
        .with_state(state.clone());
    if let Some(web) = web {
        app = app.fallback_service(get(static_file).with_state(Arc::new(web)));
    }
    let listener = tokio::net::TcpListener::bind(a.bind).await?;
    println!("Listening on {}", listener.local_addr()?);
    let stop = halt.clone();
    let worker = std::thread::spawn(move || {
        let result = pump(a, state, stop, worlds, incoming, db, &recorder);
        if let Err(e) = &result {
            eprintln!("[world-server] simulation stopped: {e:#}");
        }
        recorder.finish(CLOSE_TIME);
        let _ = ended.send(());
        result
    });
    let (closing, closed) = tokio::sync::oneshot::channel();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        tokio::select! {
            _ = told_to_stop() => (),
            _ = rx => ()
        }
        halt.store(true, Ordering::Release);
        let _ = closing.send(());
    });
    tokio::select! {
        r = server => r?,
        _ = async {
            let _ = closed.await;
            tokio::time::sleep(CLOSE_TIME).await;
        } => ()
    }
    let result = worker.join();
    let end = Instant::now() + END_TIME;
    while !caretaker.is_finished() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(20));
    }
    // After the worlds, which take the longest: people may write until then.
    people.close();
    result.map_err(|_| anyhow!("simulation thread panicked"))??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_follow_the_tick_time_and_the_rate_limit() {
        let ms = Duration::from_millis;
        let none = Duration::ZERO;
        assert_eq!(batch_ticks(ms(400), none, 512), 1);
        assert_eq!(batch_ticks(ms(20), none, 512), 6);
        assert_eq!(batch_ticks(none, none, 0), BATCH_TICKS);
        assert_eq!(batch_ticks(none, none, 512), BATCH_TICKS);
        assert_eq!(batch_ticks(none, none, 1), 1);
        // Slow commits are spread over more ticks, never over more than one full batch.
        assert_eq!(batch_ticks(ms(20), ms(30), 0), 30);
        assert_eq!(batch_ticks(ms(20), ms(3000), 0), BATCH_TICKS);
    }

    #[test]
    fn one_socket_stays_under_the_gate_bandwidth() {
        let gates = include_str!("../../verification/gates.toml");
        for (ch, key) in [
            (Channel::Orbital, "orbital_bps_max"),
            (Channel::Macro, "macro_bps_max"),
        ] {
            let bps = stream_limit(ch).unwrap();
            assert!(gates.contains(&format!("{key} = {bps}\n")));
            // A frame of a quarter of the limit keeps the socket quiet for a quarter second.
            let quarter = frame_time(ch, (bps / 32.0) as usize).as_secs_f64();
            assert!((0.25..0.251).contains(&quarter), "{quarter}");
        }
        assert_eq!(frame_time(Channel::Acoustic, 1 << 20), Duration::ZERO);
    }

    #[test]
    fn causal_snapshot_reports_live_prevalence_and_dormant_spores_separately() {
        let mut w = World::new(828).unwrap();
        w.life.mutations_enabled = false;
        w.patho.excision_enabled = false;
        let sid = w
            .patho
            .arena
            .insert_custom(sim_patho::MobileStrain::new_excised(0, 0, 0, 0, [None, None]))
            .unwrap();
        let candidates: Vec<u64> = w
            .life
            .organisms
            .iter()
            .filter(|o| o.land.is_none() && o.biomass >= 10)
            .take(4)
            .map(|o| o.id)
            .collect();
        assert_eq!(candidates.len(), 4);
        for &hid in &candidates {
            let o = w.life.organisms.iter_mut().find(|o| o.id == hid).unwrap();
            let old = o.biomass;
            o.biomass -= 1;
            o.debit_autotrophic_on_external_loss(old, 1);
            w.patho
                .inoculate_host(hid, sid, 1, false, Pool::Living, &mut w.ledger)
                .unwrap();
        }
        // Move 3 of the 4 infected hosts into DormantSpore so registered infected IDs (4) differ
        // from live infected hosts (1).
        for &hid in &candidates[1..] {
            let idx = w.life.organisms.iter().position(|o| o.id == hid).unwrap();
            let mut o = w.life.organisms.remove(idx);
            if o.body_water_umol > 0 {
                w.ledger
                    .transfer(Pool::Living, Pool::Fresh, Species::Water, o.body_water_umol)
                    .unwrap();
                o.body_water_umol = 0;
            }
            w.life.spent_uj += i128::from(o.atp_uj);
            o.atp_uj = 0;
            w.life.spores.push(sim_life::DormantSpore {
                id: o.id,
                parent: o.parent,
                orig_birth_tick: o.birth_tick,
                generation: o.generation,
                cell: o.cell,
                position: o.position,
                genome: (*o.genome).clone(),
                biomass: o.biomass,
                autotrophic_stock: o.autotrophic_stock().clamp(0.0, o.biomass.max(0) as f64),
                encyst_tick: w.tick,
                fixed: o.fixed,
                ingested: o.ingested,
                oxidized: o.oxidized,
                fermented: o.fermented,
                second_parent: o.second_parent,
                damage: o.damage,
                senescence_load_ppm: o.senescence_load_ppm(),
                senescence_rem: o.senescence_rem(),
                last_senescence_tick: w.tick,
                dismantled_struct_c: 0,
            });
        }
        w.last_registered_host_id = w.life.organisms.iter().map(|o| o.id).max().unwrap_or(0);
        assert_eq!(w.audit(), Ok(()));

        let expected = w.live_viral_prevalence();
        assert_eq!(expected.live_infected, 1);
        assert_eq!(expected.dormant_infected, 3);
        assert_eq!(w.patho.infected_host_count(), 4);

        let snap = causal_snapshot(0, &w, &w.life.metrics());
        let insp_patho = patho_snapshot_json(&w, true, false);
        for p in [&snap["patho"], &insp_patho] {
            assert_eq!(p["infected_hosts"].as_u64(), Some(expected.live_infected as u64));
            assert_eq!(
                p["live_infected_hosts"].as_u64(),
                Some(expected.live_infected as u64)
            );
            assert_eq!(
                p["dormant_infected_spores"].as_u64(),
                Some(expected.dormant_infected as u64)
            );
            assert!(
                (p["prevalence"].as_f64().unwrap() - expected.live_prevalence).abs() < 1e-12
            );
            assert_eq!(
                p["extant_viral_strains"].as_u64(),
                Some(w.patho.extant_viral_strain_count() as u64)
            );
            assert_eq!(p["viral_mass_umol"].as_i64(), Some(w.patho.viral_mass_total()));
        }
        assert_eq!(insp_patho["immune_enabled"].as_bool(), Some(w.patho.immune_enabled));
    }
}
