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
use protocol::{
    chemistry::{Pool, Species},
    wire::{Channel, Frame, PacketBody},
    CustomPhysics, Genome, SimilarityFrame, TimeScales,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sim_patho::packet_probe_totals;
use sim_world::{PhysicalProbeKind, World, CANONICAL_SEED};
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
    history::{pack, unpack, History, Trace},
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
    /// Experimental runtime scale tier: `standard` (frozen Gate 1/3 limits) or `high` (64 GB workstations).
    #[arg(long, default_value = "standard")]
    scale_tier: String,
}

type SharedWorld = Arc<Mutex<World>>;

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
    reader: Mutex<History>,
    worlds: RwLock<BTreeMap<u32, SharedWorld>>,
    ring: Mutex<BTreeMap<u32, VecDeque<Trace>>>,
    last_probe: Mutex<Instant>,
}

type HttpResult = Result<Json<Value>, (StatusCode, String)>;
fn bad(e: impl std::fmt::Display) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, e.to_string())
}

async fn health(State(s): State<Arc<App>>) -> HttpResult {
    let ids = s
        .reader
        .lock()
        .map_err(bad)?
        .ids()
        .map_err(bad)?;
    Ok(Json(json!({
        "worlds": ids,
        "rss_bytes": rss(),
        "wire_version": 2,
        "wire_formats": ["gns2", "gns3"],
        "scale_tier": s.scale_tier
    })))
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
    let state = s.clone();
    let t = tokio::task::spawn_blocking(move || -> Result<Trace> {
        let reader = state.reader.lock().map_err(|_| anyhow!("reader mutex"))?;
        reader.trace(id, tick)
    })
    .await
    .map_err(bad)?
    .map_err(bad)?;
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
    let w = load_at(s, id, tick).await?;
    Ok(Json(json!({
        "tick": w.tick,
        "hash": w.hash().map_err(bad)?,
        "frame": w.frame,
        "time_scales": w.clocks,
        "life": w.life.metrics(),
        "patho": patho_snapshot_json(&w, true, false),
        "pending": w.geo.pending_commits(),
        "ledger": w.ledger.totals().map(|i| i.to_string())
    })))
}

async fn globe(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    let w = load_at(s, id, tick).await?;
    let sites = (0..w.geo.cell_count())
        .map(|i| w.geo.site(i, tick))
        .collect::<Vec<_>>();
    Ok(Json(json!({"tick": tick, "sites": sites})))
}

async fn time_lapse(State(s): State<Arc<App>>, Path((id, tick)): Path<(u32, u64)>) -> HttpResult {
    let state = s.clone();
    let globe = tokio::task::spawn_blocking(move || -> Result<_> {
        let reader = state.reader.lock().map_err(|_| anyhow!("reader mutex"))?;
        reader.globe(id, tick)
    })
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

async fn drill_core(
    State(s): State<Arc<App>>,
    Path((id, tick, cell)): Path<(u32, u64, usize)>,
) -> HttpResult {
    let w = load_at(s, id, tick).await?;
    if cell >= w.geo.cell_count() {
        return Err(bad("unknown cell"));
    }
    let layers = w.geo.drill_core(cell);
    let site = w.geo.site(cell, tick).ok_or_else(|| bad("unknown cell"))?;
    let total_ir: i64 = layers.iter().map(|l| i64::from(l.ir_umol)).sum();
    let fossil_count = layers.iter().filter(|l| l.fossil.is_some()).count();
    Ok(Json(json!({
        "world": id,
        "tick": tick,
        "cell": cell,
        "site": site,
        "layer_count": layers.len(),
        "total_strata_ir_umol": total_ir,
        "fossil_count": fossil_count,
        "layers": layers
    })))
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
    let state = s.clone();
    let rows = tokio::task::spawn_blocking(move || -> Result<_> {
        let reader = state.reader.lock().map_err(|_| anyhow!("reader mutex"))?;
        reader.phylogeny(id, limit)
    })
    .await
    .map_err(bad)?
    .map_err(bad)?;
    let (live_count, isolated_clades, max_generation) = {
        let guard = s.worlds.read().map_err(bad)?;
        if let Some(slot) = guard.get(&id) {
            let w = slot.lock().map_err(bad)?;
            let m = w.life.metrics();
            (m.population, m.isolated_clades, m.max_generation)
        } else {
            (0, 0, 0)
        }
    };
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
) -> HttpResult {
    let slot = s
        .worlds
        .read()
        .map_err(bad)?
        .get(&id)
        .cloned()
        .ok_or_else(|| bad("unknown world"))?;
    let w = slot.lock().map_err(bad)?;
    let org = w
        .life
        .organisms
        .iter()
        .find(|o| o.id == org_id)
        .ok_or((StatusCode::NOT_FOUND, "unknown organism".into()))?;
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
        "patho": patho_state
    })))
}

#[derive(Deserialize)]
struct ConfocalArgs {
    world: Option<u32>,
    host_id: Option<u64>,
    probe_a: u64,
    probe_b: u64,
}

async fn microscopy_confocal(State(s): State<Arc<App>>, Json(q): Json<ConfocalArgs>) -> HttpResult {
    let wid = q.world.unwrap_or(0);
    let slot = s
        .worlds
        .read()
        .map_err(bad)?
        .get(&wid)
        .cloned()
        .ok_or_else(|| bad("unknown world"))?;
    let w = slot.lock().map_err(bad)?;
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
    let slot = s
        .worlds
        .read()
        .map_err(bad)?
        .get(&wid)
        .cloned()
        .ok_or_else(|| bad("unknown world"))?;
    let w = slot.lock().map_err(bad)?;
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

fn causal_snapshot(wid: u32, w: &World) -> Value {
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
        "life": w.life.metrics(),
        "patho": patho_snapshot_json(w, false, true),
    })
}

async fn lab_causal(State(s): State<Arc<App>>, Query(q): Query<CausalQuery>) -> HttpResult {
    let wid = q.world.unwrap_or(0);
    let base_id = q.baseline.or_else(|| (wid > 0).then_some(0));
    let (slot, base_slot) = {
        let guard = s.worlds.read().map_err(bad)?;
        let slot = guard.get(&wid).cloned().ok_or_else(|| bad("unknown world"))?;
        let base_slot = base_id.and_then(|bid| (bid != wid).then(|| guard.get(&bid).cloned()).flatten());
        (slot, base_slot)
    };
    let mut out = {
        let w = slot.lock().map_err(bad)?;
        causal_snapshot(wid, &w)
    };
    if let (Some(bid), Some(bslot)) = (base_id, base_slot) {
        let base_snap = {
            let bw = bslot.lock().map_err(bad)?;
            causal_snapshot(bid, &bw)
        };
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

async fn load_at(s: Arc<App>, id: u32, tick: u64) -> Result<World, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || -> Result<World> {
        let reader = s.reader.lock().map_err(|_| anyhow!("reader mutex"))?;
        reader.restore(id, tick)
    })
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
    format: Option<String>,
    organism: Option<u64>,
    probe_a: Option<u64>,
    probe_b: Option<u64>,
}

async fn ws(
    State(s): State<Arc<App>>,
    Query(q): Query<Sub>,
    upgrade: WebSocketUpgrade,
) -> Result<Response, (StatusCode, String)> {
    let id = q.world.unwrap_or(0);
    let ch = Channel::try_from(q.channel.unwrap_or(1)).map_err(bad)?;
    let use_gns3 = matches!(q.format.as_deref(), Some("gns3") | Some("v2"));
    let w = s
        .worlds
        .read()
        .map_err(bad)?
        .get(&id)
        .cloned()
        .ok_or_else(|| bad("unknown world"))?;
    let start = q.start.unwrap_or(0);
    let count = q.count.unwrap_or(32).min(if use_gns3 { 2562 } else { 256 });
    let organism = q.organism;
    let probe_a = q.probe_a.unwrap_or(protocol::DEFAULT_SURFACE_TAGS[0]);
    let probe_b = q.probe_b.unwrap_or(protocol::DEFAULT_SURFACE_TAGS[1]);
    Ok(upgrade
        .on_upgrade(move |mut socket| async move {
            let mut interval = tokio::time::interval(Duration::from_millis(200));
            let mut previous = None;
            let mut sent_meta = false;
            loop {
                tokio::select! {
                    incoming = socket.recv() => match incoming {
                        None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
                        _ => continue,
                    },
                    _ = interval.tick() => {
                        let frame = {
                            let Ok(w) = w.lock() else { break };
                            if previous == Some(w.tick) {
                                continue;
                            }
                            previous = Some(w.tick);
                            if use_gns3 {
                                let include_meta = !sent_meta;
                                sent_meta = true;
                                w.packet(ch, id, start, count, organism, probe_a, probe_b, include_meta).encode()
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

fn create_fork(db: &mut History, app: &App, args: ForkArgs) -> Result<u32> {
    validate_world_name(&args.name)?;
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
    app.worlds
        .write()
        .map_err(|_| anyhow!("world registry"))?
        .insert(id, Arc::new(Mutex::new(w)));
    Ok(id)
}

fn create_world_cmd(db: &mut History, app: &App, args: CreateWorldArgs) -> Result<u32> {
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
    if !q.rate.is_finite() || !(0.05..=1.0).contains(&q.rate) {
        return Err(bad("playback rate outside 0.05 to 1"));
    }
    {
        let reader = s.reader.lock().map_err(bad)?;
        reader.trace(q.world, q.from).map_err(bad)?;
    }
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
                        let state = s.clone();
                        let res = tokio::task::spawn_blocking(move || -> Result<(Trace, Trace, u64)> {
                            let h = state.reader.lock().map_err(|_| anyhow!("reader mutex"))?;
                            let head = h.head(q.world)?;
                            let t = tick.min(head);
                            Ok((
                                h.trace(q.world, t)?,
                                h.trace(q.world, t.saturating_add(1).min(head))?,
                                head,
                            ))
                        })
                        .await;
                        let Ok(Ok((a, b, head))) = res else { break };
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
    let result = tokio::task::spawn_blocking(move || -> Result<Value> {
        let h = History::reader(&s.db)?;
        let old = h.restore(q.world, q.ancestor_tick)?;
        let current = h.restore(q.world, q.present_tick)?;
        world_server::ancestry::assay_selected(&old, &current, q.steps, q.ancestor_id, q.present_id)
    })
    .await
    .map_err(bad)?
    .map_err(bad)?;
    Ok(Json(result))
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
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

fn pump(
    a: Args,
    s: Arc<App>,
    halt: Arc<AtomicBool>,
    quarantined: Vec<u32>,
    requests: mpsc::Receiver<AdminCommand>,
    mut db: History,
) -> Result<()> {
    let mut stopped = quarantined;
    let mut last_mem = Instant::now();
    let mut deadline = Instant::now();
    let mut ticks_since_trim = 0u64;
    // 90% of configured MiB budget (1 MiB = 1,048,576 bytes -> 0.9 * 1,048,576 = 943,718).
    let watchdog_bytes = a.mem_budget.saturating_mul(943_718);

    loop {
        if halt.load(Ordering::Acquire) {
            break;
        }
        let mut advanced = 0;
        while let Ok(request) = requests.try_recv() {
            match request {
                AdminCommand::Fork { args, reply } => {
                    let result = create_fork(&mut db, &s, args);
                    let _ = reply.send(result.map_err(|e| e.to_string()));
                }
                AdminCommand::CreateWorld { args, reply } => {
                    let result = create_world_cmd(&mut db, &s, args);
                    let _ = reply.send(result.map_err(|e| e.to_string()));
                }
                AdminCommand::Probe { args, reply } => {
                    let res = (|| -> Result<Value> {
                        let slot = s
                            .worlds
                            .read()
                            .map_err(|_| anyhow!("world registry"))?
                            .get(&args.world)
                            .cloned()
                            .ok_or_else(|| anyhow!("unknown world"))?;
                        let mut w = slot.lock().map_err(|_| anyhow!("world mutex"))?;
                        w.apply_physical_probe(args.cell, args.kind, args.magnitude)
                            .map_err(anyhow::Error::msg)?;
                        w.audit().map_err(anyhow::Error::msg)?;
                        Ok(json!({
                            "world": args.world,
                            "tick": w.tick,
                            "cell": args.cell,
                            "kind": args.kind,
                            "applied": true
                        }))
                    })();
                    let _ = reply.send(res.map_err(|e| e.to_string()));
                }
            }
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
            let ring = rings
                .entry(id)
                .or_insert_with(|| VecDeque::with_capacity(4096));
            for f in batch {
                if ring.len() >= 4096 {
                    ring.pop_front();
                }
                ring.push_back(f);
            }
            advanced = advanced.max(n);
        }
        if advanced == 0 {
            break;
        }
        ticks_since_trim += advanced;
        if ticks_since_trim >= 8192 {
            ticks_since_trim = 0;
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            unsafe {
                libc::malloc_trim(0);
            }
        }
        if last_mem.elapsed() >= Duration::from_secs(1) {
            let current_rss = rss();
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

fn main() -> Result<()> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, 2);
        libc::mallopt(libc::M_MMAP_THRESHOLD, 131_072);
    }
    run()
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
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
    if let Some(p) = a.db.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let mut db = History::open(&a.db)?;
    if db.ids()?.is_empty() {
        let w = if let Some(p) = &a.bootstrap {
            unpack(&fs::read(p)?)?
        } else {
            World::new(CANONICAL_SEED).map_err(anyhow::Error::msg)?
        };
        db.create(0, "canonical", &w)?;
    }
    let original = db.restore(0, db.head(0)?)?;
    for id in 1..=a.forks {
        if db.ids()?.iter().any(|r| r.0 == id) {
            continue;
        }
        let mut w = original.clone();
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
                "molecular-viral-fork"
            }
            _ => "twin",
        };
        db.create(id, name, &w)?;
    }
    let mut worlds = BTreeMap::new();
    let mut rings = BTreeMap::new();
    let mut quarantine = vec![];
    for (id, _, head, error) in db.ids()? {
        if error.is_some() {
            quarantine.push(id);
        }
        worlds.insert(id, Arc::new(Mutex::new(db.restore(id, head)?)));
        rings.insert(id, VecDeque::with_capacity(4096));
    }

    // Pre-warm worker pool, priority-flood scratch memory, and compressor arenas before HTTP ready.
    prewarm_runtime(&original);

    let reader = History::reader(&a.db)?;
    let (requests, incoming) = mpsc::sync_channel(8);
    let state = Arc::new(App {
        requests,
        rate: a.ticks_per_second,
        scale_tier: a.scale_tier.clone(),
        db: a.db.clone(),
        dir: a.checkpoints.clone(),
        reader: Mutex::new(reader),
        worlds: RwLock::new(worlds),
        ring: Mutex::new(rings),
        last_probe: Mutex::new(Instant::now() - Duration::from_secs(1)),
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
        .route("/api/drill/{world}/{tick}/{cell}", get(drill_core))
        .route("/api/phylogeny/{world}", get(phylogeny))
        .route("/api/organism/{world}/{id}", get(organism_detail))
        .route("/api/slowmo/{world}/{tick}", get(point))
        .route("/api/timeline/{world}/{tick}", get(time_lapse))
        .route("/api/forks", post(fork))
        .route("/api/worlds", post(create_custom_world))
        .route("/api/probe", post(field_probe))
        .route("/api/microscopy/confocal", post(microscopy_confocal))
        .route("/api/lab/ancestry", get(ancestry))
        .route("/api/lab/imagination", post(lab_imagination))
        .route("/api/lab/causal", get(lab_causal))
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
            tokio::select! {
                _ = tokio::signal::ctrl_c() => (),
                _ = rx => ()
            }
            halt.store(true, Ordering::Release);
        })
        .await?;
    worker
        .join()
        .map_err(|_| anyhow!("simulation thread panicked"))??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let snap = causal_snapshot(0, &w);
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
