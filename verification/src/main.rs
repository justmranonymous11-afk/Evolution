use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use protocol::{
    chemistry::{Pool, Species},
    wire::Channel,
};
use serde::Serialize;
use serde_json::{json, Value};
use sim_world::{World, CANONICAL_SEED};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use world_server::{
    checkpoints::{self},
    history::{pack, unpack, History, Trace},
};
#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    mode: Mode,
    #[arg(long, global = true, default_value = "artifacts")]
    out: PathBuf,
}
#[derive(Subcommand)]
enum Mode {
    Evolution,
    Deep,
    Mechanisms,
    Audit,
    #[command(long_flag = "calibrate-ecology")]
    CalibrateEcology,
    RecoveryOrigin,
    Replicates,
}
fn sim<T>(r: Result<T, &'static str>) -> Result<T> {
    r.map_err(anyhow::Error::msg)
}
fn save(dir: &Path, name: &str, v: &impl Serialize) -> Result<()> {
    let tmp = dir.join(format!("{name}.tmp"));
    fs::write(&tmp, serde_json::to_vec_pretty(v)?)?;
    fs::rename(tmp, dir.join(name))?;
    Ok(())
}
fn new() -> Result<World> {
    sim(World::new(CANONICAL_SEED))
}
fn drift(w: &World) -> [String; 8] {
    let a = w.ledger.totals();
    std::array::from_fn(|i| (a[i] - w.initial[i]).to_string())
}
fn obs(w: &World) -> Value {
    let l = &w.life;
    json!({"tick":w.tick,"population":l.individual_count(),"biomass":l.organic_total(),"gross_fixed":l.gross_fixed,"autotrophic_respired":l.autotrophic_respired,"deaths":l.deaths,"photo_fixed":l.photo_carbon,"temperature_k":w.geo.temperature_k(),"par":w.geo.par(w.tick),"dust_tau":w.geo.dust_tau(w.tick),"ir_sediment":w.ledger.amount(Pool::Sediment,Species::Ir),"co2_air":w.ledger.amount(Pool::Air,Species::Co2),"o2_air":w.ledger.amount(Pool::Air,Species::O2),"omega_proxy":w.geo.ocean_omega(&w.ledger),"sulfate_tau":w.geo.events.sulfate(w.tick),"o2_ocean":w.ledger.amount(Pool::Ocean,Species::O2),"co2_ocean":w.ledger.amount(Pool::Ocean,Species::Co2),"methane_air":w.ledger.amount(Pool::Air,Species::Ch4),"np_ocean":w.ledger.amount(Pool::Ocean,Species::Np)})
}
fn calibrate(out: &Path) -> Result<f64> {
    let mut rows = Vec::new();
    let mut eligible = Vec::new();
    for ratio in [2.5f64, 3., 3.5, 4., 4.5, 5.] {
        let mut w = new()?;
        w.life.photon_ratio = ratio;
        sim(w.advance(15000))?;
        if w.life.individual_count() > 0 && w.life.births > 0 {
            eligible.push(ratio)
        }
        rows.push(json!({"photon_ratio":ratio,"metrics":w.life.metrics(),"atomic_drift":drift(&w)}))
    }
    let ratio = eligible
        .into_iter()
        .min_by(|a, b| (a - 3.5).abs().total_cmp(&(b - 3.5).abs()))
        .context("no viable calibration")?;
    save(
        out,
        "calibration.json",
        &json!({"seed":CANONICAL_SEED,"ticks_per_probe":15000,"rule":"closest to default 3.5 among viable reproducing probes; ties use lower flux","selected":ratio,"probes":rows}),
    )?;
    Ok(ratio)
}
fn terrestrial(w: &World, qa: &Path) -> Result<(Option<checkpoints::Entry>, Value)> {
    let mut f = w.clone();
    let choose = |w: &World| {
        (0..w.geo.cell_count())
            .filter_map(|i| w.geo.site(i, w.tick).map(|s| (i, s)))
            .filter(|(_, s)| {
                s.elevation_m > w.geo.sea_level_m(w.tick)
                    && s.precipitation_umol_day > 0
                    && s.runoff_umol_day > 0
                    && s.temperature_k > 275.
            })
            .max_by_key(|(_, s)| s.runoff_umol_day)
    };
    // Wait through the next runoff commit if the historical watershed is dry.
    let mut site = choose(&f);
    for _ in 0..9 {
        if site.is_some() {
            break;
        }
        let end = f.tick + protocol::DAY;
        sim(f.advance(end))?;
        site = choose(&f);
    }
    let Some((cell, _)) = site else {
        return Ok((None, json!({"outcome":"no rainy unfrozen land watershed"})));
    };
    let start = f.tick;
    let id = sim(f
        .life
        .install_terrestrial_fixture(&mut f.ledger, start, cell))?;
    f.refresh_land_weather(start);
    sim(f.advance(start + 20000))?;
    let weather = f.geo.site(cell, f.tick).unwrap();
    let land = f
        .life
        .organisms
        .iter()
        .find(|o| o.id == id)
        .and_then(|o| o.land.as_ref());
    let proven = land.is_some_and(|l| {
        l.age_ticks >= 20000
            && l.respired_umol > 0
            && l.contact_steps > 0
            && l.displacement_m.abs() > 0.5 * l.gait.length_m
            && l.water_umol > 0
    }) && weather.precipitation_umol_day > 0
        && weather.runoff_umol_day > 0
        && weather.elevation_m > f.geo.sea_level_m(f.tick);
    let result = json!({"start_tick":start,"tick":f.tick,"id":id,"cell":cell,"weather":weather,"land":land,"exported":proven,"drift":drift(&f)});
    let e = if proven {
        Some(checkpoints::write(qa,"terrestrial-rain-river",&f,"Introduced developmental fixture on a real, above-water Priority-Flood catchment. Site had rainfall and runoff at export after 20000 live ticks; organism hydration, air respiration and contact motion persisted.")?)
    } else {
        None
    };
    Ok((e, result))
}
fn replicates(out: &Path) -> Result<()> {
    // Independent planet/organism seeds; each treatment shares an exact parent
    // with its control. Fix endpoints before viewing any replicate result.
    let mut rows = vec![];
    for j in 0..12 {
        let seed = protocol::draw(CANONICAL_SEED, 0, j, 81);
        let mut parent = sim(World::new(seed))?;
        sim(parent.advance(200000))?;
        let mut pair = vec![];
        for lip in [false, true] {
            let mut w = parent.clone();
            if lip {
                w.geo.trigger_lip(w.tick + 1)
            }
            sim(w.advance(462144))?;
            let q = w.life.metrics();
            pair.push(json!({"biomass":q.biomass,"population":q.population,"deaths":q.deaths,"drift":drift(&w)}));
        }
        rows.push(json!({"seed":seed,"end_tick":462144,"control":pair[0],"lip":pair[1]}));
    }
    save(out, "paired_replicates.json", &rows)
}
fn evolution(out: &Path) -> Result<()> {
    let started = Instant::now();
    let db_path = out.join("canonical.sqlite");
    ensure!(
        !db_path.exists(),
        "canonical database already exists; use a fresh --out directory"
    );
    let ratio = calibrate(out)?;
    let qa = out.join("qa_checkpoints");
    let mut entries = Vec::new();
    let mut w = new()?;
    w.life.photon_ratio = ratio;
    let initial = w.life.metrics();
    let baseline = obs(&w);
    let mut control = w.clone();
    control.life.mutations_enabled = false;
    let mut db = History::open(&db_path)?;
    db.create(0, "canonical", &w)?;
    let mut trace = Vec::with_capacity(512);
    for _ in 0..200000 {
        sim(w.step())?;
        trace.push(Trace::observe(&w));
        if trace.len() == 512 || w.tick == 200000 {
            db.commit(0, &w, &trace, w.tick % 8192 == 0 || w.tick == 200000)?;
            trace.clear()
        }
    }
    db.flush()?;
    let restored = db.restore(0, w.tick)?;
    ensure!(
        sim(restored.hash())? == sim(w.hash())?,
        "canonical restore differs"
    );
    drop(db);
    sim(control.advance(200000))?;
    sim(w.audit())?;
    entries.push(checkpoints::write(&qa,"canonical-200k",&w,"Full individual-based evolution from the eight paid one-node founders, frozen exactly at tick 200000. Emergence assessed separately.")?);
    let mut twin = w.clone();
    sim(twin.advance(200256))?;
    entries.push(checkpoints::write(
        &qa,
        "forked-twin",
        &twin,
        "Unintervened deterministic fork 256 ticks after the 200k checkpoint.",
    )?);
    let mut curves = BTreeMap::new();
    for scenario in ["control", "impact", "lip"] {
        let mut fork = w.clone();
        let origin = fork.tick;
        if scenario == "impact" {
            fork.geo.trigger_impact(origin + 1)
        }
        if scenario == "lip" {
            fork.geo.trigger_lip(origin + 1)
        }
        let mut series = vec![obs(&fork)];
        for t in 1..=262144 {
            sim(fork.step())?;
            if scenario == "impact" && t == 257 {
                entries.push(checkpoints::write(&qa,"bolide-impact",&fork,"Paired impact twin at end of its finite 256-tick plume injection. Ir, transmitted PAR and dust are simulated.")?)
            }
            if scenario == "lip" && t == 32768 {
                entries.push(checkpoints::write(
                    &qa,
                    "lip-eruption",
                    &fork,
                    "Paired mantle-plume twin at day two of its six-day progressive release.",
                )?)
            }
            if t % 2048 == 0 {
                series.push(obs(&fork))
            }
        }
        sim(fork.audit())?;
        curves.insert(
            scenario,
            json!({"series":series,"atomic_drift":drift(&fork),"hash":sim(fork.hash())?}),
        );
    }
    let mut ecology = Vec::new();
    for memory in [true, false] {
        let mut fork = w.clone();
        fork.prevalence.memory = memory;
        sim(fork.prevalence.pulse(0.02))?;
        let start = fork.tick;
        sim(fork.advance(start + 60000))?;
        ecology.push(json!({"memory":memory,"ticks":60000,"fraction_ill":fork.prevalence.ill,"fraction_recovered":fork.prevalence.recovered,"atomic_drift":drift(&fork)}));
    }
    let mut snow = w.clone();
    snow.geo.solar_factor = 0.55;
    let start = snow.tick;
    sim(snow.advance(start + 32 * protocol::DAY))?;
    let ice = snow.ledger.amount(Pool::Ice, Species::Water);
    let frozen_bands = snow.geo.temps.iter().filter(|x| **x < 273.15).count();
    if ice > 0 && frozen_bands == snow.geo.temps.len() {
        entries.push(checkpoints::write(&qa,"snowball-glacier",&snow,"Labelled reduced-luminosity fork after 32 days. All climate bands below freezing and nonzero ice inventory. Forced cold-state diagnostic.")?)
    }
    let (land_entry, land_result) = terrestrial(&w, &qa)?;
    if let Some(e) = land_entry {
        entries.push(e)
    }
    save(out, "land_fixture.json", &land_result)?;
    save(&qa, "index.json", &entries)?;
    let traits = w
        .life
        .organisms
        .iter()
        .map(|o| o.phenotype())
        .collect::<Vec<_>>();
    let body_traits = w
        .life
        .organisms
        .iter()
        .map(|o| json!({"nodes":o.nodes,"coordinates":o.phenotype()}))
        .collect::<Vec<_>>();
    save(
        out,
        "evolution_proof.json",
        &json!({"certified":false,"seed":CANONICAL_SEED,"wall_seconds":started.elapsed().as_secs_f64(),"ticks":200000,"initial":initial,"canonical":w.life.metrics(),"control":control.life.metrics(),"canonical_hash":sim(w.hash())?,"atomic_drift":drift(&w),"control_atomic_drift":drift(&control),"initial_planet":baseline,"final_planet":obs(&w),"traits":traits,"body_traits":body_traits,"cataclysm":curves,"population_compartments":ecology,"snowball":{"ticks":snow.tick,"ice_umol":ice,"frozen_bands":frozen_bands},"checkpoints":entries,"unverified":["motility and shuffled-sensor taxis","reproductive isolation","molecular viral coevolution"]}),
    )?;
    Ok(())
}
fn mechanisms(out: &Path) -> Result<()> {
    let mut hashes = vec![];
    let mut snapshots = vec![];
    for n in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .stack_size(8 * 1024 * 1024)
            .build()?;
        let pair = pool.install(|| -> Result<(String, String)> {
            let mut w = new()?;
            sim(w.advance(5000))?;
            let mut g = w.geo.clone();
            let mut l = w.ledger.clone();
            sim(g.planet_only(&mut l, 5000, protocol::YEAR - 1))?;
            for tick in protocol::YEAR..=protocol::YEAR + 65536 {
                sim(g.tick(tick, &mut l))?
            }
            Ok((
                sim(w.hash())?,
                blake3::hash(&bincode::serialize(&(g, l))?)
                    .to_hex()
                    .to_string(),
            ))
        })?;
        hashes.push(pair.0);
        snapshots.push(pair.1)
    }
    ensure!(
        hashes.windows(2).all(|p| p[0] == p[1]) && snapshots.windows(2).all(|p| p[0] == p[1]),
        "thread-count divergence"
    );
    let mut a = new()?;
    let mut b = a.clone();
    for i in 1..=5000 {
        sim(a.step())?;
        sim(b.step())?;
        if i % 8 == 0 {
            let observer = |w: &World, scale: f64| {
                let mut bins = BTreeMap::new();
                for o in &w.life.organisms {
                    *bins
                        .entry((o.phenotype()[1] * scale) as i64)
                        .or_insert(0usize) += 1
                }
                bins
            };
            std::hint::black_box(observer(&a, 4.));
            std::hint::black_box(observer(&b, 128.));
        }
    }
    ensure!(sim(a.hash())? == sim(b.hash())?, "observer divergence");
    let mut coarse = vec![];
    for enabled in [false, true] {
        let mut w = new()?;
        w.geo.weather_enabled = enabled;
        sim(w.geo.planet_only(&mut w.ledger, 0, 10 * protocol::YEAR))?;
        coarse.push(blake3::hash(&sim(w.geo.macro_hash())?).to_hex().to_string());
    }
    ensure!(
        coarse[0] == coarse[1],
        "weather feedback changed coarse state"
    );
    let (_h, packed) = pack(&a)?;
    ensure!(
        sim(unpack(&packed)?.hash())? == sim(a.hash())?,
        "checkpoint roundtrip"
    );
    let mut corrupt = packed.clone();
    corrupt[18] ^= 1;
    ensure!(unpack(&corrupt).is_err(), "corrupt checkpoint accepted");
    save(
        out,
        "mechanisms.json",
        &json!({"threads":[1,4,16],"state_5000":hashes,"async_plate_commit":snapshots,"coarse_10_years":coarse,"observer_5000":sim(b.hash())?,"atomic_drift":drift(&a),"checkpoint_corruption_rejected":true,"orbital_samples_at_5000":a.samples(Channel::Orbital,0,8).len()}),
    )
}
fn audit(out: &Path) -> Result<()> {
    let dir = out.join("qa_checkpoints");
    let entries = checkpoints::list(&dir)?;
    ensure!(!entries.is_empty(), "empty catalog");
    for e in &entries {
        checkpoints::load(&dir, e)?;
    }
    let db = History::reader(&out.join("canonical.sqlite"))?;
    let w = db.restore(0, 200000)?;
    ensure!(
        entries
            .iter()
            .any(|e| e.name == "canonical-200k" && Some(&e.state_blake3) == w.hash().ok().as_ref()),
        "canonical database and manifest disagree"
    );
    println!(
        "{} checkpoint files decoded and hash verified",
        entries.len()
    );
    Ok(())
}
fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        verification::validate_gate_contract(),
        "frozen threshold digest mismatch"
    );
    fs::create_dir_all(&args.out)?;
    match args.mode {
        Mode::Evolution => evolution(&args.out),
        Mode::CalibrateEcology => calibrate(&args.out).map(|_| ()),
        Mode::Mechanisms => mechanisms(&args.out),
        Mode::Replicates => replicates(&args.out),
        Mode::Audit => audit(&args.out),
        Mode::Deep => {
            let w = new()?;
            let result = sim(sim_geo::deep_time(w.geo, w.ledger, 20000))?;
            save(&args.out, "deep_time.json", &result)
        }
        Mode::RecoveryOrigin => {
            let mut w = new()?;
            sim(w.advance(protocol::YEAR - 128))?;
            let (_, b) = pack(&w)?;
            fs::write(args.out.join("recovery-origin.gnsz"), b)?;
            Ok(())
        }
    }
}
