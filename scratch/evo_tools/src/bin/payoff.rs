// Throwaway: what does moving earn and cost. Not part of the engine.
use sim_life::{local_water_current_3d, ActuatorMaskDiag, EnvCell, Organism, PhysicsProfile};
use sim_world::World;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use world_server::history::unpack;

const DT: f64 = 1.0 / 32.0;

fn body_len(o: &Organism) -> f64 {
    let n = o.nodes.min(o.graph.nodes.len()).max(1);
    let mut m = 0.0f64;
    for d in 0..3 {
        let lo = o.graph.nodes[..n].iter().map(|g| g.rest[d] - g.radius_m).fold(f64::INFINITY, f64::min);
        let hi = o.graph.nodes[..n].iter().map(|g| g.rest[d] + g.radius_m).fold(f64::NEG_INFINITY, f64::max);
        m = m.max(hi - lo);
    }
    m
}
fn low_z(o: &Organism) -> f64 {
    if o.mechanics.pos.is_empty() { o.position[2] - o.root_r_p_fast() }
    else { o.mechanics.pos.iter().zip(&o.mechanics.radii).map(|(p, r)| p[2] - r).fold(f64::INFINITY, f64::min) }
}
fn gut(o: &Organism) -> f64 { let mut w = [0.0f64; 32]; o.built_gut_weights_and_capacity(&mut w).0 }

fn load(path: &str, profile: &str, mods: &str) -> anyhow::Result<World> {
    let mut w = unpack(&std::fs::read(path)?)?;
    if profile != "none" {
        let p: PhysicsProfile = profile.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
        w.apply_physics_profile(p).map_err(anyhow::Error::msg)?;
    }
    let mut s = w.life.physics_switches();
    for m in mods.split(',').filter(|m| !m.is_empty() && *m != "none") {
        match m {
            "relief" => s.disable_optical_relief ^= true,
            "area" => s.use_projected_area_optical ^= true,
            "settled" => s.use_settled_interoception ^= true,
            "slip" => s.disable_sh_linear_slip ^= true,
            "modal" => s.use_physical_modal_admission ^= true,
            "rollout" => s.disable_fixed_rollout_candidates ^= true,
            "slew" => s.use_funded_target_slew ^= true,
            "renew" => s.use_water_renewal ^= true,
            "lid" => w.life.surface_lid_only_diag = true, // the mixing cure of water renewal without its uptake law
            "nostroke" => w.life.disable_actuator_strokes_diag = true,
            m if m.starts_with("photon=") => w.life.photon_ratio = m[7..].parse()?,
            m if m.starts_with("mut=") => s.mutation_rate = m[4..].parse()?,
            _ => anyhow::bail!("mod {m}"),
        }
    }
    w.life.set_physics_switches(&s);
    w.step().map_err(anyhow::Error::msg)?;
    eprintln!("{path} tick {} n {} photon {} switches {:?}", w.tick, w.life.organisms.len(), w.life.photon_ratio, w.life.physics_switches());
    Ok(w)
}

#[derive(Clone, Default)]
struct Rec {
    birth: u64, first: u64, last: u64, parent: u64, gen: u32, cell0: usize, cells: u32, prev_cell: usize,
    pos0: [f64; 3], nodes0: usize, nodes: usize, bio0: i64, bio: i64, atp0: i64, atp: i64, sen0: u64, sen: u64,
    muscle: f64, neural: f64, gut: f64, photo: f64, chemo: f64, adh: f64, mineral: f64, lipid: f64, len: f64,
    anch: u32, bed: u32, land: u32, ticks: u32, live: u32,
    act: f64, slip: f64, drift: f64, z_sum: f64, depth_sum: f64, stroke: u32, paid: i64,
    fix0: u64, fix: u64, ing0: u64, ing: u64, ox0: u64, ox: u64, births: u32, bmass: i64, denied: u32, photons: f64, alive: bool,
    drive: f64,
}

fn track(path: &str, profile: &str, mods: &str, ticks: u64, mask: &str, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, profile, mods)?;
    w.life.track_stroke_telemetry = true;
    w.life.track_ecology_ledger = true;
    if mask != "none" {
        // mask = even|odd|all : actuators suppressed for listed ids (bodies present at the start)
        let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).filter(|i| match mask { "even" => i % 2 == 0, "odd" => i % 2 == 1, _ => true }).collect();
        w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(ids);
    }
    let t0 = w.tick;
    let mut rec: HashMap<u64, Rec> = HashMap::new();
    let (b0, d0, c0) = (w.life.births, w.life.deaths, w.life.cap_denied_births);
    let (f0, g0, p0, r0) = (w.life.gross_fixed, w.life.bed_detritus_ingested, w.life.pelagic_detritus_ingested, w.life.respired);
    let start = std::time::Instant::now();
    let mut series = std::fs::File::create(format!("{out}.series"))?;
    writeln!(series, "tick\tn\tbirths\tdeaths\tdenied\tfixed\tbed_in\tpel_in\tresp\tmean_muscle\tfrac_m002\tstrokers\tpaid\tmuscular_free\tspores")?;
    for k in 0..=ticks {
        let mut strokers = 0u32; let mut paid = 0i64;
        if k > 0 {
            w.step().map_err(anyhow::Error::msg)?;
            for b in &w.life.last_step_births {
                for (p, m) in [(b.parent_a, b.mass_a), (b.parent_b, b.mass_b)] {
                    if p != 0 { if let Some(r) = rec.get_mut(&p) { r.births += 1; r.bmass += m; } }
                }
            }
            for s in &w.life.last_step_paid_strokes {
                strokers += 1; paid += s.paid_uj;
                if let Some(r) = rec.get_mut(&s.org_id) { r.stroke += 1; r.paid += s.paid_uj; }
            }
            if w.tick % 8 == 0 { for id in &w.life.last_step_cap_denied { if let Some(r) = rec.get_mut(id) { r.denied += 1; } } }
        }
        let ph = w.life.org_photons();
        let have_ph = ph.len() == w.life.organisms.len();
        for (i, o) in w.life.organisms.iter().enumerate() {
            let env = &w.env_buf()[o.cell];
            let r = rec.entry(o.id).or_insert_with(|| Rec {
                birth: o.birth_tick, first: w.tick, parent: o.parent, gen: o.generation, cell0: o.cell, prev_cell: o.cell, cells: 1, pos0: o.position,
                nodes0: o.nodes, bio0: o.biomass, atp0: o.atp_uj, sen0: o.senescence_load_ppm(), muscle: o.expr.muscle, neural: o.expr.neural,
                photo: o.expr.photo, chemo: o.expr.chemo, adh: o.expr.adhesion, mineral: o.expr.mineral, lipid: o.expr.lipid,
                fix0: o.fixed, ing0: o.ingested, ox0: o.oxidized + o.fermented, ..Default::default()
            });
            r.last = w.tick; r.ticks += 1;
            if o.cell != r.prev_cell { r.cells += 1; r.prev_cell = o.cell; }
            r.anch += u32::from(o.sessile_anchored);
            r.land += u32::from(o.land.is_some() || env.elevation_m >= env.sea_level_m);
            r.live += u32::from(!o.mechanics.pos.is_empty());
            r.bed += u32::from(low_z(o) - env.elevation_m < 1e-5);
            if o.active_speed_ms.is_finite() { r.act += o.active_speed_ms * DT; }
            if o.fluid_slip_ms.is_finite() { r.slip += o.fluid_slip_ms * DT; }
            if o.drift_speed_ms.is_finite() { r.drift += o.drift_speed_ms * DT; }
            r.z_sum += o.position[2] - env.elevation_m; r.depth_sum += env.sea_level_m - o.position[2];
            r.drive += o.cpg.amplitude;
            r.fix = o.fixed; r.ing = o.ingested; r.ox = o.oxidized + o.fermented; r.nodes = o.nodes; r.bio = o.biomass; r.atp = o.atp_uj; r.sen = o.senescence_load_ppm();
            if have_ph { r.photons += ph[i]; }
            if k % 256 == 0 || r.len == 0.0 { r.len = body_len(o); r.gut = gut(o); }
        }
        if k % 128 == 0 {
            let n = w.life.organisms.len().max(1) as f64;
            let mm = w.life.organisms.iter().map(|o| o.expr.muscle).sum::<f64>() / n;
            let f2 = w.life.organisms.iter().filter(|o| o.expr.muscle > 0.02).count() as f64 / n;
            let mf = w.life.organisms.iter().filter(|o| o.expr.muscle > 0.02 && o.nodes > 1 && !o.sessile_anchored && o.land.is_none()).count();
            writeln!(series, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{mm:.6}\t{f2:.5}\t{strokers}\t{paid}\t{mf}\t{}", w.tick, w.life.organisms.len(), w.life.births - b0, w.life.deaths - d0, w.life.cap_denied_births - c0,
                w.life.gross_fixed - f0, w.life.bed_detritus_ingested - g0, w.life.pelagic_detritus_ingested - p0, w.life.respired - r0, w.life.spores.len())?;
            series.flush()?;
        }
        if start.elapsed().as_secs() > 1500 { eprintln!("time limit at +{k}"); break; }
    }
    let tend = w.tick;
    let l = &w.life;
    println!("{out}: strokes cmd {} funded {} fresh_paid {} paid_uj {} escrow_only {} | work audited {} funded {} debited_J {:.4e} positive_J {:.4e} | bites {} pred_deaths {} pel_in {} bed_in {} fixed {} births {} deaths {} denied {} placement_denied {}", l.stroke_cmd_ticks, l.stroke_funded_ticks, l.stroke_fresh_paid_ticks, l.stroke_fresh_paid_uj, l.stroke_escrow_only_ticks,
        l.stroke_work_audited_ticks, l.stroke_work_funded_audited_ticks, l.stroke_work_debited_j_sum, l.stroke_work_pos_j_sum, l.pred_bites, l.predation_deaths, l.pelagic_detritus_ingested - p0, l.bed_detritus_ingested - g0, l.gross_fixed - f0, l.births - b0, l.deaths - d0, l.cap_denied_births - c0, l.birth_placement_denied);
    let live: BTreeSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.tsv"))?);
    writeln!(f, "id\tparent\tgen\tbirth\tfirst\tlast\tstart\talive\tcell0\tcells\tnodes0\tnodes\tbio0\tbio\tatp0\tatp\tsen0\tsen\tmuscle\tneural\tgut\tphoto\tchemo\tadh\tmineral\tlipid\tlen\tticks\tanch\tbed\tland\tlive\tact\tslip\tdrift\tz\tdepth\tstroke\tpaid\tfixed\ting\tox\tbirths\tbmass\tdenied\tphotons\tdrive\tx0\ty0")?;
    let mut ids: Vec<&u64> = rec.keys().collect(); ids.sort_unstable();
    for id in ids {
        let r = &rec[id]; let t = f64::from(r.ticks);
        writeln!(f, "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{:.4}\t{:.4}",
            r.parent, r.gen, r.birth, r.first, r.last, t0, u8::from(live.contains(id)), r.cell0, r.cells, r.nodes0, r.nodes, r.bio0, r.bio, r.atp0, r.atp, r.sen0, r.sen,
            r.muscle, r.neural, r.gut, r.photo, r.chemo, r.adh, r.mineral, r.lipid, r.len, r.ticks, r.anch, r.bed, r.land, r.live, r.act, r.slip, r.drift, r.z_sum / t, r.depth_sum / t,
            r.stroke, r.paid, r.fix - r.fix0, r.ing - r.ing0, r.ox - r.ox0, r.births, r.bmass, r.denied, r.photons / t, r.drive / t, r.pos0[0], r.pos0[1])?;
    }
    eprintln!("done {out} to tick {tend} in {:.0}s births {} deaths {} denied {}", start.elapsed().as_secs_f64(), w.life.births - b0, w.life.deaths - d0, w.life.cap_denied_births - c0);
    Ok(())
}

/// Per-cell fields and the 4x4 bed patches.
fn cells(path: &str, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, "none", "")?;
    for _ in 0..8 { w.step().map_err(anyhow::Error::msg)?; }
    let mut n = vec![0u32; 2562];
    for o in &w.life.organisms { n[o.cell] += 1; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "cell\telev\tdepth\tpar\tu\tv\tnp\to2\tco2_umol\tnp_umol\to2_umol\tvent\torg\tbed\tlabile\tpom\tpatches\taggs")?;
    let mut ag: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for a in &w.life.aggregates { ag.entry(a.cell).or_default().push(format!("{}:{:.2}:{:.2}:{:.2}", a.mass_umol, a.pos[0], a.pos[1], a.pos[2])); }
    for (c, e) in w.env_buf().iter().enumerate().take(2562) {
        writeln!(f, "{c}\t{:.3}\t{:.3}\t{:.4}\t{:.5}\t{:.5}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", e.elevation_m, e.sea_level_m - e.elevation_m, e.par, e.current_uv[0], e.current_uv[1], e.local_np_norm, e.local_o2_norm,
            e.local_co2_umol, e.local_np_umol, e.local_o2_umol, u8::from(e.is_vent), n[c], w.life.bed_detritus(c), w.life.labile_detritus(c), w.life.cell_pom()[c],
            w.life.cell_labile_patches()[c].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","), ag.get(&c).map(|v| v.join(",")).unwrap_or_default())?;
    }
    Ok(())
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15); x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); x ^ (x >> 31)
}

/// One free body in four is put d body lengths away; both worlds then run on and the same bodies are compared.
/// kind: h (random horizontal, clipped to the cell), up, down, cell (random wet neighbour cell, same depth), base (none).
fn shift(path: &str, profile: &str, kind: &str, d: f64, ticks: u64, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, profile, "")?;
    w.life.track_ecology_ledger = true;
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "id\tdt\ttreated\tmoved\tcell\tcell_t0\tnodes\tlen\tmuscle\tgut\tphoto\tz\tdepth\tz0\tdepth0\tbed\tfixed\ting\tox\tbirths\tdenied\tbio\talive")?;
    let mut base: BTreeMap<u64, (bool, f64, usize, f64, f64, f64, u64, u64, u64, usize, f64, f64, f64, f64)> = BTreeMap::new();
    let env: Vec<_> = w.env_buf().to_vec();
    let geo = sim_life::sphere::sphere();
    for o in &mut w.life.organisms {
        if o.sessile_anchored || o.land.is_some() { continue; }
        let e = env[o.cell].clone();
        if e.elevation_m >= e.sea_level_m { continue; }
        let h = splitmix(o.id ^ 0xA11CE);
        let treated = h % 4 == 0;
        let (len, g) = (body_len(o), gut(o));
        let c0 = o.cell; let z0 = o.position[2] - e.elevation_m; let dep0 = e.sea_level_m - o.position[2];
        let mut moved = 0.0;
        if treated && kind != "base" {
            let a = (splitmix(h) as f64 / u64::MAX as f64) * std::f64::consts::TAU;
            let l = d * len;
            let mut t = [0.0f64; 3];
            match kind {
                "h" => { t[0] = l * a.cos(); t[1] = l * a.sin();
                    let (x, y) = (o.position[0] + t[0], o.position[1] + t[1]); let r = (x * x + y * y).sqrt();
                    if r > 1.9 { t[0] = x * 1.9 / r - o.position[0]; t[1] = y * 1.9 / r - o.position[1]; } }
                "up" => { t[2] = l.min((e.sea_level_m - 0.01 - o.position[2]).max(0.0)); }
                "down" => { t[2] = -l.min((low_z(o) - e.elevation_m).max(0.0)); }
                "cell" => {
                    let nb: Vec<usize> = geo.neighbors[c0].iter().copied().filter(|&n| env[n].elevation_m < env[n].sea_level_m - 0.2).collect();
                    if !nb.is_empty() {
                        let n = nb[(splitmix(h ^ 7) % nb.len() as u64) as usize];
                        let r = 1.9 * ((splitmix(h ^ 9) as f64) / u64::MAX as f64).sqrt();
                        let near_bed = z0 < 0.25;
                        let z = if near_bed { env[n].elevation_m + z0 } else { (env[n].sea_level_m - dep0).max(env[n].elevation_m + 0.05) };
                        t = [r * a.cos() - o.position[0], r * a.sin() - o.position[1], z - o.position[2]];
                        o.cell = n;
                    }
                }
                _ => anyhow::bail!("kind"),
            }
            moved = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            for k in 0..3 { o.position[k] += t[k]; }
            if !o.mechanics.pos.is_empty() { o.mechanics.translate(t); }
        }
        base.insert(o.id, (treated, moved, c0, len, o.expr.muscle, g, o.fixed, o.ingested, o.oxidized + o.fermented, o.nodes, o.expr.photo, z0, dep0, f64::from(u8::from(low_z(o) - e.elevation_m < 1e-5))));
    }
    w.life.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
    let mut births: HashMap<u64, u32> = HashMap::new(); let mut denied: HashMap<u64, u32> = HashMap::new();
    for k in 1..=ticks {
        w.step().map_err(anyhow::Error::msg)?;
        for b in &w.life.last_step_births { for p in [b.parent_a, b.parent_b] { *births.entry(p).or_default() += 1; } }
        if w.tick % 8 == 0 { for id in &w.life.last_step_cap_denied { *denied.entry(*id).or_default() += 1; } }
        if k == 64 || k == 256 || k == ticks {
            let m: HashMap<u64, &Organism> = w.life.organisms.iter().map(|o| (o.id, o)).collect();
            for (id, b) in &base {
                let (c, z, dep, fx, ig, ox, bio, al) = match m.get(id) {
                    Some(o) => { let e = &w.env_buf()[o.cell]; (o.cell, o.position[2] - e.elevation_m, e.sea_level_m - o.position[2], o.fixed - b.6, o.ingested - b.7, o.oxidized + o.fermented - b.8, o.biomass, 1) }
                    None => (b.2, f64::NAN, f64::NAN, 0, 0, 0, 0, 0),
                };
                writeln!(f, "{id}\t{k}\t{}\t{:.5}\t{c}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{z:.4}\t{dep:.4}\t{:.4}\t{:.4}\t{}\t{fx}\t{ig}\t{ox}\t{}\t{}\t{bio}\t{al}", u8::from(b.0), b.1, b.2, b.9, b.3, b.4, b.5, b.10, b.11, b.12, b.13,
                    births.get(id).copied().unwrap_or(0), denied.get(id).copied().unwrap_or(0))?;
            }
        }
    }
    Ok(())
}

fn high_z(o: &Organism) -> f64 {
    if o.mechanics.pos.is_empty() { o.position[2] + o.root_r_p_fast() }
    else { o.mechanics.pos.iter().zip(&o.mechanics.radii).map(|(p, r)| p[2] + r).fold(f64::NEG_INFINITY, f64::max) }
}
/// Velocity of one tick relative to the water; the 5 cm/s limit of the water renewal law belongs to the mean over 128 of them.
fn rel_vel(o: &Organism, e: &EnvCell) -> [f64; 3] {
    let u = local_water_current_3d(e, o.position[2]);
    let r: [f64; 3] = std::array::from_fn(|d| o.step_vel_ms[d] - u[d]);
    if len3(r).is_finite() { r } else { [0.0; 3] }
}
/// The engine put the body back from a cell edge it could not pass (1.5 m or 2 m from the middle, less 2 cm). No motion through water.
fn put_back(o: &Organism) -> bool { let r = o.position[0].hypot(o.position[1]); (r - 1.98).abs() < 1e-9 || (r - 1.48).abs() < 1e-9 }
/// What the law keeps of the lasting velocity of a body put back from an edge: nothing towards the edge.
fn stopped(v: [f64; 3], o: &Organism) -> [f64; 3] { let r = o.position[0].hypot(o.position[1]).max(1e-12); let n = [o.position[0] / r, o.position[1] / r]; let s = (v[0] * n[0] + v[1] * n[1]).max(0.0); [v[0] - s * n[0], v[1] - s * n[1], v[2]] }
fn within_limit(v: [f64; 3]) -> [f64; 3] { let l = len3(v); if l > 0.05 { v.map(|x| x * 0.05 / l) } else { v } }
fn len3(v: [f64; 3]) -> f64 { (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() }
fn env_ticks(name: &str) -> anyhow::Result<u64> { Ok(std::env::var(name).unwrap_or_else(|_| "0".into()).parse()?) }

/// Free ride: one free body in four is carried through the water at speed v at no cost, the rest is the control.
/// kind: h (straight, random fixed direction), up, down, food (towards the fullest bed patch of its cell), base.
/// WARM ticks run untouched before the bodies are chosen, SKIP treated ticks run before anything is counted.
fn ride(path: &str, profile: &str, kind: &str, v: f64, ticks: u64, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, profile, &std::env::var("MODS").unwrap_or_default())?;
    for _ in 0..env_ticks("WARM")? { w.step().map_err(anyhow::Error::msg)?; }
    let skip = env_ticks("SKIP")?;
    w.life.track_ecology_ledger = true;
    w.life.track_stroke_telemetry = true;
    let mus = std::env::var("TREAT").map_or(false, |t| t == "mus"); // muscular bodies only, one in two
    struct B { tr: bool, c0: usize, len: f64, mus: f64, gut: f64, photo: f64, nodes: usize, fx: u64, ig: u64, ox: u64, z0: f64, bed0: bool, dir: [f64; 2], path: f64, cells: u32, pc: usize, births: u32, denied: u32, last: u64, fxe: u64, ige: u64, oxe: u64, bio0: i64, bio: i64, sen: u64, paid: i64, strokes: u32, act: f64, bed: u32, zs: f64, surf: u32, anch: u32, mv: [f64; 3], mn: f64, mc: usize, ls: f64, slip: f64, rel: f64 }
    let env: Vec<_> = w.env_buf().to_vec();
    let mut b: BTreeMap<u64, B> = BTreeMap::new();
    for o in &w.life.organisms {
        if o.sessile_anchored || o.land.is_some() { continue; }
        let e = &env[o.cell]; if e.elevation_m >= e.sea_level_m { continue; }
        let h = splitmix(o.id ^ 0xA11CE); let a = (splitmix(h) as f64 / u64::MAX as f64) * std::f64::consts::TAU;
        let m = o.expr.muscle > 0.02 && o.nodes > 1;
        b.insert(o.id, B { tr: if mus { m && h % 2 == 0 } else { h % 4 == 0 }, c0: o.cell, len: body_len(o), mus: o.expr.muscle, gut: gut(o), photo: o.expr.photo, nodes: o.nodes, fx: o.fixed, ig: o.ingested, ox: o.oxidized + o.fermented,
            z0: o.position[2] - e.elevation_m, bed0: low_z(o) - e.elevation_m < 1e-5, dir: [a.cos(), a.sin()], path: 0.0, cells: 1, pc: o.cell, births: 0, denied: 0, last: w.tick, fxe: o.fixed, ige: o.ingested, oxe: o.oxidized + o.fermented, bio0: o.biomass, bio: o.biomass, sen: 0, paid: 0, strokes: 0, act: 0.0, bed: 0, zs: 0.0, surf: 0, anch: 0, mv: [0.0; 3], mn: 0.0, mc: o.cell, ls: 0.0, slip: 0.0, rel: 0.0 });
    }
    let mut t0 = w.tick;
    for t in 0..skip + ticks {
        if t == skip && skip > 0 {
            t0 = w.tick;
            for r in b.values_mut() {
                (r.fx, r.ig, r.ox, r.bio0) = (r.fxe, r.ige, r.oxe, r.bio);
                (r.path, r.births, r.denied, r.paid, r.strokes, r.act, r.bed, r.zs) = (0.0, 0, 0, 0, 0, 0.0, 0, 0.0);
                (r.surf, r.anch, r.ls, r.slip, r.cells, r.rel) = (0, 0, 0.0, 0.0, 1, 0.0);
            }
        }
        if kind != "base" {
            let env: Vec<_> = w.env_buf().to_vec();
            let patches = w.life.cell_labile_patches().to_vec();
            for o in &mut w.life.organisms {
                let Some(r) = b.get_mut(&o.id) else { continue };
                if !r.tr || o.sessile_anchored || o.land.is_some() { continue; }
                let e = &env[o.cell]; let d = v * DT;
                if kind == "drive" {
                    // full nerve and a constant forward command of strength v; muscle, body and ATP cost stay as they are
                    o.expr.neural = o.expr.neural.max(0.12);
                    let fb = &mut o.brain.forebrain;
                    fb.w_act[0] = [0.0; 24]; fb.w_act[1] = [0.0; 24]; fb.w_reflex[0] = [0.0; 8]; fb.w_reflex[1] = [0.0; 8];
                    fb.w_reflex[0][0] = v as f32;
                    o.action_vec[0] = (v).tanh(); o.action_vec[1] = 0.0;
                    continue;
                }
                let t = match kind {
                    "h" => [r.dir[0] * d, r.dir[1] * d, 0.0],
                    "up" => [0.0, 0.0, d.min((e.sea_level_m - 0.01 - o.position[2]).max(0.0))],
                    "down" => [0.0, 0.0, -d.min((low_z(o) - e.elevation_m).max(0.0))],
                    "food" => {
                        let here = sim_life::Life::bed_patch_idx(o.position[0], o.position[1]);
                        let p = &patches[o.cell]; let mut best = here;
                        for k in 0..16 { if p[k] > p[best] + 8 { best = k; } }
                        if best == here { [0.0; 3] } else {
                            let (tx, ty) = (-1.125 + 0.75 * (best % 4) as f64, -1.125 + 0.75 * (best / 4) as f64);
                            let (dx, dy) = (tx - o.position[0], ty - o.position[1]); let l = (dx * dx + dy * dy).sqrt().max(1e-9);
                            let s = d.min(l); [dx / l * s, dy / l * s, 0.0]
                        }
                    }
                    _ => anyhow::bail!("kind"),
                };
                r.path += (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                for k in 0..3 { o.position[k] += t[k]; }
                if !o.mechanics.pos.is_empty() { o.mechanics.translate(t); }
            }
        }
        w.step().map_err(anyhow::Error::msg)?;
        for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { if let Some(r) = b.get_mut(&p) { r.births += 1; } } }
        if w.tick % 8 == 0 { for id in &w.life.last_step_cap_denied { if let Some(r) = b.get_mut(id) { r.denied += 1; } } }
        for x in &w.life.last_step_paid_strokes { if let Some(r) = b.get_mut(&x.org_id) { r.paid += x.paid_uj; r.strokes += 1; } }
        // the factor the engine itself works with (own lasting speed only, without the water at the bed)
        for m in w.life.renewal_means() { if let Some(r) = b.get_mut(&m.id) { r.rel += sim_life::renewal::water_renewal_rel(m.speed_ms()); } }
        for o in &w.life.organisms { if let Some(r) = b.get_mut(&o.id) {
            if o.active_speed_ms.is_finite() { r.act += o.active_speed_ms * DT; }
            let e = &w.env_buf()[o.cell]; let el = e.elevation_m;
            let v = rel_vel(o, e); r.slip += len3(v);
            if o.cell != r.mc { let k = if len3(v) > 0.0 { len3(r.mv) / len3(v) } else { 0.0 }; if k > 0.0 { r.mv = v.map(|x| x * k); } r.mc = o.cell; }
            if put_back(o) { r.mv = stopped(r.mv, o); } else { r.mn = (r.mn + 1.0).min(128.0); for d in 0..3 { r.mv[d] += (v[d] - r.mv[d]) / r.mn; } r.mv = within_limit(r.mv); }
            r.ls += len3(r.mv); r.anch += u32::from(o.sessile_anchored); r.surf += u32::from(!o.sessile_anchored && e.sea_level_m - high_z(o) < 1e-4);
            r.zs += o.position[2] - el; r.bed += u32::from(low_z(o) - el < 1e-5);
            r.last = w.tick; r.fxe = o.fixed; r.ige = o.ingested; r.oxe = o.oxidized + o.fermented; r.bio = o.biomass; r.sen = o.senescence_load_ppm();
            if o.cell != r.pc { r.cells += 1; r.pc = o.cell; }
        } }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "id\ttreated\tcell\tlen\tmuscle\tgut\tphoto\tnodes\tz0\tbed0\tpath\tcells\tticks\talive\tfixed\ting\tox\tbirths\tdenied\tbio0\tbio\tsen\tpaid\tstrokes\tact\tbedf\tzm\tsurff\tanchf\tlasting\tslip\trel")?;
    for (id, r) in &b {
        if r.last < t0 { continue; }
        let n = (r.last - t0).max(1) as f64;
        writeln!(f, "{id}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{:.4}\t{}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.3}\t{:.4}\t{:.3}\t{:.3}\t{:.6}\t{:.6}\t{:.5}", u8::from(r.tr), r.c0, r.len, r.mus, r.gut, r.photo, r.nodes, r.z0, u8::from(r.bed0), r.path, r.cells,
            r.last - t0, u8::from(r.last == w.tick), r.fxe - r.fx, r.ige - r.ig, r.oxe - r.ox, r.births, r.denied, r.bio0, r.bio, r.sen, r.paid, r.strokes, r.act, f64::from(r.bed) / n, r.zs / n, f64::from(r.surf) / n, f64::from(r.anch) / n, r.ls / n, r.slip / n, r.rel / n)?;
    }
    Ok(())
}

/// Does selection keep bodies that travel by their own paid strokes? Untouched world, one line every EVERY ticks.
/// A traveller paid for a stroke in the last 512 ticks, moves at least 2 mm/s lasting (128 ticks, relative to the
/// water) and is not in mid-water. trav_edge: those put back from an edge they cannot pass in the last 512 ticks.
/// trav_families: ancestor among the bodies of the start and the number of its travellers.
fn travel(path: &str, profile: &str, ticks: u64, every: u64, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, profile, &std::env::var("MODS").unwrap_or_default())?;
    w.life.track_ecology_ledger = true;
    w.life.track_stroke_telemetry = true;
    struct T { v: [f64; 3], n: f64, cell: usize, paid: u64, edge: u64 }
    let mut m: HashMap<u64, T> = HashMap::new();
    let mut births: HashMap<u64, u32> = HashMap::new();
    let mut root: HashMap<u64, u64> = HashMap::new(); // body -> its ancestor (mother line) among the bodies of the start
    let mut f = std::fs::File::create(out)?;
    writeln!(f, "tick\tbodies\tbiomass\tfixed\tsurface\tbed\tanchored\tmid\tmuscle_nerve\tpaid512\ttravellers\ttrav_surface\ttrav_bed\ttrav_anchored\ttrav_young\tother_young\teaten\ttrav_founders\ttrav_largest_family\ttrav_edge\ttrav_cells\ttrav_families")?;
    let end = w.tick + 512 + ticks;
    while w.tick < end {
        w.step().map_err(anyhow::Error::msg)?;
        let now = w.tick;
        for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { *births.entry(p).or_default() += 1; } let a = root.get(&x.parent_a).copied().unwrap_or(x.parent_a); root.insert(x.child_id, a); }
        let mut paid: BTreeSet<u64> = BTreeSet::new();
        for x in &w.life.last_step_paid_strokes { if x.paid_uj > 0 { paid.insert(x.org_id); } }
        for o in &w.life.organisms {
            let v = rel_vel(o, &w.env_buf()[o.cell]);
            let t = m.entry(o.id).or_insert(T { v: [0.0; 3], n: 0.0, cell: o.cell, paid: 0, edge: 0 });
            if t.cell != o.cell { if len3(v) > 0.0 { let k = len3(t.v) / len3(v); t.v = v.map(|x| x * k); } t.cell = o.cell; }
            if put_back(o) { t.v = stopped(t.v, o); t.edge = now; } else { t.n = (t.n + 1.0).min(128.0); for d in 0..3 { t.v[d] += (v[d] - t.v[d]) / t.n; } t.v = within_limit(t.v); }
            if paid.contains(&o.id) { t.paid = now; }
        }
        if (end - now) % every != 0 { continue; }
        let live: BTreeSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
        m.retain(|id, _| live.contains(id));
        let (mut c, mut tc, mut mn, mut ps, mut tr, mut ty, mut oy) = ([0u32; 4], [0u32; 4], 0u32, 0u32, 0u32, 0u32, 0u32);
        let mut fam: BTreeMap<u64, u32> = BTreeMap::new(); let (mut te, mut tcells) = (0u32, BTreeSet::new());
        for o in &w.life.organisms {
            let e = &w.env_buf()[o.cell]; if o.land.is_some() { continue; }
            let k = if o.sessile_anchored { 2 } else if e.sea_level_m - high_z(o) < 1e-4 { 0 } else if low_z(o) - e.elevation_m < 1e-5 { 1 } else { 3 };
            let t = &m[&o.id]; let p = t.paid > 0 && now - t.paid < 512; let y = births.get(&o.id).copied().unwrap_or(0);
            c[k] += 1; mn += u32::from(o.expr.muscle > 0.02 && o.expr.neural > 0.02 && o.nodes > 1); ps += u32::from(p);
            if p && k != 3 && len3(t.v) >= 0.002 { tr += 1; tc[k] += 1; ty += y; te += u32::from(t.edge > 0 && now - t.edge < 512); tcells.insert(o.cell); *fam.entry(root.get(&o.id).copied().unwrap_or(o.id)).or_insert(0u32) += 1; } else { oy += y; }
        }
        births.clear();
        writeln!(f, "{now}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{mn}\t{ps}\t{tr}\t{}\t{}\t{}\t{ty}\t{oy}\t{}\t{}\t{}\t{te}\t{}\t{}", w.life.organisms.len(), w.life.organisms.iter().map(|o| o.biomass).sum::<i64>(),
            w.life.gross_fixed, c[0], c[1], c[2], c[3], tc[0], tc[1], tc[2], w.life.predation_deaths, fam.len(), fam.values().max().copied().unwrap_or(0), tcells.len(),
            fam.iter().map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>().join(" "))?;
    }
    std::fs::write(format!("{out}.gnsz"), world_server::history::pack(&w)?.1)?;
    Ok(())
}

/// Checks the uptake law inside the running engine: after WARM ticks with water renewal the same world makes its next
/// ecology steps once with the law and once with the uptake of v21-r2. The ratio of the light income of a group must be its mean factor.
fn flip(path: &str, warm: u64, steps: u64) -> anyhow::Result<()> {
    let mut w = load(path, "none", "renew")?;
    for _ in 0..warm { w.step().map_err(anyhow::Error::msg)?; }
    while w.tick % 8 != 0 { w.step().map_err(anyhow::Error::msg)?; }
    let mut old = w.clone();
    old.life.set_water_renewal(false);
    old.life.surface_lid_only_diag = true;
    let f0: HashMap<u64, f64> = w.life.organisms.iter().map(|o| (o.id, o.fixed as f64)).collect();
    let (p, q) = (w.life.photo_carbon, w.life.chemo_carbon);
    for _ in 0..8 * steps { w.step().map_err(anyhow::Error::msg)?; old.step().map_err(anyhow::Error::msg)?; }
    println!("light carbon of all: law {} r2 {}; chemical carbon: law {} r2 {}", w.life.photo_carbon - p, old.life.photo_carbon - p, w.life.chemo_carbon - q, old.life.chemo_carbon - q);
    let gain = |w: &World| -> HashMap<u64, f64> { w.life.organisms.iter().filter_map(|o| f0.get(&o.id).map(|f| (o.id, o.fixed as f64 - f))).collect() };
    let (a, b) = (gain(&w), gain(&old));
    let rel: HashMap<u64, f64> = w.life.renewal_means().iter().map(|m| (m.id, sim_life::renewal::water_renewal_rel(m.speed_ms()))).collect();
    let mut c = [[0.0f64; 4]; 4]; // class: surface, bed, anchored, mid-water; bodies, law, r2, r2 * factor
    for o in &w.life.organisms {
        let (Some(x), Some(y)) = (a.get(&o.id), b.get(&o.id)) else { continue }; if o.land.is_some() { continue; }
        let e = &w.env_buf()[o.cell]; let r = rel.get(&o.id).copied().unwrap_or(f64::NAN);
        let k = if o.sessile_anchored { 2 } else if e.sea_level_m - high_z(o) < 1e-4 { 0 } else if low_z(o) - e.elevation_m < 1e-5 { 1 } else { 3 };
        c[k][0] += 1.0; c[k][1] += x; c[k][2] += y; if r.is_finite() { c[k][3] += y * r; }
    }
    for (n, k) in ["surface", "bed", "anchored", "mid-water"].iter().zip(c) { println!("{n:9} n {:5} law / r2 {:.4}  factor of own speed, weighted {:.4}", k[0], k[1] / k[2].max(1e-9), k[3] / k[2].max(1e-9)); }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "track" => track(&a[2], &a[3], &a[4], a[5].parse()?, &a[6], &a[7]),
        "cells" => cells(&a[2], &a[3]),
        "ride" => ride(&a[2], &a[3], &a[4], a[5].parse()?, a[6].parse()?, &a[7]),
        "shift" => shift(&a[2], &a[3], &a[4], a[5].parse()?, a[6].parse()?, &a[7]),
        "travel" => travel(&a[2], &a[3], a[4].parse()?, a[5].parse()?, &a[6]),
        "flip" => flip(&a[2], a[3].parse()?, a[4].parse()?),
        "hash" => { // the state hash after loading against the one the file was saved with
            for f in &a[2..] {
                let u = world_server::history::unpack_with_provenance(&std::fs::read(f)?)?;
                let h = u.world.hash().map_err(anyhow::Error::msg)?;
                println!("{f}\tformat {}\ttick {}\t{h}\t{}", u.format_version, u.world.tick, if h == u.source_blake3 { "same" } else { "DIFFERENT" });
            }
            Ok(())
        }
        _ => anyhow::bail!("mode"),
    }
}
