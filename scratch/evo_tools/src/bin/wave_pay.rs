// Did swimming pay the bodies that swam? The same start runs several times; in every run a third of all bodies (and its young) gets another
// treatment, and the thirds change places, so every body is its own comparison. Not part of the engine.
use sim_life::{compute_funded_actuation_with_turn_prepaid, local_water_current_3d, ActuatorMaskDiag, Organism, SENESCENCE_ATP_NORM_UJ};
use sim_world::World;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
type E = anyhow::Error;
const DT: f64 = 1.0 / 32.0;

/// Treatments. paid: as the engine does it. none: no stroke and no price. free: strokes, the price is given back. price: no stroke, the price is taken.
#[derive(Clone, Copy, PartialEq, Debug)]
enum K { Paid, None, Free, Price }
fn kind(s: &str) -> anyhow::Result<K> { Ok(match s { "paid" => K::Paid, "none" => K::None, "free" => K::Free, "price" => K::Price, _ => anyhow::bail!("treatment {s}") }) }
fn kname(k: K) -> &'static str { match k { K::Paid => "paid", K::None => "none", K::Free => "free", K::Price => "price" } }

/// MODS: none, or a comma list of rate=0.2 (mutation), r2 (uptake of v21-r2 with the cure of the mixing at the surface), renew (law on).
fn load(path: &str, mods: &str) -> anyhow::Result<World> {
    let mut w = world_server::history::unpack(&std::fs::read(path)?)?;
    let mut s = w.life.physics_switches();
    for m in mods.split(',').filter(|m| !m.is_empty() && *m != "none") {
        match m {
            "r2" => { s.use_water_renewal = false; w.life.surface_lid_only_diag = true; }
            "renew" => s.use_water_renewal = true,
            m if m.starts_with("rate=") => s.mutation_rate = m[5..].parse()?,
            _ => anyhow::bail!("mod {m}"),
        }
    }
    w.life.set_physics_switches(&s);
    w.life.track_ecology_ledger = true;
    w.life.track_stroke_telemetry = true;
    eprintln!("{path} tick {} bodies {} rate {} renewal {} photon {}", w.tick, w.life.organisms.len(), w.life.mutation_rate, s.use_water_renewal, w.life.photon_ratio);
    Ok(w)
}
fn mix(x: u64) -> u64 { let mut z = x.wrapping_mul(0xD6E8FEB86659FD93); z ^= z >> 32; z = z.wrapping_mul(0xD6E8FEB86659FD93); z ^ (z >> 32) }
fn ext(o: &Organism) -> (f64, f64) {
    if o.mechanics.pos.is_empty() { let r = o.root_r_p_fast(); return (o.position[2] - r, o.position[2] + r); }
    let (mut a, mut b) = (f64::MAX, f64::MIN);
    for (p, r) in o.mechanics.pos.iter().zip(&o.mechanics.radii) { a = a.min(p[2] - r); b = b.max(p[2] + r); }
    (a, b)
}
fn n3(v: [f64; 3]) -> f64 { (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() }
/// Has the parts and the weight of a swimmer by its genes (also when not grown yet).
fn carrier(o: &Organism) -> bool { o.graph.nodes.len() > 1 && o.expr.muscle > 0.02 && o.expr.neural > 1e-4 && o.brain.w_reflex[0].iter().chain(o.brain.w_act[0].iter()).any(|x| x.abs() > 1e-4) }
/// As `strokes` in the series, but with two parts and anchored bodies let in; the table keeps parts and anchoring apart.
fn stroker(o: &Organism) -> bool { o.nodes > 1 && o.land.is_none() && carrier(o) && o.cpg.amplitude > 0.02 }

/// What the engine would have taken for the stroke of this tick, by its own function; the unspent rest is kept in the body as the engine does.
fn price_of(o: &mut Organism, atp: i64, rest: f64) -> (i64, f64) {
    if o.land.is_some() || o.nodes < 2 || o.expr.muscle <= 0.02 { return (0, rest); }
    if o.sessile_anchored && o.expr.neural <= 1e-4 { return (0, rest); }
    let n = o.nodes.min(o.graph.nodes.len()).min(32);
    let g = libm_tanh(10.0 * o.expr.muscle.max(0.0));
    let (f, next) = compute_funded_actuation_with_turn_prepaid(o.cpg.amplitude, g, o.cpg.turn, n, atp, rest);
    (f.paid_uj, next)
}
fn libm_tanh(x: f64) -> f64 { x.tanh() }
fn age(o: &mut Organism, uj: i64) { // the price of a stroke counts as age as well
    let n = SENESCENCE_ATP_NORM_UJ as i128;
    let s = (o.senescence_s() as i128 + 1_000_000 * uj as i128).max(0);
    o.set_senescence_load_ppm((s / n) as u64); o.set_senescence_rem((s % n) as u16);
}

#[derive(Clone, Default)]
struct R { cell0: usize, fx0: u64, ig0: u64, ox0: u64, fx: u64, ig: u64, ox: u64, bio: i64, atp: i64, sen: u64, paid: i64, taken: i64, strokes: u32, births: u32, denied: u32, ticks: u32, dead: i32,
    par: f64, eco: u32, z: f64, depth: f64, bed: u32, surf: u32, anch: u32, cells: u32, pc: usize, path: f64, way: f64, seg: [f64; 3], np: f64, crowd: f64, mass: f64, rel: f64, nrel: u32, temp: f64, own: f64, desc: u32, dbio: i64, dstrokers: u32, dborn: u32, alive: bool }

fn cross(path: &str, mods: &str, warm: u64, times: &[u64], split: u64, kinds: &[K], out: &str) -> anyhow::Result<()> {
    let mut w0 = load(path, mods)?;
    for _ in 0..warm.max(1) { w0.step().map_err(E::msg)?; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.tsv"))?);
    writeln!(f, "arm\tkind\tt\tid\talive\tdead\tticks\tfixed\ting\tox\tpaid\ttaken\tstrokes\tbirths\tdenied\tbio\tatp\tsen\tpar\tz\tdepth\tbedf\tsurff\tanchf\tcells\tpath\tway\tnp\tcrowd\tmass\trel\ttemp\town\tdesc\tdbio\tdstrokers\tdborn")?;
    // the bodies of the start, the same in all runs
    let mut g = std::io::BufWriter::new(std::fs::File::create(format!("{out}.start"))?);
    writeln!(g, "id\tgroup\tcell\tparent\tbirth\tgen\tnodes\tplan\tbio\tsen\tmuscle\tneural\tgut\tphoto\tchemo\tadh\tlipid\tmineral\tamp\tact0\tact1\tturn\tcarrier\tstroker\tanch\tsurf\tbed\tland\tz\tdepth\tw00\tw12\tw13\tw15\tcrowd\tinnov")?;
    let nk = kinds.len() as u64;
    let group = |id: u64| (mix(id ^ split.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 20) % nk;
    let mut n0 = vec![0u32; 2562]; for o in &w0.life.organisms { n0[o.cell % 2562] += 1; }
    let mut want: Vec<u64> = Vec::new();
    for o in &w0.life.organisms {
        let c = carrier(o); if !(c || (o.expr.muscle > 0.02 && o.graph.nodes.len() > 1)) { continue; }
        want.push(o.id);
        let e = &w0.env_buf()[o.cell]; let (lo, hi) = ext(o); let b = &o.brain;
        writeln!(g, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}", o.id, group(o.id), o.cell, o.parent, o.birth_tick, o.generation, o.nodes, o.graph.nodes.len(), o.biomass, o.senescence_load_ppm(),
            o.expr.muscle, o.expr.neural, o.expr.gut, o.expr.photo, o.expr.chemo, o.expr.adhesion, o.expr.lipid, o.expr.mineral, o.cpg.amplitude, o.action_vec[0], o.action_vec[1], o.cpg.turn, u8::from(c), u8::from(stroker(o)), u8::from(o.sessile_anchored), u8::from(!o.sessile_anchored && e.sea_level_m - hi < 1e-4), u8::from(lo - e.elevation_m < 1e-5), u8::from(o.land.is_some()),
            o.position[2] - e.elevation_m, e.sea_level_m - o.position[2], b.w_reflex[0][0], b.w_reflex[1][2], b.w_reflex[1][3], b.w_reflex[1][5], n0[o.cell % 2562],
            if c { o.genome.loci.iter().map(|l| format!("{}:{}", l.innovation, l.weights.iter().chain(l.neural_cis[0].iter()).chain(l.neural_cis[1].iter()).map(|v| v.to_string()).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(";") } else { "-".into() })?;
    }
    g.flush()?; want.sort_unstable();
    for arm in 0..nk {
        let t0 = std::time::Instant::now();
        let mut w = w0.clone();
        let mut kd: HashMap<u64, K> = w.life.organisms.iter().map(|o| (o.id, kinds[((group(o.id) + arm) % nk) as usize])).collect();
        let mut root: HashMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, o.id)).collect();
        let mut r: BTreeMap<u64, R> = BTreeMap::new();
        for o in &w.life.organisms { if want.binary_search(&o.id).is_ok() { let ox = o.oxidized + o.fermented;
            r.insert(o.id, R { cell0: o.cell, fx0: o.fixed, ig0: o.ingested, ox0: ox, fx: o.fixed, ig: o.ingested, ox, pc: o.cell, cells: 1, dead: -1, ..R::default() }); } }
        let still = |kd: &HashMap<u64, K>| -> Vec<u64> { kd.iter().filter(|(_, k)| matches!(k, K::None | K::Price)).map(|(i, _)| *i).collect() };
        w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(still(&kd));
        let end = *times.last().unwrap(); let (d0, b0) = (w.life.deaths, w.life.births);
        for t in 1..=end {
            w.step().map_err(E::msg)?;
            let mut paid: HashMap<u64, i64> = HashMap::new();
            for x in &w.life.last_step_paid_strokes { *paid.entry(x.org_id).or_default() += x.paid_uj; }
            let mut back = 0i128;
            for o in &mut w.life.organisms { match kd.get(&o.id) {
                Some(K::Price) => { let (p, next) = price_of(o, o.atp_uj, o.stroke_prepaid_uj()); o.set_stroke_prepaid_uj(next);
                    if p > 0 { o.atp_uj -= p; age(o, p); back += p as i128; if let Some(x) = r.get_mut(&o.id) { x.taken += p; } } }
                Some(K::Free) => if let Some(&p) = paid.get(&o.id) { o.atp_uj += p; age(o, -p); back -= p as i128; },
                _ => {} } }
            w.life.spent_uj += back;
            if !w.life.last_step_births.is_empty() {
                for x in &w.life.last_step_births {
                    let k = kd.get(&x.parent_a).copied().unwrap_or(kinds[0]); kd.insert(x.child_id, k);
                    let a = root.get(&x.parent_a).copied().unwrap_or(0); root.insert(x.child_id, a);
                    if let Some(z) = r.get_mut(&a) { z.dborn += 1; }
                    for p in [x.parent_a, x.parent_b] { if let Some(z) = r.get_mut(&p) { z.births += 1; } }
                }
                w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(still(&kd));
            }
            if w.tick % 8 == 0 { for id in &w.life.last_step_cap_denied { if let Some(z) = r.get_mut(id) { z.denied += 1; } } }
            for d in w.life.recent_deaths.iter().rev().take_while(|d| d.tick + 2 >= w.tick).chain(w.life.pending_deaths.iter()) { if let Some(z) = r.get_mut(&d.id) { z.dead = d.cause as i32; } }
            for (id, p) in &paid { if let Some(z) = r.get_mut(id) { z.paid += p; z.strokes += 1; } }
            for m in w.life.renewal_means() { if let Some(z) = r.get_mut(&m.id) { z.rel += sim_life::renewal::water_renewal_rel(m.speed_ms()); z.nrel += 1; } }
            let eco = w.tick % 8 == 0;
            let (mut n, mut m) = (Vec::new(), Vec::new());
            if eco { n = vec![0u32; 2562]; m = vec![0i64; 2562]; for o in &w.life.organisms { n[o.cell % 2562] += 1; m[o.cell % 2562] += o.biomass; } }
            for (i, o) in w.life.organisms.iter().enumerate() {
                let Some(z) = r.get_mut(&o.id) else { continue };
                let e = &w.env_buf()[o.cell]; let (lo, hi) = ext(o);
                z.ticks += 1; z.fx = o.fixed; z.ig = o.ingested; z.ox = o.oxidized + o.fermented; z.bio = o.biomass; z.atp = o.atp_uj; z.sen = o.senescence_load_ppm();
                z.z += o.position[2] - e.elevation_m; z.depth += e.sea_level_m - o.position[2];
                z.bed += u32::from(lo - e.elevation_m < 1e-5); z.anch += u32::from(o.sessile_anchored); z.surf += u32::from(!o.sessile_anchored && e.sea_level_m - hi < 1e-4);
                if o.cell != z.pc { z.cells += 1; z.pc = o.cell; }
                z.own += f64::from(u8::from(o.cell == z.cell0));
                if o.active_speed_ms.is_finite() { z.path += o.active_speed_ms * DT; }
                let u = local_water_current_3d(e, o.position[2]); for d in 0..3 { let v = o.step_vel_ms[d] - u[d]; if v.is_finite() { z.seg[d] += v * DT; } }
                if t % 128 == 0 { z.way += n3([z.seg[0], z.seg[1], 0.0]); z.seg = [0.0; 3]; }
                if eco { z.eco += 1; z.par += w.life.organism_local_par_3d(i, w.env_buf()); z.np += e.local_np_norm; z.temp += if e.is_vent { e.vent_temp_k } else { e.temperature_k }; z.crowd += f64::from(n[o.cell % 2562]); z.mass += m[o.cell % 2562] as f64; }
            }
            if times.contains(&t) {
                for z in r.values_mut() { z.desc = 0; z.dbio = 0; z.dstrokers = 0; z.alive = false; }
                for o in &w.life.organisms {
                    if let Some(z) = r.get_mut(&o.id) { z.alive = true; }
                    if let Some(z) = root.get(&o.id).and_then(|a| r.get_mut(a)) { if root[&o.id] != o.id { z.desc += 1; } z.dbio += o.biomass; z.dstrokers += u32::from(carrier(o)); }
                }
                for (id, z) in &r {
                    let (n, q) = (f64::from(z.ticks.max(1)), f64::from(z.eco.max(1)));
                    let k = kinds[((group(*id) + arm) % nk) as usize];
                    writeln!(f, "{arm}\t{}\t{t}\t{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.5}\t{:.5}\t{:.4}\t{:.2}\t{:.0}\t{:.4}\t{:.3}\t{:.4}\t{}\t{}\t{}\t{}", kname(k), u8::from(z.alive), z.dead, z.ticks, z.fx - z.fx0, z.ig - z.ig0, z.ox - z.ox0, z.paid, z.taken, z.strokes, z.births, z.denied,
                        z.bio, z.atp, z.sen, z.par / q, z.z / n, z.depth / n, f64::from(z.bed) / n, f64::from(z.surf) / n, f64::from(z.anch) / n, z.cells, z.path, z.way, z.np / q, z.crowd / q, z.mass / q, z.rel / f64::from(z.nrel.max(1)), z.temp / q, z.own / n, z.desc, z.dbio, z.dstrokers, z.dborn)?;
                }
                f.flush()?;
            }
        }
        println!("{out} arm {arm}: tick {} bodies {} births {} deaths {} strokers {} carriers {} seconds {:.0}", w.tick, w.life.organisms.len(), w.life.births - b0, w.life.deaths - d0, w.life.organisms.iter().filter(|o| stroker(o)).count(), w.life.organisms.iter().filter(|o| carrier(o)).count(), t0.elapsed().as_secs_f64());
    }
    Ok(())
}

/// Is the price of the treatment "price" the price of the engine? Untouched world, every body and tick.
fn check(path: &str, ticks: u64) -> anyhow::Result<()> {
    let mut w = load(path, "none")?;
    let (mut n, mut same, mut a, mut b, mut worst) = (0u64, 0u64, 0i64, 0i64, 0i64);
    for _ in 0..ticks {
        let was: HashMap<u64, (i64, f64)> = w.life.organisms.iter().map(|o| (o.id, (o.atp_uj, o.stroke_prepaid_uj()))).collect();
        w.step().map_err(E::msg)?;
        let paid: HashMap<u64, i64> = w.life.last_step_paid_strokes.iter().map(|x| (x.org_id, x.paid_uj)).collect();
        for o in &mut w.life.organisms { let Some(&(atp, rest)) = was.get(&o.id) else { continue }; let (p, _) = price_of(o, atp, rest); let q = paid.get(&o.id).copied().unwrap_or(0);
            if p == 0 && q == 0 { continue; } n += 1; same += u64::from(p == q); a += p; b += q; worst = worst.max((p - q).abs()); }
    }
    println!("{path}: strokes {n}, same price {same}, sum of the program {a}, of the engine {b}, largest difference {worst} uJ");
    Ok(())
}

/// Grow a world on and keep it at given ticks, with the counts of the series beside it.
fn grow(path: &str, mods: &str, dir: &str, ticks: &[u64]) -> anyhow::Result<()> {
    let mut w = load(path, mods)?;
    w.life.track_ecology_ledger = false; w.life.track_stroke_telemetry = false;
    let mut f = std::fs::File::create(format!("{dir}/grow_{}.tsv", w.tick))?;
    while w.tick < *ticks.last().unwrap() {
        w.step().map_err(E::msg)?;
        if w.tick % 256 == 0 { let c = |g: &dyn Fn(&Organism) -> bool| w.life.organisms.iter().filter(|o| g(o)).count();
            writeln!(f, "{}\t{}\t{}\t{}\t{}\t{}", w.tick, c(&|_| true), c(&|o| o.expr.muscle > 0.02 && o.expr.neural > 1e-4), c(&|o| o.nodes > 2 && !o.sessile_anchored && stroker(o)), c(&stroker), w.life.organisms.iter().map(|o| o.biomass).sum::<i64>())?; f.flush()?; }
        if ticks.contains(&w.tick) { std::fs::write(format!("{dir}/g_{:09}.gnsz", w.tick), world_server::history::pack(&w)?.1)?; println!("{} {} {}", w.tick, w.life.organisms.len(), w.hash().map_err(E::msg)?); }
    }
    Ok(())
}

/// The whole world under one treatment. One line every EVERY ticks. JOLT > 0 gives one body JOLT microjoule: another course of chance.
fn forward(path: &str, k: K, ticks: u64, every: u64, jolt: i64, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, "none")?;
    if jolt > 0 { let n = w.life.organisms.len(); w.life.organisms[(jolt as usize * 997) % n].atp_uj += jolt; }
    if matches!(k, K::None | K::Price) { w.life.disable_actuator_strokes_diag = true; }
    let mut start: Vec<u64> = w.life.organisms.iter().filter(|o| carrier(o)).map(|o| o.id).collect(); start.sort_unstable();
    let mut root: HashMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, if carrier(o) { o.id } else { 0 })).collect();
    let mut f = std::fs::File::create(out)?;
    writeln!(f, "tick\tbodies\tbiomass\tstrokers\tseries_strokers\tcarriers\tfamily\tfamily_carriers\tfamily_bio\tstart_alive\tborn\tdied\tpaid\tstrokes\tfounders")?;
    let (mut born, mut paid, mut ns) = (0u64, 0i64, 0u64); let end = w.tick + ticks;
    loop {
        if (end - w.tick) % every == 0 {
            let mut c = [0u64; 8]; let mut bio = 0i64; let mut tot = 0i64; let mut fo: BTreeMap<u64, u32> = BTreeMap::new();
            for o in &w.life.organisms { let fam = root.get(&o.id).copied().unwrap_or(0) != 0; tot += o.biomass;
                c[0] += u64::from(stroker(o)); c[1] += u64::from(stroker(o) && o.nodes > 2 && !o.sessile_anchored); c[2] += u64::from(carrier(o)); c[3] += u64::from(fam); c[4] += u64::from(fam && carrier(o)); if fam { bio += o.biomass; *fo.entry(root[&o.id]).or_default() += 1; } c[5] += u64::from(start.binary_search(&o.id).is_ok()); }
            writeln!(f, "{}\t{}\t{tot}\t{}\t{}\t{}\t{}\t{}\t{bio}\t{}\t{born}\t{}\t{paid}\t{ns}\t{}", w.tick, w.life.organisms.len(), c[0], c[1], c[2], c[3], c[4], c[5], start.len() as u64 + born - c[3], fo.iter().map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>().join(" "))?; f.flush()?;
        }
        if w.tick >= end { break; }
        w.step().map_err(E::msg)?;
        for x in &w.life.last_step_births { let a = root.get(&x.parent_a).copied().unwrap_or(0); root.insert(x.child_id, a); born += u64::from(a != 0); }
        let p: HashMap<u64, i64> = w.life.last_step_paid_strokes.iter().map(|x| (x.org_id, x.paid_uj)).collect();
        ns += p.len() as u64; paid += p.values().sum::<i64>();
        let mut back = 0i128;
        for o in &mut w.life.organisms { match k {
            K::Free => if let Some(&p) = p.get(&o.id) { o.atp_uj += p; age(o, -p); back -= p as i128; },
            K::Price => { let (p, next) = price_of(o, o.atp_uj, o.stroke_prepaid_uj()); o.set_stroke_prepaid_uj(next); if p > 0 { o.atp_uj -= p; age(o, p); back += p as i128; paid += p; ns += 1; } }
            _ => {} } }
        w.life.spent_uj += back;
    }
    println!("{out} done, tick {} hash {}", w.tick, w.hash().map_err(E::msg)?);
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let list = |s: &str| -> anyhow::Result<Vec<u64>> { s.split(',').map(|x| x.parse().map_err(E::from)).collect() };
    match a[1].as_str() {
        "cross" => cross(&a[2], &a[3], a[4].parse()?, &list(&a[5])?, a[6].parse()?, &a[7].split(',').map(kind).collect::<anyhow::Result<Vec<_>>>()?, &a[8]),
        "check" => check(&a[2], a[3].parse()?),
        "grow" => grow(&a[2], &a[3], &a[4], &list(&a[5])?),
        "forward" => forward(&a[2], kind(&a[3])?, a[4].parse()?, a[5].parse()?, a[6].parse()?, &a[7]),
        _ => anyhow::bail!("mode"),
    }
}
