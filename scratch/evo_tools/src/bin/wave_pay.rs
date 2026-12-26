// Did swimming pay the bodies that swam? The same start runs several times; in every run a third of all bodies (and its young) gets another
// treatment, and the thirds change places, so every body is its own comparison. Not part of the engine.
use sim_life::{compute_funded_actuation_with_turn_prepaid, local_water_current_3d, ActuatorMaskDiag, Organism, SENESCENCE_ATP_NORM_UJ};
use sim_world::World;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
type E = anyhow::Error;
const DT: f64 = 1.0 / 32.0;

/// limp, m19, m21: no stroke, and the muscle of the working body is 0, 0.019 or 0.021 (genes, weight and other tissue stay). The engine moves a body by another law above 0.02.
/// Treatments. paid: as the engine does it. none: no stroke and no price. free: strokes, the price is given back. price: no stroke, the price is taken.
#[derive(Clone, Copy, PartialEq, Debug)]
enum K { Paid, None, Free, Price, Limp, M19, M21 }
/// The muscle a treatment puts into the working body, if it does.
fn set_to(k: Option<&K>) -> Option<f64> { match k { Some(K::Limp) => Some(0.0), Some(K::M19) => Some(0.019), Some(K::M21) => Some(0.021), _ => None } }
fn kind(s: &str) -> anyhow::Result<K> { Ok(match s { "paid" => K::Paid, "none" => K::None, "free" => K::Free, "price" => K::Price, "limp" => K::Limp, "m19" => K::M19, "m21" => K::M21, _ => anyhow::bail!("treatment {s}") }) }
fn kname(k: K) -> &'static str { match k { K::Paid => "paid", K::None => "none", K::Free => "free", K::Price => "price", K::Limp => "limp", K::M19 => "m19", K::M21 => "m21" } }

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
/// A carrier whose resting command alone gives a stroke of at least 0.3 of full size: group B. STRONG=1 makes them the centre of FOCUS and the family of `forward`.
fn strong(o: &Organism) -> bool { carrier(o) && (2.0 * (16.0 * o.expr.neural).tanh() * f64::from(o.brain.w_reflex[0][0]).abs().tanh()).tanh() * (10.0 * o.expr.muscle).tanh() > 0.3 }
fn chosen(o: &Organism) -> bool { if std::env::var("STRONG").is_ok() { strong(o) } else { carrier(o) } }
/// FOCUS=K keeps only the bodies and spores within K rings of the cells that hold strokers; the lives of the others end by the engine's own old-age rule.
/// Everything a body meets is in its own cell or the next, and a small world runs many times faster. Only for worlds below the limit of bodies.
fn focus(w: &mut World) -> anyhow::Result<()> {
    let Ok(k) = std::env::var("FOCUS") else { return Ok(()) }; let k: usize = k.parse()?; if k == 0 { return Ok(()); }
    let (nb, n0) = (&sim_life::sphere::sphere().neighbors, w.life.organisms.len()); let mut keep = vec![false; nb.len()];
    for o in &w.life.organisms { if stroker(o) && chosen(o) { keep[o.cell] = true; } }
    for _ in 0..k { let was = keep.clone(); for c in 0..nb.len() { if was[c] { for &d in nb[c].iter() { keep[d] = true; } } } }
    for o in &mut w.life.organisms { if !keep[o.cell] { o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX); } }
    for s in &mut w.life.spores { if !keep[s.cell] { s.senescence_load_ppm = sim_life::SENESCENCE_D_MAX; } }
    for _ in 0..8 { w.step().map_err(E::msg)?; }
    eprintln!("focus {k}: cells {} bodies {n0} -> {}", keep.iter().filter(|x| **x).count(), w.life.organisms.len()); Ok(())
}
/// JOLT=n gives every body up to 20,000 uJ more ATP (0.13 umol of carbon), by a hash of its number and n: the same world on another course of chance.
fn jolt(w: &mut World) -> anyhow::Result<()> {
    let Ok(n) = std::env::var("JOLT") else { return Ok(()) }; let n: u64 = n.parse()?; if n == 0 { return Ok(()); }
    for o in &mut w.life.organisms { o.atp_uj += (mix(o.id ^ n.wrapping_mul(0xA24B_AED4_963E_E407)) >> 16) as i64 % 20_000; } Ok(())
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

/// Nerve and command but no muscle.
fn silent(o: &Organism) -> bool { o.graph.nodes.len() > 1 && o.expr.muscle <= 0.02 && o.expr.neural > 1e-4 && o.brain.w_reflex[0].iter().chain(o.brain.w_act[0].iter()).any(|x| x.abs() > 1e-4) }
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
    let mut w0 = load(path, mods)?; focus(&mut w0)?; jolt(&mut w0)?;
    for _ in 0..warm.max(1) { w0.step().map_err(E::msg)?; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.tsv"))?);
    writeln!(f, "arm\tkind\tt\tid\talive\tdead\tticks\tfixed\ting\tox\tpaid\ttaken\tstrokes\tbirths\tdenied\tbio\tatp\tsen\tpar\tz\tdepth\tbedf\tsurff\tanchf\tcells\tpath\tway\tnp\tcrowd\tmass\trel\ttemp\town\tdesc\tdbio\tdstrokers\tdborn")?;
    // the bodies of the start, the same in all runs
    let mut g = std::io::BufWriter::new(std::fs::File::create(format!("{out}.start"))?);
    writeln!(g, "id\tgroup\tcell\tparent\tbirth\tgen\tnodes\tplan\tbio\tsen\tmuscle\tneural\tgut\tphoto\tchemo\tadh\tlipid\tmineral\tamp\tact0\tact1\tturn\tcarrier\tstroker\tanch\tsurf\tbed\tland\tz\tdepth\tw00\tw12\tw13\tw15\tcrowd\tsilent\tdens\tinnov")?;
    let nk = kinds.len() as u64;
    let group = |id: u64| (mix(id ^ split.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 20) % nk;
    let mut n0 = vec![0u32; 2562]; for o in &w0.life.organisms { n0[o.cell % 2562] += 1; }
    let mut want: Vec<u64> = Vec::new();
    for o in &w0.life.organisms {
        let c = carrier(o); if !(c || silent(o) || (o.expr.muscle > 0.02 && o.graph.nodes.len() > 1)) { continue; }
        want.push(o.id);
        let e = &w0.env_buf()[o.cell]; let (lo, hi) = ext(o); let b = &o.brain;
        writeln!(g, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{:.1}\t{}", o.id, group(o.id), o.cell, o.parent, o.birth_tick, o.generation, o.nodes, o.graph.nodes.len(), o.biomass, o.senescence_load_ppm(),
            o.expr.muscle, o.expr.neural, o.expr.gut, o.expr.photo, o.expr.chemo, o.expr.adhesion, o.expr.lipid, o.expr.mineral, o.cpg.amplitude, o.action_vec[0], o.action_vec[1], o.cpg.turn, u8::from(c), u8::from(stroker(o)), u8::from(o.sessile_anchored), u8::from(!o.sessile_anchored && e.sea_level_m - hi < 1e-4), u8::from(lo - e.elevation_m < 1e-5), u8::from(o.land.is_some()),
            o.position[2] - e.elevation_m, e.sea_level_m - o.position[2], b.w_reflex[0][0], b.w_reflex[1][2], b.w_reflex[1][3], b.w_reflex[1][5], n0[o.cell % 2562], u8::from(silent(o)), o.live_density_kg_m3(),
            if c || silent(o) { o.genome.loci.iter().map(|l| format!("{}:{}", l.innovation, l.weights.iter().chain(l.neural_cis[0].iter()).chain(l.neural_cis[1].iter()).map(|v| v.to_string()).collect::<Vec<_>>().join(","))).collect::<Vec<_>>().join(";") } else { "-".into() })?;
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
        let still = |kd: &HashMap<u64, K>| -> Vec<u64> { kd.iter().filter(|(_, k)| matches!(k, K::None | K::Price | K::Limp | K::M19 | K::M21)).map(|(i, _)| *i).collect() };
        w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(still(&kd));
        for o in &mut w.life.organisms { if let Some(m) = set_to(kd.get(&o.id)) { o.expr.muscle = m; } }
        let end = *times.last().unwrap(); let (d0, b0) = (w.life.deaths, w.life.births);
        for t in 1..=end {
            w.step().map_err(E::msg)?;
            let mut paid: HashMap<u64, i64> = HashMap::new();
            for x in &w.life.last_step_paid_strokes { *paid.entry(x.org_id).or_default() += x.paid_uj; }
            let mut back = 0i128;
            for o in &mut w.life.organisms { match kd.get(&o.id) {
                Some(K::Price) => { let (p, next) = price_of(o, o.atp_uj, o.stroke_prepaid_uj()); o.set_stroke_prepaid_uj(next);
                    if p > 0 { o.atp_uj -= p; age(o, p); back += p as i128; if let Some(x) = r.get_mut(&o.id) { x.taken += p; } } }
                k @ Some(K::Limp | K::M19 | K::M21) => o.expr.muscle = set_to(k).unwrap_or(0.0),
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
                for o in &mut w.life.organisms { if o.birth_tick + 1 >= w.tick { if let Some(m) = set_to(kd.get(&o.id)) { o.expr.muscle = m; } } }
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

/// Which part of the way earned it? The group swims once and its way is written down. Then the same world runs without strokes and the bodies are
/// put on the recorded height (z), the recorded place (xy) or both (xyz) after every tick; none = nothing is done, free = strokes with the price given back.
/// Only the place is copied: a body carried this way has no speed of its own, so an uptake law that looks at speed gives it nothing.
fn replay(path: &str, mods: &str, ticks: u64, every: u64, out: &str) -> anyhow::Result<()> {
    let mut w0 = load(path, mods)?; focus(&mut w0)?; jolt(&mut w0)?; for _ in 0..8 { w0.step().map_err(E::msg)?; }
    let mut ids: Vec<u64> = w0.life.organisms.iter().filter(|o| stroker(o) && chosen(o) && !o.sessile_anchored).map(|o| o.id).collect(); ids.sort_unstable();
    let info: HashMap<u64, (usize, usize)> = w0.life.organisms.iter().map(|o| (o.id, (o.cell, o.nodes))).collect();
    let mut way: Vec<HashMap<u64, (usize, [f64; 3])>> = Vec::new(); // per tick: cell, x, y, depth below the surface
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "arm\tt\tid\tcell\tnodes\tticks\talive\tfixed\ting\tox\tpaid\tbirths\tpar\tdepth\trel\toff")?;
    for arm in ["paid", "free", "none", "z", "xy", "xyz"] {
        let mut w = w0.clone(); let swim = arm == "paid" || arm == "free";
        if !swim { w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(ids.clone()); }
        #[derive(Default, Clone)] struct P { f0: u64, i0: u64, x0: u64, f: u64, i: u64, x: u64, n: u32, last: u64, paid: i64, births: u32, par: f64, e: u32, depth: f64, rel: f64, off: f64 }
        let mut m: BTreeMap<u64, P> = w.life.organisms.iter().filter(|o| ids.binary_search(&o.id).is_ok()).map(|o| { let x = o.oxidized + o.fermented; (o.id, P { f0: o.fixed, i0: o.ingested, x0: x, f: o.fixed, i: o.ingested, x, ..P::default() }) }).collect();
        for t in 1..=ticks {
            w.step().map_err(E::msg)?;
            let env = w.env_buf().to_vec();
            if arm == "paid" { way.push(w.life.organisms.iter().filter(|o| ids.binary_search(&o.id).is_ok()).map(|o| (o.id, (o.cell, [o.position[0], o.position[1], env[o.cell].sea_level_m - o.position[2]]))).collect()); }
            for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { if let Some(r) = m.get_mut(&p) { r.births += 1; } } }
            let pay: HashMap<u64, i64> = w.life.last_step_paid_strokes.iter().map(|x| (x.org_id, x.paid_uj)).collect();
            for (id, r) in &mut m { r.paid += pay.get(id).copied().unwrap_or(0); }
            for x in w.life.renewal_means() { if let Some(r) = m.get_mut(&x.id) { r.rel += sim_life::renewal::water_renewal_rel(x.speed_ms()); } }
            let (mut back, mut moved) = (0i128, false);
            for o in &mut w.life.organisms { let Some(r) = m.get_mut(&o.id) else { continue };
                if arm == "free" { if let Some(&p) = pay.get(&o.id) { o.atp_uj += p; age(o, -p); back -= p as i128; } }
                if !swim { if let Some(&(c, q)) = way[t as usize - 1].get(&o.id) {
                    let dep = env[o.cell].sea_level_m - o.position[2]; let (side, up) = (arm != "none" && arm != "z", arm == "z" || arm == "xyz");
                    let (nc, d) = (if side { c } else { o.cell }, if up { q[2] } else { dep });
                    if side || up {
                        // no body is put into the bed: at least as high above it as its lowest part needs
                        let low = o.position[2] - ext(o).0; let z = (env[nc].sea_level_m - d).max(env[nc].elevation_m + low);
                        let s = [if side { q[0] - o.position[0] } else { 0.0 }, if side { q[1] - o.position[1] } else { 0.0 }, z - o.position[2]];
                        for k in 0..3 { o.position[k] += s[k]; } if !o.mechanics.pos.is_empty() { o.mechanics.translate(s); }
                        if nc != o.cell { o.cell = nc; moved = true; } r.off += n3(s);
                    } } }
            }
            w.life.spent_uj += back; if moved { w.life.organisms.sort_unstable_by_key(|o| (o.cell, o.id)); }
            for (i, o) in w.life.organisms.iter().enumerate() { let Some(r) = m.get_mut(&o.id) else { continue };
                r.n += 1; r.last = t; r.f = o.fixed; r.i = o.ingested; r.x = o.oxidized + o.fermented; r.depth += env[o.cell].sea_level_m - o.position[2];
                if w.tick % 8 == 0 { r.par += w.life.organism_local_par_3d(i, w.env_buf()); r.e += 1; } }
            if t % every == 0 { for (id, r) in &m { let n = f64::from(r.n.max(1)); writeln!(f, "{arm}\t{t}\t{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.4}\t{:.4}\t{:.4}", info[id].0, info[id].1, r.n, u8::from(r.last == t), r.f - r.f0, r.i - r.i0, r.x - r.x0, r.paid, r.births, r.par / f64::from(r.e.max(1)), r.depth / n, r.rel / n, 1000.0 * r.off / n)?; } }
        }
        println!("{out} {arm} done, bodies {}", w.life.organisms.len());
    }
    Ok(())
}

/// Muscle changes the law of motion of a body without any stroke. The same world twice, nobody strokes: once as it is, once with muscle 0 in the bodies that
/// have it (more than 0.02) and 0.03 in those that have none. Bodies of at least two parts, free at the start.
fn sink(path: &str, ticks: u64, out: &str) -> anyhow::Result<()> {
    let mut w0 = load(path, "none")?; for _ in 0..8 { w0.step().map_err(E::msg)?; }
    w0.life.disable_actuator_strokes_diag = true;
    let had: HashMap<u64, bool> = w0.life.organisms.iter().filter(|o| o.nodes > 1 && !o.sessile_anchored && o.land.is_none()).map(|o| (o.id, o.expr.muscle > 0.02)).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "arm\tid\thad\tcell\tnodes\tdens\tmid0\tticks\tmid\tvz\tvz2\tfixed\tox\tdepth\tdepth0\tpar")?;
    for arm in 0..2 {
        let mut w = w0.clone();
        let set = |w: &mut World| { if arm == 1 { for o in &mut w.life.organisms { if let Some(&h) = had.get(&o.id) { o.expr.muscle = if h { 0.0 } else { 0.03 }; } } } };
        set(&mut w);
        #[derive(Clone)] struct Q { had: bool, cell: usize, nodes: usize, dens: f64, mid0: bool, d0: f64, f0: u64, x0: u64, f: u64, x: u64, n: u32, mid: u32, v: f64, v2: f64, d: f64, par: f64, e: u32 }
        let place = |w: &World, o: &Organism| { let e = &w.env_buf()[o.cell]; let (lo, hi) = ext(o); (lo - e.elevation_m > 0.02 && e.sea_level_m - hi > 0.02, e.sea_level_m - o.position[2]) };
        let mut m: BTreeMap<u64, Q> = w.life.organisms.iter().filter(|o| had.contains_key(&o.id)).map(|o| { let (mid, d) = place(&w, o); (o.id, Q { had: had[&o.id], cell: o.cell, nodes: o.nodes, dens: o.live_density_kg_m3(), mid0: mid, d0: d, f0: o.fixed, x0: o.oxidized + o.fermented, f: o.fixed, x: o.oxidized + o.fermented, n: 0, mid: 0, v: 0.0, v2: 0.0, d: 0.0, par: 0.0, e: 0 }) }).collect();
        for _ in 0..ticks {
            w.step().map_err(E::msg)?; set(&mut w);
            for (i, o) in w.life.organisms.iter().enumerate() { let Some(q) = m.get_mut(&o.id) else { continue }; let (mid, d) = place(&w, o);
                q.n += 1; q.f = o.fixed; q.x = o.oxidized + o.fermented; q.d += d;
                if mid && o.step_vel_ms[2].is_finite() { q.mid += 1; q.v += o.step_vel_ms[2]; q.v2 += o.step_vel_ms[2].abs(); }
                if w.tick % 8 == 0 { q.par += w.life.organism_local_par_3d(i, w.env_buf()); q.e += 1; } }
        }
        for (id, q) in &m { let n = f64::from(q.n.max(1)); let k = f64::from(q.mid.max(1)); writeln!(f, "{arm}\t{id}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{}\t{:.4}\t{:.4}\t{:.5}", u8::from(q.had), q.cell, q.nodes, q.dens, u8::from(q.mid0), q.n, q.mid, q.v / k, q.v2 / k, q.f - q.f0, q.x - q.x0, q.d / n, q.d0, q.par / f64::from(q.e.max(1)))?; }
    }
    println!("{out} done"); Ok(())
}

/// Who takes the light from the swimmers? Bodies end by the engine's old-age rule, 16 ticks later the light at the swimmers that are left is read:
/// nobody ends, all others of their cells end (others), or all swimmers of the cell but one (kinN keeps the Nth). Small world advised (FOCUS).
fn shade(path: &str, out: &str) -> anyhow::Result<()> {
    let mut w0 = load(path, "none")?; focus(&mut w0)?; for _ in 0..8 { w0.step().map_err(E::msg)?; }
    let mut home: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    for o in &w0.life.organisms { if stroker(o) && chosen(o) { home.entry(o.cell).or_default().push(o.id); } }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?); writeln!(f, "arm\tid\tcell\tpar\tdepth\tcrowd")?;
    let most = home.values().map(Vec::len).max().unwrap_or(0);
    let mut arms: Vec<(String, Box<dyn Fn(&Organism) -> bool>)> = vec![("nobody".into(), Box::new(|_: &Organism| false))];
    let h = home.clone(); arms.push(("others".into(), Box::new(move |o: &Organism| h.get(&o.cell).is_some_and(|v| !v.contains(&o.id)))));
    for n in 0..most { let h = home.clone(); arms.push((format!("kin{n}"), Box::new(move |o: &Organism| h.get(&o.cell).is_some_and(|v| v.contains(&o.id) && v[n % v.len()] != o.id)))); }
    for (name, ends) in &arms {
        let mut w = w0.clone(); for o in &mut w.life.organisms { if ends(o) { o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX); } }
        for _ in 0..16 { w.step().map_err(E::msg)?; }
        let mut n: HashMap<usize, u32> = HashMap::new(); for o in &w.life.organisms { *n.entry(o.cell).or_default() += 1; }
        for (i, o) in w.life.organisms.iter().enumerate() { if home.values().any(|v| v.contains(&o.id)) {
            writeln!(f, "{name}\t{}\t{}\t{:.5}\t{:.4}\t{}", o.id, o.cell, w.life.organism_local_par_3d(i, w.env_buf()), w.env_buf()[o.cell].sea_level_m - o.position[2], n[&o.cell])?; } }
    }
    Ok(())
}

/// The whole world under one treatment. One line every EVERY ticks. 
fn forward(path: &str, k: K, ticks: u64, every: u64, out: &str) -> anyhow::Result<()> {
    let mut w = load(path, "none")?; focus(&mut w)?; jolt(&mut w)?;
    if matches!(k, K::None | K::Price | K::Limp | K::M21) { w.life.disable_actuator_strokes_diag = true; }
    let mut start: Vec<u64> = w.life.organisms.iter().filter(|o| chosen(o)).map(|o| o.id).collect(); start.sort_unstable();
    let mut root: HashMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, if chosen(o) { o.id } else { 0 })).collect();
    // the stock: nerve and command but no muscle at the start, and all they bear
    let mut stock: std::collections::HashSet<u64> = w.life.organisms.iter().filter(|o| silent(o)).map(|o| o.id).collect(); let stock0 = stock.len();
    // m21: no strokes and at least muscle 0.021 in every body of several parts; limp: no strokes and no muscle in any
    let level = |w: &mut World| for o in &mut w.life.organisms { if o.nodes > 1 { match k { K::Limp => o.expr.muscle = 0.0, K::M21 => o.expr.muscle = o.expr.muscle.max(0.021), _ => {} } } };
    level(&mut w);
    let mut f = std::fs::File::create(out)?;
    writeln!(f, "tick\tbodies\tbiomass\tstrokers\tseries_strokers\tcarriers\tfamily\tfamily_carriers\tfamily_bio\tstart_alive\tborn\tdied\tpaid\tstrokes\tstock_start\tstock\tfounders")?;
    let (mut born, mut paid, mut ns) = (0u64, 0i64, 0u64); let end = w.tick + ticks;
    loop {
        if (end - w.tick) % every == 0 {
            let mut c = [0u64; 8]; let mut bio = 0i64; let mut tot = 0i64; let mut fo: BTreeMap<u64, u32> = BTreeMap::new();
            for o in &w.life.organisms { let fam = root.get(&o.id).copied().unwrap_or(0) != 0; tot += o.biomass;
                c[0] += u64::from(stroker(o)); c[1] += u64::from(stroker(o) && o.nodes > 2 && !o.sessile_anchored); c[2] += u64::from(carrier(o)); c[3] += u64::from(fam); c[4] += u64::from(fam && carrier(o)); if fam { bio += o.biomass; *fo.entry(root[&o.id]).or_default() += 1; } c[5] += u64::from(start.binary_search(&o.id).is_ok()); }
            writeln!(f, "{}\t{}\t{tot}\t{}\t{}\t{}\t{}\t{}\t{bio}\t{}\t{born}\t{}\t{paid}\t{ns}\t{stock0}\t{}\t{}", w.tick, w.life.organisms.len(), c[0], c[1], c[2], c[3], c[4], c[5], start.len() as u64 + born - c[3], w.life.organisms.iter().filter(|o| stock.contains(&o.id)).count(), fo.iter().map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>().join(" "))?; f.flush()?;
        }
        if w.tick >= end { break; }
        w.step().map_err(E::msg)?;
        for x in &w.life.last_step_births { let a = root.get(&x.parent_a).copied().unwrap_or(0); root.insert(x.child_id, a); if stock.contains(&x.parent_a) { stock.insert(x.child_id); } born += u64::from(a != 0); }
        let p: HashMap<u64, i64> = w.life.last_step_paid_strokes.iter().map(|x| (x.org_id, x.paid_uj)).collect();
        ns += p.len() as u64; paid += p.values().sum::<i64>();
        level(&mut w); let mut back = 0i128;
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
        "sink" => sink(&a[2], a[3].parse()?, &a[4]),
        "shade" => shade(&a[2], &a[3]),
        "replay" => replay(&a[2], &a[3], a[4].parse()?, a[5].parse()?, &a[6]),
        "forward" => forward(&a[2], kind(&a[3])?, a[4].parse()?, a[5].parse()?, &a[6]),
        _ => anyhow::bail!("mode"),
    }
}
