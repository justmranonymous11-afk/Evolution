// Study program: who the strokers of a wave were and how the group ended. Runs a world untouched and writes down every birth, every end of a
// life and, every 256 ticks, the bodies. Not part of the engine. Read with an_who.py.
use sim_life::brain::PredictiveForebrain;
use sim_life::development::{develop, express, mutate_detailed, MutationKind};
use sim_life::{ActuatorMaskDiag, Organism, PhysicsProfile};
use sim_world::World;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::rc::Rc;
use world_server::history::{pack, unpack};

const DT: f64 = 1.0 / 32.0;
const SEG: u64 = 4096;
const SNAP: u64 = 256;

fn low_z(o: &Organism) -> f64 {
    if o.mechanics.pos.is_empty() { o.position[2] - o.root_r_p_fast() }
    else { o.mechanics.pos.iter().zip(&o.mechanics.radii).map(|(p, r)| p[2] - r).fold(f64::INFINITY, f64::min) }
}
fn high_z(o: &Organism) -> f64 {
    if o.mechanics.pos.is_empty() { o.position[2] + o.root_r_p_fast() }
    else { o.mechanics.pos.iter().zip(&o.mechanics.radii).map(|(p, r)| p[2] + r).fold(f64::NEG_INFINITY, f64::max) }
}
fn drive_row(b: &PredictiveForebrain) -> bool { b.w_reflex[0].iter().chain(b.w_act[0].iter()).any(|x| x.abs() > 1e-4) }

/// What the genes alone give: the grown body, its tissues and the command at rest.
#[derive(Clone, Default)]
struct Genes { nodes: u8, cls: u8, muscle: f32, neural: f32, gut: f32, photo: f32, adh: f32, lipid: f32, mineral: f32, amp: f32, w0: [f32; 8], act0: f32, w1: [f32; 8], loci: u8 }
/// cls bits: 1 at least 3 parts, 2 muscle, 4 nerve, 8 a drive weight, 16 amplitude at rest above 0.02, 32 all of them (a carrier).
fn genes(g: &protocol::Genome) -> Genes {
    let e = express(g);
    let n = develop(g, 1.0, 0.0).nodes.len();
    let b = PredictiveForebrain::from_genome(g);
    let cmd = (f64::from(b.w_reflex[0][0]) + 0.5 * f64::from(b.w_reflex[0][1])).tanh().abs();
    let amp = (2.5 * cmd * (16.0 * e.neural.max(0.0)).tanh()).tanh();
    let mut c = u8::from(n >= 3) | u8::from(e.muscle > 0.02) << 1 | u8::from(e.neural > 1e-4) << 2 | u8::from(drive_row(&b)) << 3 | u8::from(amp > 0.02) << 4;
    if c == 31 { c |= 32; }
    Genes { nodes: n.min(255) as u8, cls: c, muscle: e.muscle as f32, neural: e.neural as f32, gut: e.gut as f32, photo: e.photo as f32, adh: e.adhesion as f32, lipid: e.lipid as f32, mineral: e.mineral as f32,
        amp: amp as f32, w0: b.w_reflex[0], act0: b.w_act[0].iter().fold(0.0f32, |a, x| a.max(x.abs())), w1: b.w_reflex[1], loci: g.loci.len() as u8 }
}
/// The chain of the series (swim_parts.strokes) at this moment.
fn strokes(o: &Organism) -> bool {
    o.nodes >= 3 && !o.sessile_anchored && o.land.is_none() && o.expr.muscle > 0.02 && o.expr.neural > 1e-4 && drive_row(&o.brain.forebrain) && o.cpg.amplitude > 0.02
}

#[derive(Default)]
struct Out(Vec<u8>);
impl Out {
    fn u32(&mut self, x: u64) { self.0.extend_from_slice(&(x.min(u64::from(u32::MAX)) as u32).to_le_bytes()); }
    fn u16(&mut self, x: usize) { self.0.extend_from_slice(&(x.min(65535) as u16).to_le_bytes()); }
    fn u8(&mut self, x: u8) { self.0.push(x); }
    fn f(&mut self, x: f64) { self.0.extend_from_slice(&(x as f32).to_le_bytes()); }
}
fn put_genes(o: &mut Out, g: &Genes) {
    for x in [g.muscle, g.neural, g.gut, g.photo, g.adh, g.lipid, g.mineral, g.amp, g.act0] { o.f(f64::from(x)); }
    for x in g.w0.iter().chain(&g.w1) { o.f(f64::from(*x)); }
    o.u8(g.nodes); o.u8(g.cls); o.u8(g.loci); o.u8(0);
}

/// Sums over one window for a body that has muscle.
#[derive(Clone, Default)]
struct Acc { n: u32, amp: f64, a0: f64, a0q: f64, a1: f64, path: f64, on: u32, strokes: u32, paid: i64, denied: u32, neg: u32 }
#[derive(Clone, Default)]
struct Last { cell: usize, nodes: usize, bio: i64, atp: i64, sen: f64, anch: bool, land: bool, birth: u64, cls: u8, stroke: bool }

fn kind_no(k: MutationKind) -> u8 {
    match k { MutationKind::None => 0, MutationKind::SomaticPoint => 1, MutationKind::NeuralCis => 2, MutationKind::LocusDuplication => 3, MutationKind::LocusPruning => 4, MutationKind::SurfaceMotif => 5, MutationKind::PigmentOrHorizon => 6 }
}

fn snap(w: &World, full: bool, acc: &mut HashMap<u64, Acc>, gs: &HashMap<u64, (Rc<protocol::Genome>, Genes)>, out: &mut Out, drv: &mut dyn Write) -> anyhow::Result<[usize; 3]> {
    let (mut ns, mut nc, mut both) = (0, 0, 0);
    for o in &w.life.organisms {
        let g = &gs[&o.id].1;
        let s = strokes(o);
        ns += usize::from(s); nc += usize::from(g.cls & 32 != 0); both += usize::from(s && g.cls & 32 != 0);
        let part = o.expr.muscle > 0.02 && (o.expr.neural > 1e-4 || g.cls & 8 != 0);
        if !full && !part && !s { continue; } // its sums run on to the next full row
        let a = acc.remove(&o.id).unwrap_or_default();
        let e = &w.env_buf()[o.cell];
        let bed = low_z(o) - e.elevation_m < 1e-4;
        let surf = e.sea_level_m - high_z(o) < 1e-4;
        let place: u8 = if o.land.is_some() || e.elevation_m >= e.sea_level_m { 4 } else if o.sessile_anchored { 3 } else if surf && !bed { 0 } else if bed { 1 } else { 2 };
        let (rho, r) = o.live_density_and_radius_m();
        out.u32(w.tick); out.u32(o.id); out.u32(w.tick - o.birth_tick); out.u16(o.cell); out.u8(o.nodes.min(255) as u8); out.u8(place);
        out.u8(g.cls); out.u8(u8::from(s) | u8::from(o.is_live_bite_eligible()) << 1 | u8::from(o.is_senescent()) << 2 | u8::from(full) << 3 | u8::from(surf && bed) << 4); out.u16(a.n as usize);
        let n = f64::from(a.n.max(1));
        let m = a.a0 / n;
        for x in [o.position[0], o.position[1], o.position[2] - e.elevation_m, e.sea_level_m - o.position[2], o.biomass as f64, o.atp_uj as f64, o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64, o.damage,
            rho, r, o.expr.muscle, o.expr.neural, o.fixed as f64, o.ingested as f64, (o.oxidized + o.fermented) as f64, o.cpg.amplitude, o.action_vec[0], o.action_vec[1], o.brain.last_sense.reserves,
            a.amp / n, m, (a.a0q / n - m * m).max(0.0).sqrt(), a.a1 / n, a.path, a.paid as f64] { out.f(x); }
        out.u16(a.on as usize); out.u16(a.strokes as usize); out.u16(a.denied as usize); out.u16(a.neg as usize);
        if s {
            let b = &o.brain.forebrain; let t = &b.s_last;
            let u = [1.0, 1.0 - o.brain.last_sense.reserves.clamp(0.0, 1.0), (t[6] + t[8]) - (t[5] + t[7]), b.optomotor_int, t[10] - t[9], (2.5 * o.brain.last_sense.chemicals[2]).tanh(), t[15], t[13]];
            let z: f64 = b.w_act[0].iter().zip(&b.z).map(|(x, y)| f64::from(*x) * y).sum();
            writeln!(drv, "{}\t{}\t{}\t{z:.4}\t{:.4}\t{}", w.tick, o.id, (0..8).map(|k| format!("{:.4}", f64::from(b.w_reflex[0][k]) * u[k])).collect::<Vec<_>>().join("\t"), o.action_vec[0], b.w_reflex[0].iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join("\t"))?;
        }
    }
    if full { acc.clear(); }
    Ok([ns, nc, both])
}

fn env_out(w: &World, out: &mut Out) {
    let mut n = vec![0u32; w.env_buf().len()];
    for o in &w.life.organisms { n[o.cell] += 1; }
    for (c, e) in w.env_buf().iter().enumerate().take(2562) {
        out.u32(w.tick); out.u32(c as u64);
        for x in [e.elevation_m, e.sea_level_m, e.temperature_k, e.par, e.current_uv[0], e.current_uv[1], e.local_np_norm, e.local_o2_norm, e.local_co2_umol as f64, f64::from(n[c]), w.life.bed_detritus(c) as f64] { out.f(x); }
    }
}

/// CHECK ticks: the state hash is printed there, to compare with stored worlds of the same run.
fn follow(seed: u64, profile: &str, rate: f64, until: u64, out: &str, check: &[u64]) -> anyhow::Result<()> {
    std::fs::create_dir_all(out)?;
    let p: PhysicsProfile = profile.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
    // go on from the last stored end of a segment; the rate is part of the state
    let t = (0..=until / SEG).rev().map(|k| k * SEG).find(|t| std::path::Path::new(&format!("{out}/ck_{t:06}.gnsz")).exists());
    let mut w = if let Some(t) = t { unpack(&std::fs::read(format!("{out}/ck_{t:06}.gnsz"))?)? } else {
        let mut w = World::new_with_profile(seed, p).map_err(anyhow::Error::msg)?; w.life.mutation_rate = rate; w };
    anyhow::ensure!(w.seed == seed && w.life.mutation_rate == rate, "seed or rate");
    println!("start tick {} rate {} switches {:?}", w.tick, w.life.mutation_rate, w.life.physics_switches());
    w.life.track_ecology_ledger = true;
    w.life.track_stroke_telemetry = true;
    let mut gs: HashMap<u64, (Rc<protocol::Genome>, Genes)> = w.life.organisms.iter().map(|o| (o.id, (o.genome.as_ref(), o.id))).map(|(id, (g, _))| (id, (Rc::new(g.clone()), genes(g))))
        .chain(w.life.spores.iter().map(|s| (s.id, (Rc::new(s.genome.clone()), genes(&s.genome))))).collect();
    let last_of = |o: &Organism, gs: &HashMap<u64, (Rc<protocol::Genome>, Genes)>| Last { cell: o.cell, nodes: o.nodes, bio: o.biomass, atp: o.atp_uj, sen: o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64, anch: o.sessile_anchored, land: o.land.is_some(), birth: o.birth_tick, cls: gs.get(&o.id).map_or(0, |g| g.1.cls), stroke: strokes(o) };
    let mut last: HashMap<u64, Last> = w.life.organisms.iter().map(|o| (o.id, last_of(o, &gs))).collect();
    let mut acc: HashMap<u64, Acc> = HashMap::new();
    let clock = std::time::Instant::now();
    while w.tick < until {
        let t0 = w.tick;
        let t1 = (t0 / SEG + 1) * SEG;
        let (mut births, mut snaps, mut envs) = (Out::default(), Out::default(), Out::default());
        let mut fates = std::io::BufWriter::new(std::fs::File::create(format!("{out}/fates_{t0:06}.tsv"))?);
        let mut news = std::io::BufWriter::new(std::fs::File::create(format!("{out}/news_{t0:06}.txt"))?);
        let mut drv = std::io::BufWriter::new(std::fs::File::create(format!("{out}/drive_{t0:06}.tsv"))?);
        let (mut rec_ok, mut rec_bad, mut changed, mut unknown) = (0u32, 0u32, 0u32, 0u32);
        if t0 == 0 { snap(&w, true, &mut acc, &gs, &mut snaps, &mut drv)?; env_out(&w, &mut envs); } // later segments begin where the last one wrote its bodies
        while w.tick < t1.min(until) {
            w.step().map_err(anyhow::Error::msg)?;
            let tick = w.tick;
            let l = &w.life;
            for id in &l.last_step_cap_denied { if tick % 8 == 0 { acc.entry(*id).or_default().denied += 1; } }
            for s in &l.last_step_paid_strokes { let a = acc.entry(s.org_id).or_default(); a.strokes += 1; a.paid += s.paid_uj; }
            for o in &l.organisms {
                if o.nodes < 2 || o.expr.muscle <= 0.02 || o.land.is_some() { continue; }
                let a = acc.entry(o.id).or_default();
                a.n += 1; a.amp += o.cpg.amplitude; a.a0 += o.action_vec[0]; a.a0q += o.action_vec[0] * o.action_vec[0]; a.a1 += o.action_vec[1]; a.neg += u32::from(o.action_vec[0] < 0.0);
                a.on += u32::from(o.cpg.amplitude > 0.02 && !o.sessile_anchored); if o.active_speed_ms.is_finite() { a.path += o.active_speed_ms * DT; }
            }
            if !l.last_step_births.is_empty() {
                let at: HashMap<u64, usize> = l.organisms.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
                for b in &l.last_step_births {
                    let Some(ci) = at.get(&b.child_id) else { unknown += 1; writeln!(fates, "{tick}\t{}\t99\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0", b.child_id)?; continue; };
                    let child = &l.organisms[*ci];
                    let gen_of = |id: u64| -> Option<Rc<protocol::Genome>> { if id == 0 { None } else { at.get(&id).map(|i| { let g = &l.organisms[*i].genome; match gs.get(&id) { Some(x) if *x.0 == **g => x.0.clone(), _ => Rc::new((**g).clone()) } }).or_else(|| gs.get(&id).map(|x| x.0.clone())) } };
                    let (Some(ga), gb) = (gen_of(b.parent_a), gen_of(b.parent_b)) else { unknown += 1; continue; };
                    let mut before = match &gb { Some(gb) => ga.crossover_with_options(gb, w.seed, tick - 1, b.child_id, l.enable_intralocus_recomb), None => (*ga).clone() };
                    let mut again = before.clone();
                    let mut kind = if b.mutated { mutate_detailed(&mut again, w.seed, tick - 1, b.child_id, 1.0) } else { MutationKind::None };
                    let mut ok = again == *child.genome;
                    if !ok { // the engine may count the tick after the step
                        let b2 = match &gb { Some(gb) => ga.crossover_with_options(gb, w.seed, tick, b.child_id, l.enable_intralocus_recomb), None => (*ga).clone() };
                        let mut a2 = b2.clone(); let k2 = if b.mutated { mutate_detailed(&mut a2, w.seed, tick, b.child_id, 1.0) } else { MutationKind::None };
                        if a2 == *child.genome { ok = true; before = b2; kind = k2; }
                    }
                    if ok { rec_ok += 1; } else { rec_bad += 1; }
                    let gc = genes(&child.genome);
                    let pheno = |id: u64, g: &Rc<protocol::Genome>| match gs.get(&id) { Some(x) if x.0 == *g => x.1.clone(), _ => genes(g) };
                    let pa = pheno(b.parent_a, &ga);
                    let pb = gb.as_ref().map(|g| pheno(b.parent_b, g)).unwrap_or_default();
                    let px = if !ok { Genes::default() } else if !b.mutated { gc.clone() } else if gb.is_none() { pa.clone() } else { genes(&before) };
                    births.u32(tick); births.u32(b.child_id); births.u32(b.parent_a); births.u32(b.parent_b); births.u32(u64::from(child.generation)); births.u16(child.cell);
                    births.u8(if b.mutated { kind_no(kind).max(1) } else { 0 }); births.u8(u8::from(ok)); births.f(b.mass_a as f64); births.f(b.mass_b as f64);
                    for g in [&gc, &pa, &pb, &px] { put_genes(&mut births, g); }
                    if (gc.cls ^ pa.cls) & 32 != 0 || (gb.is_some() && (gc.cls ^ pb.cls) & 32 != 0) {
                        writeln!(news, "{tick}\t{}\t{}\t{}\t{:?}\tok {ok}\tcls {} {} {} {}\tC {:?}\tA {:?}\tB {:?}", b.child_id, b.parent_a, b.parent_b, kind, gc.cls, pa.cls, pb.cls, px.cls,
                            child.genome.loci.iter().map(|x| (x.innovation, x.weights, x.neural_cis, x.neural_flip_mask)).collect::<Vec<_>>(), ga.loci.iter().map(|x| (x.innovation, x.weights, x.neural_cis, x.neural_flip_mask)).collect::<Vec<_>>(),
                            gb.as_ref().map(|g| g.loci.iter().map(|x| (x.innovation, x.weights, x.neural_cis, x.neural_flip_mask)).collect::<Vec<_>>()))?;
                    }
                    gs.insert(b.child_id, (Rc::new((*child.genome).clone()), gc));
                }
            }
            if tick % 8 == 0 || l.organisms.len() != last.len() || !l.last_step_births.is_empty() {
                let now: HashSet<u64> = l.organisms.iter().map(|o| o.id).collect();
                let gone: Vec<u64> = { let mut g: Vec<u64> = last.keys().filter(|id| !now.contains(id)).copied().collect(); g.sort_unstable(); g };
                if !gone.is_empty() {
                    let sp: HashSet<u64> = l.spores.iter().rev().take(4000 + gone.len()).map(|s| s.id).collect();
                    let dr: HashMap<u64, u8> = l.recent_deaths.iter().rev().take(4000 + gone.len()).chain(l.pending_deaths.iter()).map(|d| (d.id, 10 + d.cause as u8)).collect();
                    for id in gone {
                        let x = last.remove(&id).unwrap();
                        let f = if sp.contains(&id) { 2 } else { dr.get(&id).copied().unwrap_or(1) };
                        writeln!(fates, "{tick}\t{id}\t{f}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}", x.birth, x.cell, x.nodes, x.bio, x.sen, x.atp, u8::from(x.anch), u8::from(x.land), x.cls, u8::from(x.stroke))?;
                        if f != 2 { gs.remove(&id); }
                    }
                }
                for o in &l.organisms {
                    if !gs.contains_key(&o.id) { unknown += 1; gs.insert(o.id, (Rc::new((*o.genome).clone()), genes(&o.genome))); }
                    if !last.contains_key(&o.id) && o.birth_tick + 8 < tick { // out of a spore
                        writeln!(fates, "{tick}\t{}\t3\t{}\t{}\t{}\t{}\t0\t0\t0\t0\t{}\t0", o.id, o.birth_tick, o.cell, o.nodes, o.biomass, gs[&o.id].1.cls)?;
                    }
                    last.insert(o.id, last_of(o, &gs));
                }
            }
            if tick % SNAP == 0 {
                for o in &w.life.organisms { // genes can change in life (carried by a virus)
                    if *gs[&o.id].0 != *o.genome { changed += 1; let g = genes(&o.genome); let c0 = gs[&o.id].1.cls; writeln!(fates, "{tick}\t{}\t4\t{}\t{}\t{}\t{}\t0\t{c0}\t0\t0\t{}\t{}", o.id, o.birth_tick, o.cell, o.nodes, o.biomass, g.cls, u8::from(strokes(o)))?; gs.insert(o.id, (Rc::new((*o.genome).clone()), g)); }
                }
                let n = snap(&w, tick % (2 * SNAP) == 0, &mut acc, &gs, &mut snaps, &mut drv)?;
                if tick % (2 * SNAP) == 0 { env_out(&w, &mut envs); }
                if tick % 1024 == 0 { println!("{tick}\tbodies {}\tstrokers {}\tcarriers {}\tboth {}\tbirths {}\tsec {:.0}", w.life.organisms.len(), n[0], n[1], n[2], w.life.births, clock.elapsed().as_secs_f64()); }
            }
            if check.contains(&tick) {
                println!("state {tick} hash {}", w.hash().map_err(anyhow::Error::msg)?);
            }
        }
        std::fs::write(format!("{out}/births_{t0:06}.bin"), &births.0)?; std::fs::write(format!("{out}/snap_{t0:06}.bin"), &snaps.0)?; std::fs::write(format!("{out}/env_{t0:06}.bin"), &envs.0)?;
        fates.flush()?; news.flush()?; drv.flush()?;
        println!("segment {t0}..{} rebuilt children ok {rec_ok} not {rec_bad} genes changed in life {changed} unknown {unknown}", w.tick);
        let (_, z) = pack(&w)?;
        std::fs::write(format!("{out}/tmp.gnsz"), z)?; std::fs::rename(format!("{out}/tmp.gnsz"), format!("{out}/ck_{:06}.gnsz", w.tick))?;
        if t0 > 0 { let _ = std::fs::remove_file(format!("{out}/ck_{t0:06}.gnsz")); }
    }
    println!("END {}", w.tick);
    Ok(())
}

/// The same state twice for TICKS ticks: as it is, and with all strokes stopped. How far a stroker goes because of its strokes.
fn far(path: &str, ticks: u64, out: &str) -> anyhow::Result<()> {
    let w0 = unpack(&std::fs::read(path)?)?;
    let ids: Vec<u64> = w0.life.organisms.iter().filter(|o| strokes(o)).map(|o| o.id).collect();
    println!("{path} tick {} strokers {} rate {}", w0.tick, ids.len(), w0.life.mutation_rate);
    #[derive(Clone, Default)]
    struct R { p: Vec<[f64; 3]>, path: f64, v: [f64; 3], paid: i64, cells: u32, c: usize, lost: bool }
    let run = |still: bool| -> anyhow::Result<HashMap<u64, R>> {
        let mut w = w0.clone();
        w.life.track_stroke_telemetry = true;
        if still { w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(ids.clone()); }
        let mut m: HashMap<u64, R> = ids.iter().map(|i| (*i, R::default())).collect();
        for o in &w.life.organisms { if let Some(r) = m.get_mut(&o.id) { r.c = o.cell; } }
        for k in 1..=ticks {
            w.step().map_err(anyhow::Error::msg)?;
            for s in &w.life.last_step_paid_strokes { if let Some(r) = m.get_mut(&s.org_id) { r.paid += s.paid_uj; } }
            for o in &w.life.organisms { if let Some(r) = m.get_mut(&o.id) {
                if o.active_speed_ms.is_finite() { r.path += o.active_speed_ms * DT; }
                for d in 0..3 { if o.step_vel_ms[d].is_finite() { r.v[d] += o.step_vel_ms[d] * DT; } }
                if o.cell != r.c { r.c = o.cell; r.cells += 1; }
                if k % 32 == 0 { let v = r.v; r.p.push(v); }
            } }
        }
        for r in m.values_mut() { r.lost = (r.p.len() as u64) < ticks / 32; }
        Ok(m)
    };
    let (a, b) = (run(false)?, run(true)?);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "id\tnodes\tcell\tmuscle\tneural\tamp\ta0\tpath\tpath_still\tpaid\tgo\tgo_still\tapart\tup\tcells\tlost")?;
    for o in w0.life.organisms.iter().filter(|o| strokes(o)) {
        let (x, y) = (&a[&o.id], &b[&o.id]);
        let d = |p: [f64; 3], q: [f64; 3]| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
        writeln!(f, "{}\t{}\t{}\t{:.5}\t{:.5}\t{:.4}\t{:.4}\t{:.6}\t{:.6}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}", o.id, o.nodes, o.cell, o.expr.muscle, o.expr.neural, o.cpg.amplitude, o.action_vec[0], x.path, y.path, x.paid, d(x.v, [0.0; 3]), d(y.v, [0.0; 3]), d(x.v, y.v), x.v[2] - y.v[2], x.cells, u8::from(x.lost || y.lost))?;
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "follow" => { let check: Vec<u64> = a[7..].iter().map(|x| x.parse()).collect::<Result<_, _>>()?; follow(a[2].parse()?, &a[3], a[4].parse()?, a[5].parse()?, &a[6], &check) }
        "far" => far(&a[2], a[3].parse()?, &a[4]),
        "cells" => { // place of every cell on the globe and its neighbours
            let g = sim_life::sphere::sphere();
            for (c, p) in g.pos.iter().enumerate() { let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt(); println!("{c}\t{:.2}\t{:.2}\t{}", (p[2] / r).asin().to_degrees(), p[1].atan2(p[0]).to_degrees(), g.neighbors[c].iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")); }
            Ok(())
        }
        "genome" => { // genes of single bodies of a stored world
            let w = unpack(&std::fs::read(&a[2])?)?;
            for id in &a[3..] { let id: u64 = id.parse()?; if let Some(o) = w.life.organisms.iter().find(|o| o.id == id) {
                println!("id {id} tick {} cell {} nodes {} muscle {:.4} nerve {:.4} gut {:.4} photo {:.4}", w.tick, o.cell, o.nodes, o.expr.muscle, o.expr.neural, o.expr.gut, o.expr.photo);
                for l in &o.genome.loci { println!("  {:?}", (l.innovation, l.weights, l.neural_cis, l.neural_flip_mask)); }
                println!("  w0 {:?}\n  act0 {:?}", o.brain.forebrain.w_reflex[0], o.brain.forebrain.w_act[0]);
            } }
            Ok(())
        }
        "hash" => { for f in &a[2..] { let w = unpack(&std::fs::read(f)?)?; println!("{f} tick {} rate {} hash {}", w.tick, w.life.mutation_rate, w.hash().map_err(anyhow::Error::msg)?); } Ok(()) }
        x => anyhow::bail!("unknown {x}"),
    }
}
