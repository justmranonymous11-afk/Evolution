// Throwaway study program (heredity, development, population limit). Not part of the engine.
use rayon::prelude::*;
use sim_life::brain::{PredictiveForebrain, SegmentCpg};
use sim_life::development::{develop, express, mutate_detailed};
use sim_life::mechanics::Mechanics;
use sim_life::{diag_swim_probe_r2, taxis_assay_cohort_full_r2, Organism, PhysicsProfile, TaxisTransferMode, TaxisWorldSettings};
use sim_world::World;
use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use world_server::history::unpack;

fn load(path: &str, profile: Option<&String>) -> anyhow::Result<World> {
    let mut w = unpack(&std::fs::read(path)?)?;
    if let Some(p) = profile.filter(|p| *p != "none") {
        let p: PhysicsProfile = p.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
        w.apply_physics_profile(p).map_err(anyhow::Error::msg)?;
    }
    Ok(w)
}

/// One organism through the gate's swim assay (same call as the gate, cohort of one).
fn solo(o: &Organism, s: &TaxisWorldSettings, seed: u64, mode: TaxisTransferMode) -> (f64, f64) {
    let one = std::slice::from_ref(o);
    let (d, _) = taxis_assay_cohort_full_r2(one, 0, &[0], seed, 1.0, 0.04, 0.04, 1.0, 1.0, mode, true, true, 0.0,
        s.use_prepaid_stroke_escrow, s.disable_fixed_rollout_candidates, s.use_funded_target_slew, s.use_settled_interoception);
    (d.v_ratio, d.taxis_gain)
}

/// Forced full nerve drive with ample ATP: what body and muscle alone can do. (path v_ratio, net v_ratio, ATP % of upkeep)
fn forced(o: &Organism, s: &TaxisWorldSettings, seed: u64) -> (f64, f64, f64) {
    let r = &diag_swim_probe_r2("f", o, &[Some(1.0)], seed, s.use_prepaid_stroke_escrow, s.disable_fixed_rollout_candidates, s.use_settled_interoception, s.use_funded_target_slew)[0];
    (r.v_ratio, r.net_disp_v_ratio, r.atp_exact_8t_pct_of_maint)
}

/// Adult body of a genome on standard reserves, brain as inherited.
fn adult(base: &Organism, g: &protocol::Genome) -> Organism {
    let mut o = base.clone();
    *o.genome = g.clone();
    o.expr = express(g);
    o.graph = develop(g, 1.0, 0.0);
    o.nodes = o.graph.nodes.len().min(64);
    o.brain.forebrain = PredictiveForebrain::from_genome(g);
    o.brain.last_sense = Default::default();
    o.cpg = SegmentCpg::default();
    o.action_vec = Default::default();
    o.mechanics = Mechanics::default();
    o.atp_uj = 100_000;
    o.biomass = 48 + 2 * o.nodes as i64;
    o.damage = 0.0;
    o.refresh_biomech_cache();
    o
}

fn hinge_row(o: &Organism) -> f64 {
    o.brain.w_reflex[0].iter().chain(o.brain.w_act[0].iter()).fold(0.0f64, |a, &w| a.max(f64::from(w).abs()))
}

fn census(path: &str, out: &str, profile: Option<&String>) -> anyhow::Result<()> {
    let w = load(path, profile)?;
    let s = w.life.taxis_world_settings();
    let orgs = &w.life.organisms;
    let (tier, cohort) = sim_life::select_taxis_cohort_indices(orgs);
    let cs: BTreeSet<usize> = cohort.iter().copied().collect();
    let gate = w.life.taxis_assay_world(w.seed).diagnostics;
    let sea = w.geo.sea_level_m(w.tick);
    let rows: Vec<String> = orgs.par_iter().enumerate().map(|(i, o)| {
        let test = o.nodes >= 2 && o.expr.muscle > 0.0 && o.land.is_none() && !o.sessile_anchored;
        let (v, g) = if test { solo(o, &s, w.seed, TaxisTransferMode::CleanCadence4) } else { (0.0, 0.0) };
        let (fv, fnet, fatp) = if test { forced(o, &s, w.seed) } else { (0.0, 0.0, 0.0) };
        let e = w.geo.elevation_m(o.cell, w.tick);
        let nc: i32 = o.genome.loci.iter().flat_map(|l| l.neural_cis.iter().flatten()).map(|&x| i32::from(x).abs()).max().unwrap_or(0);
        format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{:.4}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{}\t{}\t{:016x}\t{}\t{:.5e}\t{:.5e}\t{:.5e}\t{:.5e}\t{:.3}\t{}",
            o.id, o.parent, o.second_parent, o.generation, w.tick - o.birth_tick, o.cell, o.nodes, o.graph.nodes.len(),
            u8::from(o.sessile_anchored), u8::from(o.land.is_some()),
            sea - e, o.position[2] - e, o.expr.photo, o.expr.gut, o.expr.muscle, o.expr.neural, o.expr.structure, o.expr.lipid, o.expr.adhesion, o.expr.developmental_drive,
            o.biomass, o.atp_uj, o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64,
            o.action_vec[0], o.cpg.amplitude, hinge_row(o), o.active_speed_ms, o.fluid_slip_ms, u8::from(!o.mechanics.pos.is_empty()),
            o.genome.loci.len(), o.genome_hash(), nc, v, g, fv, fnet, fatp, u8::from(cs.contains(&i)))
    }).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "id\tpa\tpb\tgen\tage\tcell\tnodes\tgnodes\tanch\tland\tdepth\tz\tphoto\tgut\tmuscle\tneural\tstruct\tlipid\tadh\tgdrive\tbiomass\tatp\tsen\ta0\tamp\tw0\taspeed\tslip\tlive\tloci\tghash\tncis\tv\tgain\tfv\tfnet\tfatp\tcohort")?;
    for r in rows { writeln!(f, "{r}")?; }
    // Spore genomes, adult body, one per distinct genome up to a limit is left to the mutation study.
    let (mut sm, mut sn, mut s3, mut sall) = (0usize, 0usize, 0usize, 0usize);
    let mut gd: BTreeSet<Vec<u8>> = BTreeSet::new();
    for sp in w.life.spores.iter().step_by(8) {
        let e = express(&sp.genome);
        sm += usize::from(e.muscle > 0.03); sn += usize::from(e.neural > 0.0); s3 += usize::from(e.muscle > 0.03 && e.neural > 0.0); sall += 1;
        if gd.len() < 100_000 { gd.insert(format!("{:?}", sp.genome.loci).into_bytes()); }
    }
    println!("{path} tick {} seed {} pop {} spores {} | gate v {:.4} gain {:.3e} max {:.4} tier {tier} n {} | spores sampled {sall}: muscle>.03 {sm} neural>0 {sn} both {s3} distinct loci sets {}",
        w.tick, w.seed, orgs.len(), w.life.spores.len(), gate.v_ratio, gate.taxis_gain, gate.max_single_v_ratio, cohort.len(), gd.len());
    println!("  births {} deaths {} denied {} sexual {} mutations {} placement_denied {} spore_denied {} mut_rate {}", w.life.births, w.life.deaths, w.life.cap_denied_births, w.life.sexual_births, w.life.mutations, w.life.birth_placement_denied, w.life.spore_cap_denied, w.life.mutation_rate);
    Ok(())
}

/// Children of evolved genomes made with the engine's mutation code, adult bodies, inherited brains.
fn mutants(path: &str, out: &str, parents: usize, kids: usize, profile: Option<&String>) -> anyhow::Result<()> {
    let w = load(path, profile)?;
    let s = w.life.taxis_world_settings();
    let orgs = &w.life.organisms;
    let wet: Vec<usize> = (0..orgs.len()).filter(|&i| orgs[i].land.is_none()).collect();
    // Group r: random wet organisms. Group s: distinct genomes that swim best with inherited brain and adult body.
    let mut group: Vec<(char, usize)> = (0..parents).map(|k| ('r', wet[(protocol::draw(w.seed, k as u64, 1, 77) % wet.len() as u64) as usize])).collect();
    let mut seen = BTreeSet::new();
    let cand: Vec<usize> = wet.iter().copied().filter(|&i| orgs[i].expr.muscle > 0.0 && orgs[i].expr.neural > 0.0 && orgs[i].graph.nodes.len() >= 2 && seen.insert(orgs[i].genome_hash())).collect();
    let mut sc: Vec<(f64, usize)> = cand.par_iter().map(|&i| (solo(&adult(&orgs[i], &orgs[i].genome), &s, w.seed, TaxisTransferMode::CleanCadence4).0, i)).collect();
    sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    println!("distinct genomes with muscle+nerve+hinge {}; adult inherited v_ratio >0.01: {} >0.1: {} >1: {} >3: {} best {:?}", sc.len(),
        sc.iter().filter(|x| x.0 > 0.01).count(), sc.iter().filter(|x| x.0 > 0.1).count(), sc.iter().filter(|x| x.0 > 1.0).count(), sc.iter().filter(|x| x.0 > 3.0).count(), sc.first());
    group.extend(sc.iter().filter(|x| x.0 > 0.01).take(parents).map(|x| ('s', x.1)));
    let rows: Vec<String> = group.par_iter().enumerate().flat_map_iter(|(p, &(tag, i))| {
        let base = &orgs[i];
        let row = |k: i64, kind: String, g: &protocol::Genome| {
            let o = adult(base, g);
            let test = o.nodes >= 2 && o.expr.muscle > 0.0;
            let (v, gain) = if test { solo(&o, &s, w.seed, TaxisTransferMode::CleanCadence4) } else { (0.0, 0.0) };
            let (fv, fnet, _) = if test { forced(&o, &s, w.seed) } else { (0.0, 0.0, 0.0) };
            format!("{tag}\t{p}\t{}\t{k}\t{kind}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.4}\t{:.5e}\t{:.5e}\t{:.5e}\t{:.5e}", base.id, o.graph.nodes.len(), o.expr.photo, o.expr.gut, o.expr.muscle, o.expr.neural, o.expr.adhesion, hinge_row(&o), v, gain, fv, fnet)
        };
        let mut v = vec![row(-1, "Parent".into(), &base.genome)];
        for k in 0..kids {
            let mut g = (*base.genome).clone();
            let kind = mutate_detailed(&mut g, w.seed ^ 0x5EED, k as u64, (p as u64) << 20 | k as u64, 1.0);
            v.push(row(k as i64, format!("{kind:?}"), &g));
        }
        v
    }).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "grp\tp\tid\tk\tkind\tnodes\tphoto\tgut\tmuscle\tneural\tadh\tw0\tv\tgain\tfv\tfnet")?;
    for r in rows { writeln!(f, "{r}")?; }
    Ok(())
}

/// Mutation without selection: lines of descent from random members, the engine's code, one birth per step.
fn walk(path: &str, out: &str, lines: usize, births: u64, rate: f64, profile: Option<&String>) -> anyhow::Result<()> {
    let w = load(path, profile)?;
    let s = w.life.taxis_world_settings();
    let orgs = &w.life.organisms;
    let wet: Vec<usize> = (0..orgs.len()).filter(|&i| orgs[i].land.is_none()).collect();
    let rows: Vec<Vec<String>> = (0..lines).into_par_iter().map(|l| {
        let base = &orgs[wet[(protocol::draw(w.seed, l as u64, 1, 78) % wet.len() as u64) as usize]];
        let mut g = (*base.genome).clone();
        let mut v = Vec::new();
        for b in 0..=births {
            if b > 0 { mutate_detailed(&mut g, w.seed ^ 0xD81F7, b, (l as u64) << 24 | b, rate); }
            if [0, 25, 50, 100, 200, 400, 800, 1600, 3200].contains(&b) {
                let o = adult(base, &g);
                let test = o.nodes >= 2 && o.expr.muscle > 0.0;
                let vr = if test { solo(&o, &s, w.seed, TaxisTransferMode::CleanCadence4).0 } else { 0.0 };
                let fv = if test { forced(&o, &s, w.seed).0 } else { 0.0 };
                v.push(format!("{l}\t{b}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.4}\t{}\t{:.5e}\t{:.5e}", o.graph.nodes.len(), o.expr.photo, o.expr.gut, o.expr.muscle, o.expr.neural, hinge_row(&o), g.loci.len(), vr, fv));
            }
        }
        v
    }).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "line\tbirths\tnodes\tphoto\tgut\tmuscle\tneural\tw0\tloci\tv\tfv")?;
    for r in rows.iter().flatten() { writeln!(f, "{r}")?; }
    Ok(())
}

#[derive(Clone, Default)]
struct Life1 { first: u64, birth: u64, births: u32, weight: f64, denied: u32, first_mature: u64, last: u64, fate: u8, cell: usize, tr: [f64; 8], anc: bool, mark: [u64; 4], pa: u64, gen: u32 }

/// Runs the world with the engine's own birth ledger and follows every organism.
fn ledger(path: &str, out: &str, ticks: u64, profile: Option<&String>, seed_run: bool) -> anyhow::Result<()> {
    let mut w = if seed_run { let p: PhysicsProfile = profile.unwrap().parse().map_err(|e| anyhow::anyhow!("{e}"))?; World::new_with_profile(path.parse()?, p).map_err(anyhow::Error::msg)? } else { load(path, profile)? };
    w.life.track_ecology_ledger = true;
    let t0 = w.tick;
    let mut all: HashMap<u64, Life1> = HashMap::new();
    let tr = |o: &Organism| [o.expr.photo, o.expr.gut, o.expr.muscle, o.expr.neural, o.graph.nodes.len() as f64, o.nodes as f64, o.expr.structure, o.expr.lipid];
    let mark = |id: u64| -> [u64; 4] { std::array::from_fn(|k| protocol::draw(w.seed ^ 0xA5A5, id, k as u64, 901)) };
    let marks: HashMap<u64, [u64; 4]> = w.life.organisms.iter().map(|o| (o.id, mark(o.id))).chain(w.life.spores.iter().map(|o| (o.id, mark(o.id)))).collect();
    for o in &w.life.organisms { all.insert(o.id, Life1 { first: t0, birth: o.birth_tick, cell: o.cell, tr: tr(o), anc: o.sessile_anchored, mark: marks[&o.id], pa: o.parent, gen: o.generation, ..Default::default() }); }
    let sp0: HashMap<u64, usize> = w.life.spores.iter().map(|s| (s.id, s.cell)).collect();
    let mut st = std::io::BufWriter::new(std::fs::File::create(format!("{out}.steps.tsv"))?);
    let mut bt = std::io::BufWriter::new(std::fs::File::create(format!("{out}.births.tsv"))?);
    let mut mk = std::io::BufWriter::new(std::fs::File::create(format!("{out}.marks.tsv"))?);
    writeln!(st, "tick\tpop\tspores\tcand\tbirths\tdenied\tcells_births\tcells_cand\trot\tminrank\tmaxrank")?;
    writeln!(bt, "tick\tchild\tpa\tpb\tcell_a\tcell_child\trank\tm")?;
    let freq = |w: &World, all: &HashMap<u64, Life1>, mk: &mut dyn Write| -> anyhow::Result<()> {
        let mut c = [0u32; 256];
        for o in &w.life.organisms { let m = &all[&o.id].mark; for k in 0..256 { c[k] += ((m[k / 64] >> (k % 64)) & 1) as u32; } }
        writeln!(mk, "{}\t{}\t{}", w.tick, w.life.organisms.len(), c.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("\t"))?;
        Ok(())
    };
    freq(&w, &all, &mut mk)?;
    let mut live: BTreeSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
    while w.tick < t0 + ticks {
        w.step().map_err(anyhow::Error::msg)?;
        let l = &w.life;
        if l.last_step_births.is_empty() && l.last_step_cap_denied.is_empty() && w.tick % 8 != 0 { continue; }
        // Candidate order (cell, id) as the engine used it: parents (first parent only) and refused ones.
        let mut order: Vec<(usize, u64)> = Vec::new();
        for b in &l.last_step_births { if let Some(p) = all.get(&b.parent_a) { order.push((p.cell, b.parent_a)); } }
        for id in &l.last_step_cap_denied { if let Some(p) = all.get(id) { order.push((p.cell, *id)); } }
        order.sort_unstable();
        let m = order.len();
        let eco = (w.tick.saturating_sub(1)) / 8;
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        let mut cb = BTreeSet::new();
        for b in &l.last_step_births {
            let (ca, r) = all.get(&b.parent_a).map_or((9999, usize::MAX), |p| (p.cell, order.binary_search(&(p.cell, b.parent_a)).unwrap_or(usize::MAX)));
            if r != usize::MAX { lo = lo.min(r); hi = hi.max(r); }
            cb.insert(ca);
            writeln!(bt, "{}\t{}\t{}\t{}\t{ca}\t-1\t{}\t{m}", w.tick, b.child_id, b.parent_a, b.parent_b, r as i64)?;
        }
        if m > 0 { writeln!(st, "{}\t{}\t{}\t{m}\t{}\t{}\t{}\t{}\t{}\t{}\t{hi}", w.tick, l.organisms.len(), l.spores.len(), l.last_step_births.len(), l.last_step_cap_denied.len(), cb.len(), order.iter().map(|x| x.0).collect::<BTreeSet<_>>().len(), eco as usize % m, lo as i64)?; }
        let mut kid_mark: HashMap<u64, ([u64; 4], u64)> = HashMap::new();
        for b in &l.last_step_births {
            let ma = all.get(&b.parent_a).map_or([0; 4], |p| p.mark);
            let mb = all.get(&b.parent_b).map(|p| p.mark);
            let mm = if let Some(mb) = mb { std::array::from_fn(|k| { let r = protocol::draw(w.seed ^ 0x5A5A, b.child_id, k as u64, 902); (ma[k] & r) | (mb[k] & !r) }) } else { ma };
            kid_mark.insert(b.child_id, (mm, b.parent_a));
            let two = b.parent_b != 0;
            for (id, wt) in [(b.parent_a, if two { 0.5 } else { 1.0 }), (b.parent_b, 0.5)] {
                if id == 0 { continue; }
                if let Some(p) = all.get_mut(&id) { p.births += 1; p.weight += wt; if p.first_mature == 0 { p.first_mature = w.tick; } }
            }
        }
        for id in &l.last_step_cap_denied { if let Some(p) = all.get_mut(id) { p.denied += 1; if p.first_mature == 0 { p.first_mature = w.tick; } } }
        let now: BTreeSet<u64> = l.organisms.iter().map(|o| o.id).collect();
        for o in &l.organisms {
            let e = all.entry(o.id).or_insert_with(|| {
                let mk = kid_mark.get(&o.id).map(|x| x.0).or_else(|| marks.get(&o.id).copied()).unwrap_or([0; 4]);
                Life1 { first: w.tick, birth: o.birth_tick, tr: tr(o), mark: mk, pa: o.parent, gen: o.generation, ..Default::default() }
            });
            e.last = w.tick; e.cell = o.cell; e.anc = o.sessile_anchored; e.tr[5] = o.nodes as f64; e.fate = 0;
        }
        let gone: Vec<u64> = live.difference(&now).copied().collect();
        if !gone.is_empty() {
            // New spores are appended at the end of the bank.
            let sp: BTreeSet<u64> = l.spores.iter().rev().take(2000 + gone.len()).map(|s| s.id).collect();
            let dr: HashMap<u64, u8> = l.recent_deaths.iter().rev().take(2000 + gone.len()).chain(l.pending_deaths.iter()).map(|d| (d.id, 10 + d.cause as u8)).collect();
            for id in gone { if let Some(e) = all.get_mut(&id) { e.fate = if sp.contains(&id) { 2 } else { dr.get(&id).copied().unwrap_or(1) }; } }
        }
        live = now;
        if (w.tick - t0) % 512 == 0 { freq(&w, &all, &mut mk)?; }
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{out}.life.tsv"))?);
    writeln!(f, "id\tpa\tgen\tfirst\tbirth\tlast\tfate\tcell\tbirths\tweight\tdenied\tfmature\tanch\tphoto\tgut\tmuscle\tneural\tgnodes\tnodes\tstruct\tlipid\twoke")?;
    for (id, e) in &all {
        writeln!(f, "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", e.pa, e.gen, e.first, e.birth, e.last, e.fate, e.cell, e.births, e.weight, e.denied, e.first_mature, u8::from(e.anc), e.tr.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join("\t"), u8::from(sp0.contains_key(id)))?;
    }
    println!("{out}: ticks {t0}..{} pop {} spores {} overlap {:?}", w.tick, w.life.organisms.len(), w.life.spores.len(), w.life.death_overlap_diag);
    Ok(())
}

/// Runs a world from a seed or a file with the existing mutation-rate setting and counts the links of the chain.
fn evolve(src: &str, out: &str, until: u64, rate: f64, profile: &String) -> anyhow::Result<()> {
    let mut w = if let Ok(seed) = src.parse::<u64>() {
        World::new_with_profile(seed, profile.parse().map_err(|e| anyhow::anyhow!("{e}"))?).map_err(anyhow::Error::msg)?
    } else { load(src, Some(profile))? };
    if rate >= 0.0 { w.life.mutation_rate = rate; }
    let s = w.life.taxis_world_settings();
    let mut f = std::fs::File::create(out)?;
    writeln!(f, "tick\tpop\tspores\tbirths\tdeaths\tdenied\tsexual\tmutations\tgenomes\tgen50\tg3\tfree3\tm\tn\td\tmn\tmnd\tstroke\tspm\tspn\tspmn\tspmnd\tbestv\tnv05\tnv1\tcells")?;
    loop {
        if w.tick % 1024 == 0 || w.tick >= until {
            let o = &w.life.organisms;
            let c = |p: &dyn Fn(&Organism) -> bool| o.iter().filter(|x| p(x)).count();
            let free = |x: &Organism| x.land.is_none() && !x.sessile_anchored && x.nodes >= 3;
            let (m, n) = (|x: &Organism| x.expr.muscle > 0.02, |x: &Organism| x.expr.neural > 1e-4);
            let d = |x: &Organism| hinge_row(x) > 1e-3;
            let mut gen: Vec<u32> = o.iter().map(|x| x.generation).collect(); gen.sort_unstable();
            let sp: Vec<(bool, bool, bool)> = w.life.spores.iter().step_by(4).map(|q| { let e = express(&q.genome); let b = PredictiveForebrain::from_genome(&q.genome);
                (e.muscle > 0.02, e.neural > 1e-4, b.w_reflex[0].iter().chain(b.w_act[0].iter()).any(|v| v.abs() > 1e-3)) }).collect();
            let vs: Vec<f64> = o.iter().filter(|x| free(x) && m(x) && n(x) && d(x)).map(|x| solo(x, &s, w.seed, TaxisTransferMode::CleanCadence4).0).collect();
            writeln!(f, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}", w.tick, o.len(), w.life.spores.len(), w.life.births, w.life.deaths, w.life.cap_denied_births, w.life.sexual_births, w.life.mutations,
                o.iter().map(|x| x.genome_hash()).collect::<BTreeSet<_>>().len(), gen.get(gen.len() / 2).copied().unwrap_or(0),
                c(&|x| x.graph.nodes.len() >= 3), c(&free), c(&m), c(&n), c(&d), c(&|x| m(x) && n(x)), c(&|x| free(x) && m(x) && n(x) && d(x)), c(&|x| x.active_speed_ms > 1e-6),
                4 * sp.iter().filter(|q| q.0).count(), 4 * sp.iter().filter(|q| q.1).count(), 4 * sp.iter().filter(|q| q.0 && q.1).count(), 4 * sp.iter().filter(|q| q.0 && q.1 && q.2).count(),
                vs.iter().copied().fold(0.0, f64::max), vs.iter().filter(|v| **v > 0.05).count(), vs.iter().filter(|v| **v > 1.0).count(), o.iter().map(|x| x.cell).collect::<BTreeSet<_>>().len())?;
        }
        if w.tick >= until { break; }
        w.step().map_err(anyhow::Error::msg)?;
    }
    let (_, z) = world_server::history::pack(&w)?;
    std::fs::write(format!("{out}.gnsz"), z)?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "census" => census(&a[2], &a[3], a.get(4)),
        "mutants" => mutants(&a[2], &a[3], a[4].parse()?, a[5].parse()?, a.get(6)),
        "walk" => walk(&a[2], &a[3], a[4].parse()?, a[5].parse()?, a[6].parse()?, a.get(7)),
        "ledger" => ledger(&a[2], &a[3], a[4].parse()?, a.get(5), false),
        "ledger-seed" => ledger(&a[2], &a[3], a[4].parse()?, a.get(5), true),
        "evolve" => evolve(&a[2], &a[3], a[4].parse()?, a[5].parse()?, &a[6]),
        x => anyhow::bail!("unknown {x}"),
    }
}
