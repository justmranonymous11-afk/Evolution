// Throwaway study program: what halves the living mass (seed 20261221). Not part of the engine.
use sim_life::Organism;
use sim_world::World;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use protocol::chemistry::{Pool, ALL};
use world_server::history::unpack;

const POOLS: [(Pool, &str); 13] = [(Pool::Air, "Air"), (Pool::Ocean, "Ocean"), (Pool::Fresh, "Fresh"), (Pool::Ice, "Ice"), (Pool::Soil, "Soil"), (Pool::Sediment, "Sediment"), (Pool::Crust, "Crust"), (Pool::Mantle, "Mantle"), (Pool::Living, "Living"), (Pool::Detritus, "Detritus"), (Pool::Props, "Props"), (Pool::Particles, "Particles"), (Pool::Space, "Space")];

fn load(p: &str) -> anyhow::Result<World> { unpack(&std::fs::read(p)?) }

fn viral(w: &World, id: u64) -> (u32, i64) {
    w.patho.hosts.get(&id).map_or((0, 0), |h| h.infections.iter().flatten().fold((0, 0), |a, x| (a.0 + 1, a.1 + x.load_umol)))
}

const HEAD: &str = "id\tpa\tgen\tage\tcell\tnodes\tgnodes\tanch\tland\tdepth\tz\tphoto\tchemo\tgut\tmuscle\tneural\tstruct\tlipid\tadh\tmineral\tcuticle\tdrive\tpig\thor\tloci\tbiomass\tdism\tatp\tsen\tfixed\tingested\tox\tferm\tdamage\tninf\tviral\timm\tghash\ttemp\tnp\twidth\tcross\tradius\tdens";
fn row(w: &World, o: &Organism) -> String {
    let e = w.geo.elevation_m(o.cell, w.tick); let sea = w.geo.sea_level_m(w.tick);
    let (n, v) = viral(w, o.id);
    let env = w.env_buf().get(o.cell).copied();
    let (r, d) = { let x = o.live_density_and_radius_m(); (x.1, x.0) };
    format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{:.3}\t{:016x}\t{:.2}\t{:.3}\t{:.5}\t{:.5}\t{:.5}\t{:.1}",
        o.id, o.parent, o.generation, w.tick - o.birth_tick, o.cell, o.nodes, o.graph.nodes.len(), u8::from(o.sessile_anchored), u8::from(o.land.is_some()),
        sea - e, o.position[2] - e, o.expr.photo, o.expr.chemo, o.expr.gut, o.expr.muscle, o.expr.neural, o.expr.structure, o.expr.lipid, o.expr.adhesion, o.expr.mineral, o.expr.cuticle, o.expr.developmental_drive,
        o.genome.pigment_nm, o.genome.plan_horizon, o.genome.loci.len(), o.biomass, o.dismantled_struct_c, o.atp_uj, o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64,
        o.fixed, o.ingested, o.oxidized, o.fermented, o.damage, n, v, w.patho.hosts.get(&o.id).map_or(0.0, |h| h.immune_investment), o.genome_hash(),
        env.map_or(0.0, |e| e.temperature_k), env.map_or(0.0, |e| e.local_np_norm), o.optical_span_m(), o.photic_cross_section_mode(1.0, true, true).0, r, d)
}

fn bodies(w: &World, path: &str) -> anyhow::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "{HEAD}")?;
    for o in &w.life.organisms { writeln!(f, "{}", row(w, o))?; }
    Ok(())
}

fn cells(w: &World, path: &str) -> anyhow::Result<()> {
    let n = sim_life::sphere::CELLS;
    let (mut nb, mut bm, mut ns, mut sm) = (vec![0u32; n], vec![0i64; n], vec![0u32; n], vec![0i64; n]);
    for o in &w.life.organisms { nb[o.cell % n] += 1; bm[o.cell % n] += o.biomass; }
    for s in &w.life.spores { ns[s.cell % n] += 1; sm[s.cell % n] += s.biomass; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "cell\tdepth\ttemp\tpar\tnpn\to2\tco2\th2s\tnp\tvent\tu\tbodies\tbiomass\tspores\tsporec\tdet\tlabile")?;
    let sea = w.geo.sea_level_m(w.tick);
    for (c, e) in w.env_buf().iter().enumerate() {
        writeln!(f, "{c}\t{:.3}\t{:.2}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}", sea - w.geo.elevation_m(c, w.tick), e.temperature_k, e.par, e.local_np_norm, w.ocean_chem.o2()[c], w.ocean_chem.co2()[c], w.ocean_chem.h2s()[c], w.ocean_chem.np()[c],
            u8::from(e.is_vent), e.current_uv[0].hypot(e.current_uv[1]), nb[c], bm[c], ns[c], sm[c], w.life.cell_detritus()[c], w.life.labile_detritus(c))?;
    }
    Ok(())
}

fn globals(w: &World) -> String {
    let l = &w.life;
    let mut s = format!("tick {} pop {} spores {} live {} sporeC {} births {} deaths {} gross {} resp {} ferm {} ingested {} photoC {} chemoC {} remin {} sexual {} sea {:.3} T {:.2} par {} viral_host {} particles {} micro {} hosts {} sed_det {}\n",
        w.tick, l.organisms.len(), l.spores.len(), l.organisms.iter().map(|o| o.biomass).sum::<i64>(), l.spores.iter().map(|o| o.biomass).sum::<i64>(),
        l.births, l.deaths, l.gross_fixed, l.respired, l.fermented, l.ingested, l.photo_carbon, l.chemo_carbon, l.bed_remineralized, l.sexual_births, w.geo.sea_level_m(w.tick), w.geo.temperature_k(), w.geo.par(w.tick),
        w.patho.viral_mass_total(), w.patho.particle_total(), w.patho.microbiome_total(), w.patho.hosts.len(), l.cell_detritus().iter().sum::<i64>());
    for (p, n) in POOLS {
        s += &format!("  {n}:");
        for sp in ALL { let a = w.ledger.amount(p, sp); if a != 0 { s += &format!(" {sp:?}={a}"); } }
        s += "\n";
    }
    s
}

/// 0 top metre of the water, 1 deeper water, 2 bed (under 5 cm), 3 anchored.
fn habitat(w: &World, o: &Organism, sea: f64) -> usize {
    if o.sessile_anchored { 3 } else if o.position[2] - w.geo.elevation_m(o.cell, w.tick) < 0.05 { 2 } else if sea - o.position[2] < 1.0 { 0 } else { 1 }
}

struct Rec { bio: i64, fixed: u64, ing: u64, ox: u64, ferm: u64, cost: u64, births: u32, givenm: i64, denied: u32, fmat: u64, inf: bool, tag: u64, nodes: usize, gnodes: usize, birth: u64, sen: f64, sen0: f64, row0: [f64; 6], seen: u64, bio0: i64, fix0: u64, ing0: u64, resp0: u64, first: u64, viral_loss: i64, sumbio: i64, steps: u64 }

/// Runs the world and keeps a carbon budget of every body. Edits (key=value) are applied first.
fn flow(path: &str, out: &str, ticks: u64, mods: &[String]) -> anyhow::Result<()> {
    let mut w = load(path)?;
    for m in mods {
        let (k, v) = m.split_once('=').unwrap_or((m, ""));
        match k {
            "mut" => w.life.mutation_rate = v.parse()?,
            "photon" => { println!("photon_ratio {} -> {v}", w.life.photon_ratio); w.life.photon_ratio = v.parse()?; }
            _ => { edit(&mut w, k, v)?; }
        }
    }
    // climate=FILE keeps the cell temperatures of another saved world (same seed) for the whole run.
    let clim: Option<Vec<f64>> = match mods.iter().find_map(|m| m.strip_prefix("climate=")) {
        Some(f) => { let o = load(f)?; Some((0..sim_life::sphere::CELLS).map(|c| o.geo.cell_temperature_k(c)).collect()) }
        None => None,
    };
    w.life.track_ecology_ledger = true;
    w.patho_clade_log = Some(BTreeMap::new());
    let g0 = globals(&w);
    let t0 = w.tick;
    let mut all: HashMap<u64, Rec> = HashMap::new();
    let mut tags: HashMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, o.id)).chain(w.life.spores.iter().map(|o| (o.id, o.id))).collect();
    let mk = |o: &Organism, tag: u64, inf: bool, t: u64, b0: i64| Rec { bio: o.biomass, fixed: o.fixed, ing: o.ingested, ox: o.oxidized, ferm: o.fermented, cost: 0, births: 0, givenm: 0, denied: 0, fmat: 0, inf, tag, nodes: o.nodes, gnodes: o.graph.nodes.len(), birth: o.birth_tick,
        sen: o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64, sen0: o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64, row0: [o.expr.photo, o.expr.gut, o.expr.muscle, o.expr.neural, o.expr.adhesion, o.photic_cross_section_mode(1.0, true, true).0], seen: t, bio0: b0, fix0: o.fixed, ing0: o.ingested, resp0: o.oxidized + 2 * o.fermented, first: t, viral_loss: 0, sumbio: 0, steps: 0 };
    for o in &w.life.organisms { let r = mk(o, o.id, viral(&w, o.id).0 > 0, t0, o.biomass); all.insert(o.id, r); }
    let mut bt = std::io::BufWriter::new(std::fs::File::create(format!("{out}.births.tsv"))?);
    let mut dt = std::io::BufWriter::new(std::fs::File::create(format!("{out}.deaths.tsv"))?);
    writeln!(bt, "tick\tchild\tpa\tpb\tmass\tpnodes\tcnodes\tpa_births\tpa_age")?;
    writeln!(dt, "tick\tid\ttag\tcause\tbio\tage\tnodes\tgnodes\tbirths\tdenied\tfmat\tsen\tinf\tfixed\ting\tresp\tphoto\tgut\tmuscle\tneural\tadh\tsigma\tfirst\tfix0\ting0\tresp0\tcost\tmeanbio\tsteps")?;
    let mut inc = [0i64; 8]; // fixed, ingested, respired, given at birth, born, other loss, woken, dead
    let mut series = std::io::BufWriter::new(std::fs::File::create(format!("{out}.ser.tsv"))?);
    writeln!(series, "tick\tpop\tlive\tcand\tbirths\tdeaths\tfixed\ting\tresp\tother\tdeadC\twokenC\tencysted\tdenied\tinf\tsumsigma\tn_top\tn_mid\tn_bed\tn_anch\tn_float\tC_top\tC_mid\tC_bed\tC_anch\tC_float\tinc_top\tinc_mid\tinc_bed\tinc_anch\tsurplusC\tsporefloat\tcanbite\tstroke\tpred\tT\tnodes")?;
    let mut acc = [0i64; 16]; let purge = mods.iter().any(|m| m == "purge"); let mut dcause: BTreeMap<String, (u64, i64)> = BTreeMap::new();
    let every = if ticks > 4096 { 256 } else { 64 };
    let mut purged: Vec<(usize, i64, usize, i64)> = Vec::new();
    while w.tick < t0 + ticks {
        if let (Some(c), true) = (&clim, (w.tick + 1) % 8 == 0) {
            for i in 0..c.len() { let d = (c[i] - w.geo.cell_temperature_k(i)) / 0.96; w.set_local_thermal_offset_k(i, d); }
        }
        w.step().map_err(anyhow::Error::msg)?;
        if w.tick == t0 + 8 || (t0 + 8 > t0 + ticks) { bodies(&w, &format!("{out}.bodies.tsv"))?; cells(&w, &format!("{out}.cells.tsv"))?; }
        let l = &w.life; let t = w.tick;
        for b in &l.last_step_births {
            let tag = tags.get(&b.parent_a).copied().unwrap_or(0); tags.insert(b.child_id, tag);
            let (mut pn, mut pb, mut age) = (0, 0, 0);
            for (id, m) in [(b.parent_a, b.mass_a), (b.parent_b, b.mass_b)] { if id != 0 { if let Some(p) = all.get_mut(&id) { p.births += 1; p.givenm += m; p.bio -= m; if p.fmat == 0 { p.fmat = t; } if id == b.parent_a { pn = p.nodes; pb = p.births; age = t - p.birth; } } } }
            inc[3] += b.mass_a + b.mass_b; acc[1] += 1; acc[0] += 1;
            writeln!(bt, "{t}\t{}\t{}\t{}\t{}\t{pn}\t0\t{pb}\t{age}", b.child_id, b.parent_a, b.parent_b, b.mass_a + b.mass_b)?;
        }
        for id in &l.last_step_cap_denied { if let Some(p) = all.get_mut(id) { p.denied += 1; if p.fmat == 0 { p.fmat = t; } } acc[9] += 1; acc[0] += 1; }
        let born: HashMap<u64, i64> = l.last_step_births.iter().map(|b| (b.child_id, b.mass_a + b.mass_b)).collect();
        let eco = t % 8 == 0;
        for o in &l.organisms {
            match all.get_mut(&o.id) {
                Some(r) => {
                    r.seen = t;
                    if eco || o.biomass != r.bio {
                        let (f, i, x) = ((o.fixed - r.fixed) as i64, (o.ingested - r.ing) as i64, ((o.oxidized - r.ox) + 2 * (o.fermented - r.ferm)) as i64);
                        let oth = r.bio + f + i - x - o.biomass;
                        inc[0] += f; inc[1] += i; inc[2] += x; inc[5] += oth; r.viral_loss += oth;
                        acc[12 + habitat(&w, o, w.geo.sea_level_m(t))] += f; acc[3] += f; acc[4] += i; acc[5] += x; acc[6] += oth;
                        r.bio = o.biomass; r.fixed = o.fixed; r.ing = o.ingested; r.ox = o.oxidized; r.ferm = o.fermented; r.nodes = o.nodes; r.sumbio += o.biomass; r.steps += 1;
                        r.sen = o.senescence_s() as f64 / sim_life::SENESCENCE_S_MAX as f64;
                    }
                }
                None => {
                    let b = born.get(&o.id).copied();
                    let r = mk(o, tags.get(&o.id).copied().unwrap_or(0), false, t, b.unwrap_or(o.biomass));
                    if b.is_none() { inc[6] += o.biomass; acc[8] += o.biomass; } else { inc[4] += o.biomass; }
                    all.insert(o.id, r);
                }
            }
        }
        if eco {
            let gone: Vec<u64> = all.iter().filter(|(_, r)| r.seen < t).map(|(k, _)| *k).collect();
            if !gone.is_empty() {
                let dr: HashMap<u64, String> = l.recent_deaths.iter().rev().take(3000).chain(w.last_step_deaths.iter()).chain(l.pending_deaths.iter()).map(|d| (d.id, format!("{:?}", d.cause))).collect();
                let sp: HashSet<u64> = l.spores.iter().rev().take(3000).map(|s| s.id).collect();
                let mut gone = gone; gone.sort_unstable();
                for id in gone {
                    let r = all.remove(&id).unwrap();
                    let c = if sp.contains(&id) { "Encyst".to_string() } else { dr.get(&id).cloned().unwrap_or("unknown".into()) };
                    inc[7] += r.bio; acc[7] += r.bio; if c == "Encyst" { acc[10] += 1; } else { acc[2] += 1; }
                    let e = dcause.entry(c.clone()).or_default(); e.0 += 1; e.1 += r.bio;
                    writeln!(dt, "{t}\t{id}\t{}\t{c}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}", r.tag, r.bio, t - r.birth, r.nodes, r.gnodes, r.births, r.denied, r.fmat, r.sen, u8::from(r.inf || viral(&w, id).0 > 0), r.fixed, r.ing, r.ox + 2 * r.ferm, r.row0[0], r.row0[1], r.row0[2], r.row0[3], r.row0[4], r.row0[5], r.first, r.fix0, r.ing0, r.resp0, r.viral_loss, r.sumbio as f64 / r.steps.max(1) as f64, r.steps)?;
                }
            }
        }
        if purge && t % 256 == 0 { purged.push(purge_floaters(&mut w)); }
        let l = &w.life;
        if t % 64 == 0 { for o in &l.organisms { if viral(&w, o.id).0 > 0 { all.get_mut(&o.id).unwrap().inf = true; } } }
        if (t - t0) % every == 0 {
            let ninf = l.organisms.iter().filter(|o| viral(&w, o.id).0 > 0).count();
            let sig: f64 = l.organisms.iter().map(|o| o.photic_cross_section_mode(1.0, true, true).0).sum();
            let (mut hn, mut hc, mut fl, mut fc, mut sur) = ([0u32; 4], [0i64; 4], 0u32, 0i64, 0i64);
            let sea = w.geo.sea_level_m(t);
            for o in &l.organisms { let h = habitat(&w, o, sea); hn[h] += 1; hc[h] += o.biomass; if o.live_density_kg_m3() < 1025.0 { fl += 1; fc += o.biomass; } sur += (o.biomass - o.dismantled_struct_c - 48 - 2 * (o.nodes as i64 - 1)).max(0); }
            let sf = l.spores.iter().step_by(16).filter(|s| floaty(&s.genome)).count() * 16;
            let extra = format!("{}\t{}\t{}\t{}\t{fl}\t{}\t{}\t{}\t{}\t{fc}\t{}\t{}\t{}\t{}\t{sur}\t{sf}\t{}\t{}\t{}\t{:.2}\t{:.3}", hn[0], hn[1], hn[2], hn[3], hc[0], hc[1], hc[2], hc[3], acc[12], acc[13], acc[14], acc[15],
                l.organisms.iter().filter(|o| o.expr.gut >= 0.06 && o.expr.muscle >= 0.04 && o.expr.neural > 1e-4).count(), l.organisms.iter().filter(|o| o.cpg.amplitude > 0.02).count(), l.predation_deaths, w.geo.temperature_k(), l.organisms.iter().map(|o| o.nodes).sum::<usize>() as f64 / l.organisms.len().max(1) as f64);
            writeln!(series, "{t}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ninf}\t{sig:.2}\t{extra}", l.organisms.len(), l.organisms.iter().map(|o| o.biomass).sum::<i64>(), acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[10], acc[9])?;
            series.flush()?; acc = [0; 16];
        }
    }
    let mut lf = std::io::BufWriter::new(std::fs::File::create(format!("{out}.life.tsv"))?);
    writeln!(lf, "id\ttag\tbirth\tfirst\tbio0\tbio\tnodes\tgnodes\tbirths\tgiven\tdenied\tfmat\tsen0\tsen\tinf\tdfix\tding\tdresp\tother\tphoto\tgut\tmuscle\tneural\tadh\tsigma\tmeanbio\tsteps")?;
    let mut ids: Vec<_> = all.keys().copied().collect(); ids.sort_unstable();
    for id in ids { let r = &all[&id];
        writeln!(lf, "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.5}\t{:.1}\t{}", r.tag, r.birth, r.first, r.bio0, r.bio, r.nodes, r.gnodes, r.births, r.givenm, r.denied, r.fmat, r.sen0, r.sen, u8::from(r.inf), r.fixed - r.fix0, r.ing - r.ing0, (r.ox + 2 * r.ferm) as i64 - r.resp0 as i64, r.viral_loss, r.row0[0], r.row0[1], r.row0[2], r.row0[3], r.row0[4], r.row0[5], r.sumbio as f64 / r.steps.max(1) as f64, r.steps)?;
    }
    if ticks > 4096 { bodies(&w, &format!("{out}.bodies1.tsv"))?; cells(&w, &format!("{out}.cells1.tsv"))?; }
    if purge { println!("later purges (bodies, C, spores, C) {purged:?}"); }
    let v = w.patho_clade_log.as_ref().unwrap().values().fold([0i64; 8], |a, x| [a[0] + x.excised_umol, a[1] + x.hijacked_umol, a[2] + x.cleared_umol, a[3] + x.salvaged_umol, a[4] + x.autoimmune_loss_umol, a[5] + x.rupture_loss_umol, a[6] + x.replication_atp_uj, a[7] + x.immune_atp_uj]);
    let txt = format!("FLOW {path} mods {mods:?} ticks {t0}..{}\nSTART {g0}END {}budget umol: fixed {} ingested {} respired {} given_at_birth {} born {} other_loss {} woken {} dead_or_encysted {}\nvirus: excised {} hijacked {} cleared {} salvaged {} autoimmune {} rupture {} repl_atp_uj {} immune_atp_uj {}\nends {dcause:?}\npredsweep {:?}\n",
        w.tick, globals(&w), inc[0], inc[1], inc[2], inc[3], inc[4], inc[5], inc[6], inc[7], v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], w.life.pred_sweep_diag);
    std::fs::write(format!("{out}.txt"), &txt)?;
    println!("{txt}");
    if mods.iter().any(|m| m == "save") { let (_, z) = world_server::history::pack(&w)?; std::fs::write(format!("{out}.gnsz"), z)?; }
    Ok(())
}

/// A genome whose first cell or grown body is lighter than sea water (1025 kg/m3).
fn floaty(g: &protocol::Genome) -> bool {
    let gr = sim_life::development::develop(g, 1.0, 0.0);
    let (mut v, mut m, mut first) = (0.0f64, 0.0f64, 9999.0f64);
    for (i, n) in gr.nodes.iter().enumerate() {
        let r = n.radius_m.max(1e-4); let d = sim_life::mechanics::tissue_density_kg_m3(&n.tissue, n.mineral);
        if i == 0 { first = d; } v += r * r * r; m += r * r * r * d;
    }
    // FLOAT_LIMIT (kg/m3) in the environment moves the border, e.g. 1065 keeps only the dense bed dwellers.
    static LIM: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let lim = *LIM.get_or_init(|| std::env::var("FLOAT_LIMIT").ok().and_then(|x| x.parse().ok()).unwrap_or(1025.0));
    first < lim || (v > 0.0 && m / v < lim)
}

/// Ends lives through the engine's own old-age rule: carbon goes to detritus as in any death.
fn end_body(o: &mut Organism) { o.set_senescence_load_ppm(sim_life::SENESCENCE_D_MAX); }
fn end_spore(s: &mut sim_life::DormantSpore) { s.senescence_load_ppm = sim_life::SENESCENCE_D_MAX; }

fn purge_floaters(w: &mut World) -> (usize, i64, usize, i64) {
    let mut r = (0, 0, 0, 0);
    for o in &mut w.life.organisms { if floaty(&o.genome) { r.0 += 1; r.1 += o.biomass; end_body(o); } }
    for s in &mut w.life.spores { if floaty(&s.genome) { r.2 += 1; r.3 += s.biomass; end_spore(s); } }
    r
}

fn edit(w: &mut World, k: &str, _v: &str) -> anyhow::Result<()> {
    match k {
        "save" | "purge" | "climate" => {}
        "nofloat" => println!("nofloat ended (bodies, C, spores, C) {:?}", purge_floaters(w)),
        // The same number of bodies and spores, drawn at random: the honest twin of nofloat.
        "randkill" => {
            let nb = w.life.organisms.iter().filter(|o| floaty(&o.genome)).count();
            let ns = w.life.spores.iter().filter(|o| floaty(&o.genome)).count();
            let mut kb: Vec<(u64, usize)> = w.life.organisms.iter().enumerate().map(|(i, o)| (protocol::draw(w.seed, o.id, 5, 991), i)).collect(); kb.sort_unstable();
            let mut ks: Vec<(u64, usize)> = w.life.spores.iter().enumerate().map(|(i, o)| (protocol::draw(w.seed, o.id, 6, 992), i)).collect(); ks.sort_unstable();
            let (mut cb, mut cs) = (0, 0);
            for &(_, i) in kb.iter().take(nb) { cb += w.life.organisms[i].biomass; end_body(&mut w.life.organisms[i]); }
            for &(_, i) in ks.iter().take(ns) { cs += w.life.spores[i].biomass; end_spore(&mut w.life.spores[i]); }
            println!("randkill ended (bodies, C, spores, C) {:?}", (nb, cb, ns, cs));
        }
        "novirus" => println!("novirus removed umol {:?}", w.patho.sequester_viruses_only(&mut w.ledger)),
        x => anyhow::bail!("unknown edit {x}") }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "flow" => flow(&a[2], &a[3], a[4].parse()?, &a[5..]),
        "glob" => { for p in &a[2..] { println!("{p}\n{}", globals(&load(p)?)); } Ok(()) }
        x => anyhow::bail!("unknown {x}"),
    }
}

