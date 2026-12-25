// Throwaway check program: how far strokes carry a body, who could use up-down strokes, who could bite.
use sim_life::{diag_swim_probe_r2, ActuatorMaskDiag, Organism, PhysicsProfile};
use sim_world::World;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use world_server::history::unpack;

const DT: f64 = 1.0 / 32.0;
fn gut(o: &Organism) -> f64 { let mut w = [0.0f64; 32]; o.built_gut_weights_and_capacity(&mut w).0 }
fn low_z(o: &Organism) -> f64 {
    if o.mechanics.pos.is_empty() { o.position[2] } else { o.mechanics.pos.iter().zip(&o.mechanics.radii).map(|(p, r)| p[2] - r).fold(f64::INFINITY, f64::min) }
}
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15); x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); x ^ (x >> 31)
}
fn load(path: &str, profile: &str) -> anyhow::Result<World> {
    let mut w = unpack(&std::fs::read(path)?)?;
    if profile != "none" {
        let p: PhysicsProfile = profile.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
        w.apply_physics_profile(p).map_err(anyhow::Error::msg)?;
    }
    Ok(w)
}

/// Every free body with muscle in the swim probe at three amplitudes, plus buoyancy and bite traits of all.
fn reach(path: &str, out: &str, every: u64) -> anyhow::Result<()> {
    let mut w = load(path, "none")?;
    w.step().map_err(anyhow::Error::msg)?;
    let s = w.life.taxis_world_settings();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "id\tnodes\tmuscle\tneural\tgut\tlipid\tmineral\tanch\tz\tdepth\tbed\trho\tr\tvterm\ta0\ta2\tw2\tv1\tn1\tvm\tnm\tva\tna\tw2bias")?;
    for o in &w.life.organisms {
        if o.land.is_some() { continue; }
        let e = &w.env_buf()[o.cell];
        if e.elevation_m >= e.sea_level_m { continue; }
        let (rho, r) = o.live_density_and_radius_m();
        let vt = sim_life::mechanics::terminal_vertical_speed_ms(rho, r, e.water_viscosity_pas);
        let mut p = [0.0f64; 6];
        if o.nodes >= 2 && o.expr.muscle > 0.02 && !o.sessile_anchored && splitmix(o.id) % every == 0 {
            let mg = (10.0 * o.expr.muscle).tanh();
            let full = mg * (16.0f64 * 0.12).tanh();
            let own = mg * (16.0 * o.expr.neural).tanh();
            let amps = [Some(1.0), Some(full), Some(own)];
            for (k, x) in diag_swim_probe_r2("f", o, &amps, w.seed, s.use_prepaid_stroke_escrow, s.disable_fixed_rollout_candidates, s.use_settled_interoception, s.use_funded_target_slew).iter().enumerate() {
                p[2 * k] = x.v_ratio; p[2 * k + 1] = x.net_disp_v_ratio;
            }
        }
        let fb = &o.brain.forebrain;
        let w2 = fb.w_reflex[2].iter().chain(fb.w_act[2].iter()).fold(0.0f32, |a, x| a.max(x.abs()));
        writeln!(f, "{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{:.4}\t{:.4}\t{}\t{rho:.2}\t{r:.5}\t{vt:.6}\t{:.4}\t{:.4}\t{w2:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}", o.id, o.nodes, o.expr.muscle, o.expr.neural, gut(o), o.expr.lipid, o.expr.mineral, u8::from(o.sessile_anchored),
            o.position[2] - e.elevation_m, e.sea_level_m - o.position[2], u8::from(low_z(o) - e.elevation_m < 1e-5), o.action_vec[0], o.action_vec[2], p[0], p[1], p[2], p[3], p[4], p[5], fb.w_reflex[2][0])?;
    }
    Ok(())
}

/// Runs a world and adds up the own displacement of every start body. arm: base | drive (full nerve and command on
/// half of the muscular bodies) | still (strokes off in even ids).
fn net(path: &str, profile: &str, arm: &str, ticks: u64, out: &str) -> anyhow::Result<()> {
    struct R { tr: bool, bed0: bool, mus: f64, neu: f64, nodes: usize, z0: f64, z: f64, path: f64, d: [f64; 2], best: f64, ticks: u32, strokes: u32, paid: i64, fx: u64, ig: u64, ox: u64, fxe: u64, ige: u64, oxe: u64, births: u32, bio: i64, seg: [f64; 2], net8: f64 }
    let mut w = load(path, profile)?;
    w.step().map_err(anyhow::Error::msg)?;
    w.life.track_ecology_ledger = true;
    w.life.track_stroke_telemetry = true;
    if arm == "still" { let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).filter(|i| i % 2 == 0).collect(); w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(ids); }
    let mut b: BTreeMap<u64, R> = BTreeMap::new();
    for o in &w.life.organisms {
        let e = &w.env_buf()[o.cell];
        if o.sessile_anchored || o.land.is_some() || e.elevation_m >= e.sea_level_m { continue; }
        let m = o.expr.muscle > 0.02 && o.nodes > 1;
        let z = o.position[2] - e.elevation_m;
        b.insert(o.id, R { tr: if arm == "still" { o.id % 2 == 0 } else { m && splitmix(o.id ^ 0xA11CE) % 2 == 0 }, bed0: low_z(o) - e.elevation_m < 1e-5, mus: o.expr.muscle, neu: o.expr.neural, nodes: o.nodes, z0: z, z, path: 0.0, d: [0.0; 2], best: 0.0, ticks: 0, strokes: 0, paid: 0,
            fx: o.fixed, ig: o.ingested, ox: o.oxidized + o.fermented, fxe: o.fixed, ige: o.ingested, oxe: o.oxidized + o.fermented, births: 0, bio: o.biomass, seg: [0.0; 2], net8: 0.0 });
    }
    for k in 1..=ticks {
        if arm == "drive" { for o in &mut w.life.organisms { if b.get(&o.id).map_or(false, |r| r.tr) && !o.sessile_anchored && o.land.is_none() {
            o.expr.neural = o.expr.neural.max(0.12);
            let fb = &mut o.brain.forebrain;
            fb.w_act[0] = [0.0; 24]; fb.w_act[1] = [0.0; 24]; fb.w_reflex[0] = [0.0; 8]; fb.w_reflex[1] = [0.0; 8];
            fb.w_reflex[0][0] = 2.5; o.action_vec[0] = 2.5f64.tanh(); o.action_vec[1] = 0.0;
        } } }
        w.step().map_err(anyhow::Error::msg)?;
        for x in &w.life.last_step_paid_strokes { if let Some(r) = b.get_mut(&x.org_id) { r.paid += x.paid_uj; r.strokes += 1; } }
        for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { if let Some(r) = b.get_mut(&p) { r.births += 1; } } }
        for o in &w.life.organisms { if let Some(r) = b.get_mut(&o.id) {
            r.ticks += 1; if o.active_speed_ms.is_finite() { r.path += o.active_speed_ms * DT; }
            let v = o.step_vel_ms; if v[0].is_finite() && v[1].is_finite() { r.d[0] += v[0] * DT; r.d[1] += v[1] * DT; r.seg[0] += v[0] * DT; r.seg[1] += v[1] * DT; }
            if k % 256 == 0 { r.net8 += r.seg[0].hypot(r.seg[1]); r.seg = [0.0; 2]; }
            r.best = r.best.max(r.d[0].hypot(r.d[1])); r.z = o.position[2] - w.env_buf()[o.cell].elevation_m;
            r.fxe = o.fixed; r.ige = o.ingested; r.oxe = o.oxidized + o.fermented; r.bio = o.biomass;
        } }
    }
    let live: HashMap<u64, ()> = w.life.organisms.iter().map(|o| (o.id, ())).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "id\ttreated\tbed0\tmuscle\tneural\tnodes\tz0\tz\tpath\tdx\tdy\tbest\tnet8\tticks\tstrokes\tpaid\tfixed\ting\tox\tbirths\tbio\talive")?;
    for (id, r) in &b { writeln!(f, "{id}\t{}\t{}\t{:.5}\t{:.5}\t{}\t{:.4}\t{:.4}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", u8::from(r.tr), u8::from(r.bed0), r.mus, r.neu, r.nodes, r.z0, r.z, r.path, r.d[0], r.d[1], r.best, r.net8, r.ticks, r.strokes, r.paid, r.fxe - r.fx, r.ige - r.ig, r.oxe - r.ox, r.births, r.bio, u8::from(live.contains_key(id)))?; }
    Ok(())
}

/// Warm-up, then the same world twice: strokes off in odd ids, then in even ids. Every start body is its own control.
fn mask2(path: &str, profile: &str, warm: u64, ticks: u64, out: &str) -> anyhow::Result<()> {
    #[derive(Default, Clone)]
    struct R { mus: f64, neu: f64, gut: f64, nodes: usize, cell: usize, bed: bool, still: bool, path: f64, ticks: u32, strokes: u32, paid: i64, fx: u64, ig: u64, ox: u64, fxe: u64, ige: u64, oxe: u64, births: u32, kids_alive: u32, kids_eaten: u32, alive: bool }
    let mut w0 = load(path, profile)?;
    for _ in 0..warm.max(1) { w0.step().map_err(anyhow::Error::msg)?; }
    w0.life.track_ecology_ledger = true;
    w0.life.track_stroke_telemetry = true;
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "off\tid\tstill\tmuscle\tneural\tgut\tnodes\tcell\tbed0\tpath\tticks\tstrokes\tpaid\tfixed\ting\tox\tbirths\tkids_alive\tkids_eaten\talive")?;
    for off in [1u64, 0] {
        let mut w = w0.clone();
        let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).filter(|i| i % 2 == off).collect();
        w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(ids);
        let k0 = w.life.predation_deaths;
        let mut b: BTreeMap<u64, R> = w.life.organisms.iter().map(|o| (o.id, R { mus: o.expr.muscle, neu: o.expr.neural, gut: gut(o), nodes: o.nodes, cell: o.cell, bed: low_z(o) - w.env_buf()[o.cell].elevation_m < 1e-5, still: o.id % 2 == off, fx: o.fixed, ig: o.ingested, ox: o.oxidized + o.fermented, ..Default::default() })).collect();
        let mut kids: HashMap<u64, [u64; 2]> = HashMap::new();
        let mut eaten: HashMap<u64, ()> = HashMap::new();
        for _ in 0..ticks {
            w.step().map_err(anyhow::Error::msg)?;
            for x in &w.life.last_step_paid_strokes { if let Some(r) = b.get_mut(&x.org_id) { r.paid += x.paid_uj; r.strokes += 1; } }
            for x in &w.life.last_step_births { kids.insert(x.child_id, [x.parent_a, x.parent_b]); for p in [x.parent_a, x.parent_b] { if let Some(r) = b.get_mut(&p) { r.births += 1; } } }
            for d in w.life.recent_deaths.iter().rev().take(256).chain(w.life.pending_deaths.iter()) { if d.cause as u8 == 5 { eaten.insert(d.id, ()); } }
            for o in &w.life.organisms { if let Some(r) = b.get_mut(&o.id) { r.ticks += 1; if o.active_speed_ms.is_finite() { r.path += o.active_speed_ms * DT; } r.fxe = o.fixed; r.ige = o.ingested; r.oxe = o.oxidized + o.fermented; } }
        }
        let live: HashMap<u64, ()> = w.life.organisms.iter().map(|o| (o.id, ())).collect();
        for (k, p) in &kids { for q in p { if let Some(r) = b.get_mut(q) { r.kids_alive += u32::from(live.contains_key(k)); r.kids_eaten += u32::from(eaten.contains_key(k)); } } }
        for (id, r) in &mut b { r.alive = live.contains_key(id); }
        println!("off {off}: tick {} pop {} births {} eaten {}", w.tick, live.len(), kids.len(), w.life.predation_deaths - k0);
        for (id, r) in &b { if r.mus > 0.02 { writeln!(f, "{off}\t{id}\t{}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", u8::from(r.still), r.mus, r.neu, r.gut, r.nodes, r.cell, u8::from(r.bed), r.path, r.ticks, r.strokes, r.paid, r.fxe - r.fx, r.ige - r.ig, r.oxe - r.ox, r.births, r.kids_alive, r.kids_eaten, u8::from(r.alive))?; } }
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "reach" => reach(&a[2], &a[3], a.get(4).map_or(Ok(1), |x| x.parse())?),
        "net" => net(&a[2], &a[3], &a[4], a[5].parse()?, &a[6]),
        "mask2" => mask2(&a[2], &a[3], a[4].parse()?, a[5].parse()?, &a[6]),
        _ => anyhow::bail!("mode"),
    }
}
