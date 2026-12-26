// Second route to the claims of the wave study (who, pay, steer). Not part of the engine. Read with an_refute.py.
// aim WORLD OUT TICKS GAIN: does a brain that must come to the light do so in the real sea? The truth is the light at the body when it is put a
//   little to each side, not the eye. GAIN up to 2.5 goes into the turning weight; larger ones into the command itself, from the eye's own smoothed difference.
// strokes WORLD OUT TICKS: every grown free body with muscle gets nerve and a full fixed command; half swim and pay, half are held still; then the halves change.
// own WORLD OUT TICKS: the swimmers as they are, against the same with their direction weights turned round: climb towards the light in their own water.
// eye WORLD OUT TICKS: full strokes with a fixed command to the right or to the left, in the real sea: does the body turn that way, does it go where its frame
//   says forward is, and is the light its eye calls right really on the right hand of the way it goes?
// turn WORLD OUT [N]: single bodies in open water by the engine's own mechanics, without weight as in the swim test and with weight as in the sea:
//   do they turn as told, and does a hand-made command bring them to a light from one side?
// fall WORLD OUT TICKS: nobody strokes; muscle 0.019 against 0.021 in the working body: how fast do the same bodies sink, and what does their shape say?
use sim_life::brain::SegmentCpg;
use sim_life::mechanics::{Mechanics, MediumProps, StepEnv};
use sim_life::{compute_funded_actuation_with_turn_prepaid, local_water_current_3d, ActuatorMaskDiag, Organism};
use sim_world::World;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
type R = anyhow::Result<()>;
const DT: f64 = 1.0 / 32.0;
const SIDE: f64 = 0.3;

fn load(path: &str) -> anyhow::Result<World> {
    let mut w: World = world_server::history::unpack(&std::fs::read(path)?)?;
    w.life.track_ecology_ledger = true; w.life.track_stroke_telemetry = true;
    Ok(w)
}
fn step(w: &mut World) -> R { w.step().map_err(anyhow::Error::msg) }
fn coin(id: u64) -> bool { let mut z = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5EED_0BAD; z ^= z >> 29; z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9); (z >> 40) & 1 == 1 }
fn ends(o: &Organism) -> (f64, f64) {
    if o.mechanics.pos.is_empty() { let r = o.root_r_p_fast(); return (o.position[2] - r, o.position[2] + r); }
    o.mechanics.pos.iter().zip(&o.mechanics.radii).fold((f64::MAX, f64::MIN), |(a, b), (p, r)| (a.min(p[2] - r), b.max(p[2] + r)))
}
/// 0 surface, 1 bed, 2 mid-water
fn place(w: &World, o: &Organism) -> u8 { let e = &w.env_buf()[o.cell]; let (lo, hi) = ends(o); if e.sea_level_m - hi < 0.02 { 0 } else if lo - e.elevation_m < 0.02 { 1 } else { 2 } }
fn free(w: &World, o: &Organism) -> bool { let e = &w.env_buf()[o.cell]; o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && e.elevation_m < e.sea_level_m }
fn swims(o: &Organism) -> bool { o.expr.muscle > 0.02 && o.expr.neural > 1e-4 && o.cpg.amplitude > 0.02 }
fn kin(o: &Organism) -> String { o.genome.loci.iter().map(|l| l.innovation.to_string()).collect::<Vec<_>>().join(",") }
/// Slope of the light in x and y at the body, by putting the body itself aside. The field stands still meanwhile, its own shade too, the same for both sides.
fn slope(w: &mut World, i: usize) -> [f64; 3] {
    let p = w.life.organisms[i].position; let mut g = [0.0; 3];
    for d in 0..2 {
        let mut v = [0.0; 2];
        for (k, s) in [SIDE, -SIDE].iter().enumerate() { w.life.organisms[i].position[d] = p[d] + s; v[k] = w.life.organism_local_par_3d(i, w.env_buf()); w.life.organisms[i].position = p; }
        g[d] = (v[0] - v[1]) / (2.0 * SIDE);
    }
    g[2] = w.life.organism_local_par_3d(i, w.env_buf()); g
}

#[derive(Default, Clone)]
struct Q { head: String, tr: bool, n: u32, climb: f64, own: [f64; 3], path: f64, water: f64, light: f64, nl: u32, con: f64, g: [f64; 2], f0: u64, i0: u64, x0: u64, f: u64, i: u64, x: u64, births: u32, paid: i64, z: f64, turn: f64, bed: u32, last: u64, vmid: f64, nmid: u32 }
fn head(w: &World, o: &Organism) -> String {
    let e = &w.env_buf()[o.cell]; let (lo, _) = ends(o);
    format!("{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.1}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}", o.id, o.cell, place(w, o), o.nodes, o.expr.muscle, o.expr.neural, o.live_density_kg_m3(), e.sea_level_m - o.position[2], lo - e.elevation_m, o.biomass, w.tick - o.birth_tick, u8::from(swims(o)), o.senescence_load_ppm(), kin(o))
}
const HEAD: &str = "id\tcell\tplace\tnodes\tmuscle\tneural\tdens\tdepth\tabove\tbio\tage\tswam\tsen\tkin";

/// mode: aim, own, strokes. In every arm half of the chosen are treated, in the second arm the other half.
fn run(mode: &str, path: &str, out: &str, ticks: u64, gain: f64) -> R {
    let mut w0 = load(path)?;
    for _ in 0..8 { step(&mut w0)?; }
    let pick: BTreeMap<u64, bool> = w0.life.organisms.iter().filter(|o| free(&w0, o) && match mode { "aim" => o.expr.muscle >= 0.05, "own" => swims(o), _ => o.expr.muscle > 0.02 }).map(|o| (o.id, coin(o.id))).collect();
    println!("{path} tick {} bodies {} chosen {}", w0.tick, w0.life.organisms.len(), pick.len());
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "arm\tt\ttreated\talive\tn\tclimb\townx\towny\townz\tpath\twater\tlight\tcontrast\tfixed\ting\tburnt\tbirths\tpaid\tzmean\tturn\tbed\tvmid\tnmid\t{HEAD}")?;
    for arm in 0..2 {
        let mut w = w0.clone();
        let tr = |id: u64| pick.get(&id).map(|c| *c == (arm == 0));
        if mode == "strokes" { w.life.actuator_mask_diag = ActuatorMaskDiag::new_suppress_listed(pick.keys().copied().filter(|i| tr(*i) == Some(false)).collect()); }
        if mode == "own" { for o in &mut w.life.organisms { if tr(o.id) == Some(true) { let b = &mut o.brain.forebrain; for k in [2, 3, 5] { b.w_reflex[1][k] = -b.w_reflex[1][k]; } } } }
        let mut m: BTreeMap<u64, Q> = BTreeMap::new();
        for o in &w0.life.organisms { if let Some(t) = tr(o.id) { m.insert(o.id, Q { head: head(&w0, o), tr: t, f0: o.fixed, i0: o.ingested, x0: o.oxidized + o.fermented, ..Q::default() }); } }
        for t in 1..=ticks {
            if mode != "own" { for o in &mut w.life.organisms { let Some(t) = tr(o.id) else { continue };
                o.expr.neural = o.expr.neural.max(0.12);
                let b = &mut o.brain.forebrain; let s = if t { 1.0 } else { -1.0 };
                b.w_act[0] = [0.0; 24]; b.w_act[1] = [0.0; 24]; b.w_reflex[0] = [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; b.w_reflex[1] = [0.0; 8];
                if mode == "aim" { if gain <= 2.5 { b.w_reflex[1][3] = (s * gain) as f32; } else { b.w_reflex[1][0] = (s * gain * b.optomotor_int).clamp(-1.5, 1.5) as f32; } }
            } }
            // the true slope of the light, new every 8 ticks
            if t % 8 == 1 && mode != "strokes" { for i in 0..w.life.organisms.len() { let id = w.life.organisms[i].id; if !m.contains_key(&id) { continue; } let g = slope(&mut w, i); let q = m.get_mut(&id).unwrap(); let n = g[0].hypot(g[1]); q.g = if n > 1e-9 { [g[0] / n, g[1] / n] } else { [0.0; 2] }; q.con += n / g[2].max(1e-6); q.light += g[2]; q.nl += 1; } }
            step(&mut w)?;
            for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { if let Some(q) = m.get_mut(&p) { q.births += 1; } } }
            for x in &w.life.last_step_paid_strokes { if let Some(q) = m.get_mut(&x.org_id) { q.paid += x.paid_uj; } }
            for i in 0..w.life.organisms.len() {
                let o = &w.life.organisms[i]; let Some(q) = m.get_mut(&o.id) else { continue };
                let e = &w.env_buf()[o.cell]; let u = local_water_current_3d(e, o.position[2]); let v = [o.step_vel_ms[0] - u[0], o.step_vel_ms[1] - u[1], o.step_vel_ms[2]];
                q.n += 1; q.last = t; q.f = o.fixed; q.i = o.ingested; q.x = o.oxidized + o.fermented; q.z += e.sea_level_m - o.position[2]; q.turn += o.action_vec[1].abs();
                let (lo, hi) = ends(o); q.bed += u32::from(lo - e.elevation_m < 1e-4);
                if v.iter().all(|x| x.is_finite()) { for d in 0..3 { q.own[d] += v[d] * DT; } q.climb += (v[0] * q.g[0] + v[1] * q.g[1]) * DT; q.water += u[0].hypot(u[1]) * DT; if lo - e.elevation_m > 0.02 && e.sea_level_m - hi > 0.02 { q.vmid += v[2]; q.nmid += 1; } }
                if o.active_speed_ms.is_finite() { q.path += o.active_speed_ms * DT; }
                if mode == "strokes" && w.tick % 8 == 0 { q.light += w.life.organism_local_par_3d(i, w.env_buf()); q.nl += 1; }
            }
            if t == ticks || t == ticks / 2 { for q in m.values() { let n = f64::from(q.n.max(1)); let l = f64::from(q.nl.max(1));
                writeln!(f, "{arm}\t{t}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.5}\t{}\t{}", u8::from(q.tr), u8::from(q.last == t), q.n, q.climb, q.own[0], q.own[1], q.own[2], q.path, q.water, q.light / l, q.con / l, q.f - q.f0, q.i - q.i0, q.x - q.x0, q.births, q.paid, q.z / n, q.turn / n, f64::from(q.bed) / n, q.vmid / f64::from(q.nmid.max(1)), q.nmid, q.head)?; } f.flush()?; }
        }
        println!("{out} arm {arm} bodies {}", w.life.organisms.len());
    }
    Ok(())
}

/// Area seen from above and from the side (mean of two sides) of the union of the balls of a body, by a grid of 0.25 mm or finer.
fn areas(o: &Organism) -> [f64; 2] {
    let p = &o.mechanics.pos; let r = &o.mechanics.radii; if p.is_empty() { return [0.0; 2]; }
    let one = |a: usize, b: usize| { let lo = |k: usize| p.iter().zip(r).map(|(q, r)| q[k] - r).fold(f64::MAX, f64::min); let hi = |k: usize| p.iter().zip(r).map(|(q, r)| q[k] + r).fold(f64::MIN, f64::max);
        let (x0, y0) = (lo(a), lo(b)); let h = ((hi(a) - x0).max(hi(b) - y0) / 200.0).max(1e-6); let (nx, ny) = (((hi(a) - x0) / h) as usize + 1, ((hi(b) - y0) / h) as usize + 1); let mut n = 0u64;
        for i in 0..nx { for j in 0..ny { let (x, y) = (x0 + (i as f64 + 0.5) * h, y0 + (j as f64 + 0.5) * h); if p.iter().zip(r).any(|(q, r)| (q[a] - x).powi(2) + (q[b] - y).powi(2) < r * r) { n += 1; } } } n as f64 * h * h };
    [one(0, 1), 0.5 * (one(0, 2) + one(1, 2))]
}
fn fall(path: &str, out: &str, ticks: u64) -> R {
    let mut w0 = load(path)?; w0.life.disable_actuator_strokes_diag = true;
    for _ in 0..8 { step(&mut w0)?; }
    // deep enough to fall for a while: at least 0.5 m of water below and 0.2 m above
    let pick: HashMap<u64, bool> = w0.life.organisms.iter().filter(|o| free(&w0, o) && o.nodes >= 2).filter(|o| { let e = &w0.env_buf()[o.cell]; let (lo, hi) = ends(o); lo - e.elevation_m > 0.5 && e.sea_level_m - hi > 0.2 && !o.mechanics.pos.is_empty() }).map(|o| (o.id, o.expr.muscle > 0.02)).collect();
    println!("{path} tick {} chosen {} with muscle {}", w0.tick, pick.len(), pick.values().filter(|x| **x).count());
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?); writeln!(f, "muscle_set\tn\tdz\thad\tvol\treq\ttop\tside\ttopend\tcrossed\t{HEAD}")?;
    for (name, x) in [("0.019", Some(0.019)), ("0.021", Some(0.021)), ("own", None)] {
        let mut w = w0.clone(); let mut m: BTreeMap<u64, (u32, f64, f64, u32)> = BTreeMap::new();
        let mut z: HashMap<u64, (f64, usize)> = w.life.organisms.iter().map(|o| (o.id, (o.position[2], o.cell))).collect();
        for _ in 0..ticks {
            if let Some(x) = x { for o in &mut w.life.organisms { if pick.contains_key(&o.id) { o.expr.muscle = x; } } }
            step(&mut w)?;
            for o in &w.life.organisms { if !pick.contains_key(&o.id) { continue; } let e = &w.env_buf()[o.cell]; let (lo, hi) = ends(o); let q = m.entry(o.id).or_default();
                let was = z.insert(o.id, (o.position[2], o.cell)).unwrap_or((o.position[2], o.cell));
                if was.1 != o.cell { q.3 += 1; continue; } if lo - e.elevation_m > 0.05 && e.sea_level_m - hi > 0.05 { q.0 += 1; q.1 += o.position[2] - was.0; } }
        }
        let end: HashMap<u64, f64> = w.life.organisms.iter().filter(|o| pick.contains_key(&o.id)).map(|o| (o.id, areas(o)[0])).collect();
        for o in &w0.life.organisms { let (Some(had), Some(q)) = (pick.get(&o.id), m.get(&o.id)) else { continue }; let (_, r) = o.live_density_and_radius_m(); let a = areas(o);
            writeln!(f, "{name}\t{}\t{:.6}\t{}\t{:.6e}\t{r:.6}\t{:.6e}\t{:.6e}\t{:.6e}\t{}\t{}", q.0, q.1, u8::from(*had), 4.0 / 3.0 * std::f64::consts::PI * r.powi(3), a[0], a[1], end.get(&o.id).copied().unwrap_or(0.0), q.3, head(&w0, o))?; }
    }
    Ok(())
}
fn eye(path: &str, out: &str, ticks: u64) -> R {
    let mut w0 = load(path)?; for _ in 0..8 { step(&mut w0)?; }
    let pick: BTreeMap<u64, bool> = w0.life.organisms.iter().filter(|o| free(&w0, o) && o.expr.muscle >= 0.05).map(|o| (o.id, coin(o.id))).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    // yaw: turn of the frame, turned: turn of the way itself; ahead: part of the way that is along the frame's forward; eye_*: mean product of the eye's own right-minus-left with
    // the true slope of the light across the frame (frame) and across the way of the body (way), and the sizes of both for a correlation
    writeln!(f, "arm\tright\tn\tyaw\tturned\tpath\tnet\tahead\teye_frame\teye_way\tq_eye\tq_frame\tq_way\tne\tagree_frame\tagree_way\tnagree\t{HEAD}")?;
    #[derive(Default, Clone)] struct P { n: u32, yaw: f64, last: f64, turned: f64, dir: Option<f64>, path: f64, net: f64, ahead: f64, w: [f64; 2], fw: [f64; 2], c: [f64; 5], ne: u32, ag: [u32; 3], opt: f64 }
    for arm in 0..2 {
        let mut w = w0.clone(); let mut m: BTreeMap<u64, P> = w.life.organisms.iter().filter(|o| pick.contains_key(&o.id)).map(|o| { let fr = o.body_frame(); (o.id, P { last: fr.forward[1].atan2(fr.forward[0]), ..P::default() }) }).collect();
        for t in 1..=ticks {
            for o in &mut w.life.organisms { let Some(c) = pick.get(&o.id) else { continue }; let s = if *c == (arm == 0) { 1.0 } else { -1.0 };
                o.expr.neural = o.expr.neural.max(0.12); let b = &mut o.brain.forebrain; b.w_act[0] = [0.0; 24]; b.w_act[1] = [0.0; 24]; b.w_reflex[0] = [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; b.w_reflex[1] = [1.2 * s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; }
            step(&mut w)?;
            for i in 0..w.life.organisms.len() {
                let id = w.life.organisms[i].id; if !m.contains_key(&id) { continue; }
                let (fr, opt, v) = { let o = &w.life.organisms[i]; let u = local_water_current_3d(&w.env_buf()[o.cell], o.position[2]); (o.body_frame(), o.brain.forebrain.optomotor_int, [o.step_vel_ms[0] - u[0], o.step_vel_ms[1] - u[1]]) };
                let g = if t % 32 == 0 { slope(&mut w, i) } else { [0.0; 3] };
                let q = m.get_mut(&id).unwrap(); let wrap = |x: f64| { let p = std::f64::consts::PI; (x + p).rem_euclid(2.0 * p) - p };
                let h = fr.forward[1].atan2(fr.forward[0]); q.yaw += wrap(h - q.last); q.last = h; q.n += 1; let _ = opt;
                q.w[0] += v[0] * DT; q.w[1] += v[1] * DT; q.fw[0] += fr.forward[0] / 32.0; q.fw[1] += fr.forward[1] / 32.0; q.path += v[0].hypot(v[1]) * DT; q.opt += opt / 32.0;
                if t % 32 == 0 { // one second: the way of about two and a half beats
                    let l = q.w[0].hypot(q.w[1]); q.net += l;
                    if l > 1e-4 { let d = q.w[1].atan2(q.w[0]); if let Some(p) = q.dir { q.turned += wrap(d - p); } q.dir = Some(d); q.ahead += q.w[0] * q.fw[0] + q.w[1] * q.fw[1];
                        let rf = [fr.right[0], fr.right[1]]; let rw = [q.w[1] / l, -q.w[0] / l]; // clockwise of the way seen from above
                        let (a, b) = ((g[0] * rf[0] + g[1] * rf[1]) / g[2].max(1e-6), (g[0] * rw[0] + g[1] * rw[1]) / g[2].max(1e-6)); let e = q.opt;
                        q.c[0] += e * a; q.c[1] += e * b; q.c[2] += e * e; q.c[3] += a * a; q.c[4] += b * b; q.ne += 1;
                        if e.abs() > 1e-4 && a.abs() > 1e-3 { q.ag[2] += 1; q.ag[0] += u32::from(e * a > 0.0); q.ag[1] += u32::from(e * b > 0.0); } }
                    q.w = [0.0; 2]; q.fw = [0.0; 2]; q.opt = 0.0;
                }
            }
        }
        for o in &w0.life.organisms { let Some(c) = pick.get(&o.id) else { continue }; let q = &m[&o.id];
            writeln!(f, "{arm}\t{}\t{}\t{:.4}\t{:.4}\t{:.5}\t{:.5}\t{:.5}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{:.4e}\t{}\t{}\t{}\t{}\t{}", u8::from(*c == (arm == 0)), q.n, q.yaw, q.turned, q.path, q.net, q.ahead, q.c[0], q.c[1], q.c[2], q.c[3], q.c[4], q.ne, q.ag[0], q.ag[1], q.ag[2], head(&w0, o))?; }
    }
    Ok(())
}
/// One body, 256 ticks. rule 0: fixed command `s`; 1: command from the light (along +x) on the right hand of the body's own frame; 2: the same with the level frame of the swim test.
fn alone(o: &Organism, g: f64, rule: u8, s: f64, h0: f64) -> [f64; 8] {
    let n = o.nodes.min(o.graph.nodes.len()).min(32); let muscle = (10.0 * o.expr.muscle).tanh();
    let env = StepEnv { water: MediumProps::water(), air: MediumProps::air(0.6), sea_level_m: 1e6, ground_z_m: -1e6, ground_mu: 0.0, gravity_ms2: g, current: [0.0; 3], wind: [0.0; 3] };
    let mut b = Mechanics::default(); b.swim_pitched = o.mechanics.swim_pitched;
    for _ in 0..n { b.append_with_yaw(&o.graph, [0.0; 3], 0.0); }
    let f0 = b.cached_rest_forward_angle(&o.graph); b.rotate_about_center_z(h0 - f0);
    let (mut c, mut rest, c0) = (SegmentCpg::default(), 0.0, b.center());
    let (mut head, mut own, mut yaw, mut up, mut path, mut ahead) = (h0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let frame = |b: &Mechanics, h: f64| b.cosserat_body_frame().unwrap_or(([h.cos(), h.sin(), 0.0], [h.sin(), -h.cos(), 0.0], [0.0, 0.0, 1.0]));
    let mut fr = frame(&b, head);
    for _ in 0..256 {
        let turn = match rule { 0 => s, 1 => (1.5 * s * fr.1[0]).clamp(-1.0, 1.0), _ => (1.5 * s * head.sin()).clamp(-1.0, 1.0) } * 0.85;
        c.step_intero(1.0, turn, 1.0, DT);
        let (f, next) = compute_funded_actuation_with_turn_prepaid(c.amplitude, muscle, c.turn, n, 50_000_000, rest); rest = next;
        let (d, y, fw, _, _) = b.step_3d_driven_cpg_bounds_budget(&o.graph, &c.outputs, f.act_scale, f.turn_bias, &env, None);
        if let Some(y) = y { let p = std::f64::consts::PI; let h = y + fw; yaw += (h - head + p).rem_euclid(2.0 * p) - p; head = h; }
        let q = frame(&b, head); own += (0..3).map(|k| (q.0[k] - fr.0[k]) * fr.1[k]).sum::<f64>(); fr = q; up += fr.2[2] / 256.0; path += d[0].hypot(d[1]); ahead += d[0] * fr.0[0] + d[1] * fr.0[1];
    }
    let e = b.center(); [e[0] - c0[0], e[1] - c0[1], e[2] - c0[2], yaw, own, up, path, ahead]
}
fn turn(path: &str, out: &str, limit: usize) -> R {
    let mut w = load(path)?; for _ in 0..8 { step(&mut w)?; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "g\tyaw_right\tyaw_left\town_right\town_left\tup_right\tup_left\tdz\tto1\taway1\tto2\taway2\tpath\tahead\tupl\tcopies\tprobe_sign\t{HEAD}")?;
    let mut n: BTreeMap<(u64, usize), u32> = BTreeMap::new();
    let mut v: Vec<&Organism> = w.life.organisms.iter().filter(|o| free(&w, o) && o.expr.muscle >= 0.05).collect(); for o in &v { *n.entry((o.genome_hash(), o.nodes)).or_default() += 1; }
    v.sort_by_key(|o| (!swims(o), coin(o.id), o.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32)); let mut seen = std::collections::BTreeSet::new();
    for o in v { if seen.len() >= limit { break; } if !seen.insert((o.genome_hash(), o.nodes)) { continue; }
        // the steering sign the engine has given this plan by its own probe
        let sign = { let n = o.nodes.min(o.graph.nodes.len()).min(32); let mut b = Mechanics::default(); b.swim_pitched = o.mechanics.swim_pitched; for _ in 0..n { b.append_with_yaw(&o.graph, [0.0; 3], 0.0); } b.cached_turn_sign(&o.graph) };
        for g in [0.0, 9.81] {
            let (r, l) = (alone(o, g, 0, 1.0, 0.4), alone(o, g, 0, -1.0, 0.4)); let mut m = [0.0; 7];
            // eight start headings
            for k in 0..8 { let h = 0.2 + k as f64 * std::f64::consts::TAU / 8.0; for (j, (rule, s)) in [(1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)].iter().enumerate() { let q = alone(o, g, *rule, *s, h); m[j] += q[0] / 8.0; if j == 0 { m[4] += q[6] / 8.0; m[5] += q[7] / 8.0; m[6] += q[5] / 8.0; } } }
            writeln!(f, "{g}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.3}\t{:.3}\t{:.4}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.3}\t{}\t{sign}\t{}", r[3], l[3], r[4], l[4], r[5], l[5], r[2], m[0], m[1], m[2], m[3], m[4], m[5], m[6], n[&(o.genome_hash(), o.nodes)], head(&w, o))?;
        }
    }
    Ok(())
}
fn main() -> R {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        m @ ("aim" | "own" | "strokes") => run(m, &a[2], &a[3], a[4].parse()?, a.get(5).map_or(Ok(1.4), |x| x.parse())?),
        "eye" => eye(&a[2], &a[3], a[4].parse()?),
        "turn" => turn(&a[2], &a[3], a.get(4).map_or(Ok(200), |x| x.parse())?),
        "fall" => fall(&a[2], &a[3], a[4].parse()?),
        _ => anyhow::bail!("aim | own | strokes | eye | turn | fall"),
    }
}
