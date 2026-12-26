// Second route for experiment 5.3 (entries 8c and 8d of docs/EVOLUTION_ROUNDS.md): the law written again from its constants. Not part of the engine.
use sim_life::{EnvCell, Organism, ShTransport};
use sim_world::World;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
const DT: f64 = 1.0 / 32.0;
type E = anyhow::Error;
fn load(p: &str) -> anyhow::Result<World> {
    let mut w = world_server::history::unpack(&std::fs::read(p)?)?;
    let mut s = w.life.physics_switches();
    match std::env::var("LAW").unwrap_or_else(|_| "renew".into()).as_str() { "renew" => s.use_water_renewal = true, "lid" => w.life.surface_lid_only_diag = true, _ => {} }
    w.life.set_physics_switches(&s);
    w.life.track_stroke_telemetry = true; w.life.track_ecology_ledger = true;
    Ok(w)
}
fn step(w: &mut World) -> anyhow::Result<()> { w.step().map_err(E::msg)?; Ok(()) }
fn mix(x: u64) -> u64 { let mut z = x.wrapping_mul(0xD6E8FEB86659FD93); z ^= z >> 32; z = z.wrapping_mul(0xD6E8FEB86659FD93); z ^ (z >> 32) }
fn ext(o: &Organism) -> (f64, f64) {
    if o.mechanics.pos.is_empty() { let r = o.root_r_p_fast(); return (o.position[2] - r, o.position[2] + r); }
    let (mut a, mut b) = (f64::MAX, f64::MIN);
    for (p, r) in o.mechanics.pos.iter().zip(&o.mechanics.radii) { a = a.min(p[2] - r); b = b.max(p[2] + r); }
    (a, b)
}
// own writing of the law, from the constants in the round
fn rel(u: f64) -> f64 { let c = 0.6 * (0.014f64 / 1.05e-6).sqrt() * (1.05e-6f64 / 1.6e-9).cbrt(); let s = |u: f64| 2.0 + c * (u * u + 0.0015f64 * 0.0015).sqrt().sqrt(); s(u.min(0.05)) / s(0.015) }
fn wall(u0: f64, h: f64) -> f64 { if u0 <= 0.0 || h <= 0.0 { return 0.0; } if h >= 0.25 { return u0; } let nu = 1.05e-6; let us = (u0 / 8.3 * (nu / 0.25f64).powf(1.0 / 7.0)).powf(7.0 / 8.0); let y = h * us / nu; (us * y.min(8.3 * y.powf(1.0 / 7.0))).min(u0) }
fn n3(v: [f64; 3]) -> f64 { (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() }
fn slip(o: &Organism, e: &EnvCell) -> [f64; 3] { // water of the model at the height of the body
    let s = ((o.position[2] - e.elevation_m).max(0.0) * 4.0).min(1.0); let f = s * s * (3.0 - 2.0 * s);
    [o.step_vel_ms[0] - f * e.current_uv[0], o.step_vel_ms[1] - f * e.current_uv[1], o.step_vel_ms[2]]
}
#[derive(Clone, Copy, Default)]
struct M { v: [f64; 3], n: f64, cell: usize, tick: u64 }
impl M {
    fn put(&mut self, r: [f64; 3], cell: usize, blocked: Option<[f64; 2]>, first: bool, before: bool) {
        let cap = |r: [f64; 3]| { let l = n3(r); if l > 0.05 { r.map(|x| x * 0.05 / l) } else { r } };
        let r = if before { cap(r) } else { r };
        if first || self.n == 0.0 { *self = M { v: if blocked.is_some() && !before { [0.0; 3] } else { cap(r) }, n: 1.0, cell, tick: self.tick }; return; }
        if cell != self.cell { let l = n3(r); if l > 0.0 { let k = n3(self.v) / l; self.v = r.map(|x| x * k); } self.cell = cell; }
        if let Some(n) = blocked { if !before { let a = (self.v[0] * n[0] + self.v[1] * n[1]).max(0.0); self.v[0] -= a * n[0]; self.v[1] -= a * n[1]; } return; }
        self.n = (self.n + 1.0).min(128.0);
        for d in 0..3 { self.v[d] += (r[d] - self.v[d]) / self.n; }
        self.v = cap(self.v);
    }
}
#[derive(Clone, Default)]
struct R { tr: bool, cell: usize, surf0: bool, bed0: bool, anch0: bool, mus: f64, nerve: f64, len: usize, f0: u64, i0: u64, x0: u64, b0: i64, a0: i64, f: u64, i: u64, x: u64, b: i64, a: i64, paid: i64, ns: u32, last: u64, n: u32, surf: u32, bed: u32, anch: u32,
    m0: M, m1: M, m2: M, own: f64, se: f64, s0: f64, s1: f64, s2: f64, re: f64, r0: f64, r1: f64, r2: f64, mom: f64, dry: u32, noentry: u32, over: u32, edge: u32, resets: u32, young: u32, births: u32 }
/// Crossover: the same start goes on twice; in run A one random half of the muscular bodies strokes at full command, in run B the other half.
fn cross(path: &str, warm: u64, skip: u64, count: u64, cmd: f64, out: &str) -> anyhow::Result<()> {
    let mut w0 = load(path)?;
    for _ in 0..warm { step(&mut w0)?; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "arm\tid\tdriven\tcell\tsurf0\tbed0\tanch0\tmuscle\tnerve\tnodes\tticks\tcount\tfixed\ting\tox\tdbio\tdatp\tpaid\tstrokes\tsurff\tbedf\tanchf\tspeed_eng\tspeed0\tspeed1\tspeed2\trel_eng\trel0\trel1\trel2\tmoment\tover\tresets\tyoungn\tbirths\tdry\tnoentry\tedge")?;
    for arm in [0u64, 1] {
        let mut w = w0.clone();
        let mut b: BTreeMap<u64, R> = BTreeMap::new();
        for o in &w.life.organisms {
            if o.land.is_some() || o.biomass <= 0 { continue; }
            let e = &w.env_buf()[o.cell]; let (lo, hi) = ext(o);
            let m = o.expr.muscle > 0.02 && o.nodes > 1; let half = mix(o.id ^ 0x5353) >> 63;
            if !m { continue; }
            b.insert(o.id, R { tr: cmd > 0.0 && half == arm, cell: o.cell, surf0: !o.sessile_anchored && e.sea_level_m - hi < 1e-4, bed0: lo - e.elevation_m < 1e-5, anch0: o.sessile_anchored, mus: o.expr.muscle, nerve: o.expr.neural, len: o.nodes, ..R::default() });
        }
        for t in 0..skip + count {
            if cmd > 0.0 { for o in &mut w.life.organisms {
                if !b.get(&o.id).is_some_and(|r| r.tr) || o.sessile_anchored || o.land.is_some() { continue; }
                o.expr.neural = o.expr.neural.max(0.12);
                let x = &mut o.brain.forebrain; x.w_act[0] = [0.0; 24]; x.w_act[1] = [0.0; 24]; x.w_reflex[0] = [0.0; 8]; x.w_reflex[1] = [0.0; 8]; x.w_reflex[0][0] = cmd as f32;
                o.action_vec[0] = cmd.tanh(); o.action_vec[1] = 0.0;
            } }
            if t == skip { for o in &w.life.organisms { if let Some(r) = b.get_mut(&o.id) { r.f0 = o.fixed; r.i0 = o.ingested; r.x0 = o.oxidized + o.fermented; r.b0 = o.biomass; r.a0 = o.atp_uj; } } }
            step(&mut w)?;
            let on = t >= skip;
            if on { for x in &w.life.last_step_paid_strokes { if let Some(r) = b.get_mut(&x.org_id) { r.paid += x.paid_uj; r.ns += 1; } }
                for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { if let Some(r) = b.get_mut(&p) { r.births += 1; } } } }
            let eng: HashMap<u64, f64> = w.life.renewal_means().iter().map(|m| (m.id, n3(m.v))).collect();
            for o in &w.life.organisms {
                let Some(r) = b.get_mut(&o.id) else { continue };
                let e = &w.env_buf()[o.cell]; let (lo, hi) = ext(o); let s = slip(o, e);
                let wet = e.elevation_m < e.sea_level_m; if on { r.dry += u32::from(!wet); }
                if !o.sessile_anchored && o.land.is_none() && wet {
                    let rr = o.position[0].hypot(o.position[1]); let bl = ((rr - 1.98).abs() < 1e-9 || (rr - 1.48).abs() < 1e-9).then(|| [o.position[0] / rr, o.position[1] / rr]);
                    let first = r.m0.tick + 1 != w.tick; if on && first && r.n > 0 { r.resets += 1; }
                    r.m0.put(s, o.cell, bl, first, true); r.m0.tick = w.tick;
                    r.m1.put(s, o.cell, bl, first, false); r.m1.tick = w.tick;
                    r.m2.put(s, o.cell, bl, false, true); r.m2.tick = w.tick;
                    if on { r.own += 1.0; r.edge += u32::from(bl.is_some()); let v = eng.get(&o.id).copied().unwrap_or_else(|| { r.noentry += 1; n3(r.m0.v) }); r.se += v; r.s0 += n3(r.m0.v); r.s1 += n3(r.m1.v); r.s2 += n3(r.m2.v);
                        r.re += rel(v); r.r0 += rel(n3(r.m0.v)); r.r1 += rel(n3(r.m1.v)); r.r2 += rel(n3(r.m2.v)); r.mom += n3(s); r.over += u32::from(n3(s) > 0.05); r.young += u32::from(r.m0.n < 128.0); }
                }
                if on { r.n += 1; r.surf += u32::from(!o.sessile_anchored && e.sea_level_m - hi < 1e-4); r.bed += u32::from(lo - e.elevation_m < 1e-5); r.anch += u32::from(o.sessile_anchored);
                    r.last = w.tick; r.f = o.fixed; r.i = o.ingested; r.x = o.oxidized + o.fermented; r.b = o.biomass; r.a = o.atp_uj; }
            }
        }
        for (id, r) in &b { if r.n == 0 { continue; } let n = f64::from(r.n); let q = r.own.max(1.0);
            writeln!(f, "{arm}\t{id}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{count}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6e}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", u8::from(r.tr), r.cell, u8::from(r.surf0), u8::from(r.bed0), u8::from(r.anch0), r.mus, r.nerve, r.len, r.n,
                r.f - r.f0, r.i - r.i0, r.x - r.x0, r.b - r.b0, r.a - r.a0, r.paid, r.ns, f64::from(r.surf) / n, f64::from(r.bed) / n, f64::from(r.anch) / n, r.se / q, r.s0 / q, r.s1 / q, r.s2 / q, r.re / q, r.r0 / q, r.r1 / q, r.r2 / q, r.mom / q, r.over, r.resets, r.young, r.births, r.dry, r.noentry, r.edge)?; }
    }
    Ok(())
}
/// One ecology step from the same state with the law and with the uptake of r2, light made K times stronger so that whole units resolve the factor.
fn exact(path: &str, warm: u64, k: f64) -> anyhow::Result<()> {
    let mut w = load(path)?;
    let mut own: HashMap<u64, M> = HashMap::new();
    let mut seen: std::collections::HashSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
    let mut upd = |w: &World, own: &mut HashMap<u64, M>| { for o in &w.life.organisms { if o.sessile_anchored || o.land.is_some() { continue; } let e = &w.env_buf()[o.cell];
        let rr = o.position[0].hypot(o.position[1]); let bl = ((rr - 1.98).abs() < 1e-9 || (rr - 1.48).abs() < 1e-9).then(|| [o.position[0] / rr, o.position[1] / rr]);
        if !seen.contains(&o.id) { continue; } // new in this step: no motion of its own yet
        let m = own.entry(o.id).or_default(); let first = m.tick + 1 != w.tick; m.put(slip(o, e), o.cell, bl, first, std::env::var("OLDLAW").is_ok()); m.tick = w.tick; } seen = w.life.organisms.iter().map(|o| o.id).collect(); };
    for _ in 0..warm { step(&mut w)?; upd(&w, &mut own); }
    while w.tick % 8 != 7 { step(&mut w)?; upd(&w, &mut own); }
    w.life.photon_ratio *= k;
    let f0: HashMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, o.fixed)).collect();
    let mut old = w.clone(); old.life.sh_transport = ShTransport::NoFlow; old.life.surface_lid_only_diag = true;
    step(&mut w)?; step(&mut old)?; upd(&w, &mut own);
    let fo: HashMap<u64, u64> = old.life.organisms.iter().map(|o| (o.id, o.fixed)).collect();
    let eng: HashMap<u64, f64> = w.life.renewal_means().iter().map(|m| (m.id, n3(m.v))).collect();
    let (mut c, mut worst, mut dm, mut nm) = (BTreeMap::<&str, [f64; 5]>::new(), Vec::new(), 0.0f64, 0);
    for o in &w.life.organisms {
        let (Some(a), Some(b0), Some(b)) = (f0.get(&o.id), fo.get(&o.id), fo.get(&o.id)) else { continue }; let _ = b0;
        let e = &w.env_buf()[o.cell]; if o.land.is_some() || o.expr.chemo > 0.05 { continue; }
        let (lo, hi) = ext(o); let u0 = e.current_uv[0].hypot(e.current_uv[1]);
        let m = own.get(&o.id).filter(|m| m.tick == w.tick).map(|m| n3(m.v));
        if let (Some(m), Some(g)) = (m, eng.get(&o.id)) { dm = dm.max((m - g).abs()); nm += 1; }
        let h = if o.mechanics.pos.is_empty() { o.position[2] } else { o.mechanics.pos.iter().map(|p| p[2]).sum::<f64>() / o.mechanics.pos.len() as f64 } - e.elevation_m;
        let (cls, u) = if o.sessile_anchored { ("anchored", wall(u0, (o.canopy_height_m() / 2.0).max(o.root_r_p_fast()))) }
            else if lo - e.elevation_m <= 1e-6 { ("bed", m.unwrap_or(0.0).hypot(wall(u0, h))) }
            else if e.sea_level_m - hi < 1e-4 { ("surface", m.unwrap_or(f64::NAN)) } else { ("mid", m.unwrap_or(f64::NAN)) };
        let (law, r2) = ((o.fixed - a) as f64, (b - a) as f64); if r2 < 20.0 { continue; }
        let q = rel(u); let d = law - r2 * q; let ok = d.abs() <= 1.0 + q + 1e-6 * r2;
        let x = c.entry(cls).or_default(); x[0] += 1.0; x[1] += law; x[2] += r2; x[3] += r2 * q; x[4] += f64::from(u8::from(ok));
        if !ok { worst.push((d / (r2 * q), o.id, cls, law, r2, q, u)); println!("    detail id {} cell {} pos {:?} engine {:?} own {:?} nodes {} births before/after biomass {} depth {:.3} base_shading n/a", o.id, o.cell, o.position, eng.get(&o.id), own.get(&o.id).map(|m| (m.v, m.n, m.cell)), o.nodes, o.biomass, e.sea_level_m - e.elevation_m); }
        if let (Some(m), Some(g)) = (m, eng.get(&o.id)) { if (m - g).abs() > 5e-5 { println!("    speed differs id {} own {m:.6} engine {g:.6} class {cls} pos r {:.4} own n {}", o.id, o.position[0].hypot(o.position[1]), own[&o.id].n); } }
    }
    println!("{path} tick {}: engine mean speed against own reckoning, {nm} bodies, largest difference {dm:.3e} m/s", w.tick);
    for (k, x) in c { println!("  {k:9} bodies {:5}  law/r2 {:.4}  own factor {:.4}  within rounding {:.4}", x[0], x[1] / x[2], x[3] / x[2], x[4] / x[0]); }
    worst.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs())); for x in worst.iter().take(12) { println!("    off {:+.3} {:?}", x.0, x); }
    println!("  units not matched: {}", worst.len());
    Ok(())
}
/// Every tick of some floating bodies that are put back from an edge.
fn trace(path: &str, warm: u64, ticks: u64) -> anyhow::Result<()> {
    let mut w = load(path)?; for _ in 0..warm { step(&mut w)?; }
    let at = |o: &sim_life::Organism| { let r = o.position[0].hypot(o.position[1]); (r - 1.98).abs() < 1e-9 || (r - 1.48).abs() < 1e-9 };
    let ids: Vec<u64> = w.life.organisms.iter().filter(|o| !o.sessile_anchored && o.land.is_none() && at(o) && w.env_buf()[o.cell].sea_level_m - ext(o).1 < 1e-4).map(|o| o.id).take(2).collect();
    let (mut a, mut b): (HashMap<u64, M>, HashMap<u64, M>) = Default::default();
    for t in 0..ticks { step(&mut w)?; let g: HashMap<u64, f64> = w.life.renewal_means().iter().map(|m| (m.id, n3(m.v))).collect();
        for o in &w.life.organisms { if !ids.contains(&o.id) { continue; } let e = &w.env_buf()[o.cell]; let s = slip(o, e); let bl = at(o).then(|| { let r = o.position[0].hypot(o.position[1]); [o.position[0] / r, o.position[1] / r] });
            a.entry(o.id).or_default().put(s, o.cell, bl, false, true); b.entry(o.id).or_default().put(s, o.cell, bl, false, false);
            if t < 48 { println!("{} id {} cell {} r {:.4} put back {} step_vel [{:.4} {:.4} {:.4}] current [{:.4} {:.4}] slip [{:.4} {:.4} {:.4}] = {:.4} | engine {:.5} limit first {:.5} mean first {:.5}", w.tick, o.id, o.cell, o.position[0].hypot(o.position[1]), bl.is_some(), o.step_vel_ms[0], o.step_vel_ms[1], o.step_vel_ms[2], e.current_uv[0], e.current_uv[1], s[0], s[1], s[2], n3(s), g.get(&o.id).copied().unwrap_or(-1.0), n3(a[&o.id].v), n3(b[&o.id].v)); } } }
    for i in ids { if let (Some(a), Some(b)) = (a.get(&i), b.get(&i)) { println!("end id {i}: limit first {:.5} mean first {:.5}", n3(a.v), n3(b.v)); } } Ok(())
}
/// Bodies put back from an impassable edge: how many, do they stroke, and what the law pays them against their true way.
fn edge(path: &str, warm: u64, ticks: u64) -> anyhow::Result<()> {
    let mut w = load(path)?; for _ in 0..warm { step(&mut w)?; }
    let mut m: HashMap<u64, (u32, u32, u32, f64, u32, u32, f64)> = HashMap::new();
    for _ in 0..ticks { step(&mut w)?; let paid: std::collections::HashSet<u64> = w.life.last_step_paid_strokes.iter().map(|x| x.org_id).collect();
        let g: HashMap<u64, f64> = w.life.renewal_means().iter().map(|m| (m.id, n3(m.v))).collect();
        for o in &w.life.organisms { if o.sessile_anchored || o.land.is_some() { continue; } let Some(u) = g.get(&o.id) else { continue }; let x = m.entry(o.id).or_default();
            x.0 += 1; let rr = o.position[0].hypot(o.position[1]); x.1 += u32::from((rr - 1.98).abs() < 1e-9 || (rr - 1.48).abs() < 1e-9); x.2 += u32::from(paid.contains(&o.id)); x.3 += u; let e = &w.env_buf()[o.cell]; let (lo, hi) = ext(o); x.4 += u32::from(e.sea_level_m - hi < 1e-4); x.5 += u32::from(lo - e.elevation_m < 1e-5); x.6 += e.current_uv[0].hypot(e.current_uv[1]); } }
    let mut c = BTreeMap::<(&str, &str, bool), (u32, f64, f64, f64)>::new();
    for x in m.values() { let q = f64::from(x.1) / f64::from(x.0); let k = if x.1 == 0 { "0 never" } else if q < 0.02 { "1 below 2 %" } else if q < 0.2 { "2 2 to 20 %" } else { "3 above 20 %" }; let u = x.3 / f64::from(x.0); let cl = if x.4 * 5 > x.0 * 4 { "surface" } else if x.5 * 5 > x.0 * 4 { "bed" } else { "other" }; let e = c.entry((cl, k, x.2 > 0)).or_default(); e.0 += 1; e.1 += u; e.2 += rel(u); e.3 += x.6 / f64::from(x.0); }
    println!("{path}: free bodies by the share of ticks put back from an edge (share, strokes at least once): bodies, mean lasting speed mm/s, mean factor");
    for (k, e) in c { println!("  {k:?} {} {:.3} {:.3} current mm/s {:.1}", e.0, 1e3 * e.1 / f64::from(e.0), e.2 / f64::from(e.0), 1e3 * e.3 / f64::from(e.0)); } Ok(())
}
fn miss(path: &str, warm: u64, ticks: u64) -> anyhow::Result<()> {
    let mut w = load(path)?; for _ in 0..warm { step(&mut w)?; }
    let (mut n, mut anch) = (0u64, 0u64);
    for _ in 0..ticks { let before: HashMap<u64, (bool, i64, usize)> = w.life.organisms.iter().map(|o| (o.id, (o.sessile_anchored, o.biomass, o.cell))).collect(); step(&mut w)?; if w.tick % 8 != 0 { continue; }
        let eng: std::collections::HashSet<u64> = w.life.renewal_means().iter().map(|m| m.id).collect();
        for o in &w.life.organisms { let e = &w.env_buf()[o.cell]; let Some(b) = before.get(&o.id) else { continue };
            if eng.contains(&o.id) || o.sessile_anchored || o.land.is_some() || e.elevation_m >= e.sea_level_m { continue; }
            n += 1; anch += u64::from(b.0); if n < 12 { println!("tick {} id {} before {:?} now biomass {} cell {} nodes {} slip {:.4} current {:?}", w.tick, o.id, b, o.biomass, o.cell, o.nodes, o.fluid_slip_ms, e.current_uv); } } }
    println!("{path}: free in water at an ecology step without an entry: {n}, of them anchored one tick before {anch}"); Ok(())
}
/// Distribution of the momentary speed of every free body: how often and how far above the limit, and by whom.
fn fast(path: &str, warm: u64, ticks: u64) -> anyhow::Result<()> {
    let mut w = load(path)?; for _ in 0..warm { step(&mut w)?; }
    let mut h = BTreeMap::<(&str, bool, usize), u64>::new(); let mut top: Vec<(f64, u64, u64, bool, [f64; 3], f64)> = Vec::new();
    for _ in 0..ticks { let p: HashMap<u64, bool> = HashMap::new(); let _ = p; step(&mut w)?; let paid: std::collections::BTreeSet<u64> = w.life.last_step_paid_strokes.iter().map(|x| x.org_id).collect();
        for o in &w.life.organisms { if o.sessile_anchored || o.land.is_some() { continue; } let e = &w.env_buf()[o.cell]; let (lo, hi) = ext(o); let s = n3(slip(o, e));
            let k = if e.sea_level_m - hi < 1e-4 { "surface" } else if lo - e.elevation_m < 1e-5 { "bed" } else { "mid" };
            let b = [0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0].iter().position(|x| s < *x).unwrap_or(7); let st = paid.contains(&o.id);
            *h.entry((k, st, b)).or_default() += 1; if s > 0.2 && ![1.98, 1.48].iter().any(|q| (o.position[0].hypot(o.position[1]) - q).abs() < 1e-9) { top.push((s, o.id, w.tick, st, slip(o, e), o.position[0].hypot(o.position[1]))); } } }
    for (k, v) in h { println!("{k:?} {v}"); }
    top.sort_by(|a, b| b.0.total_cmp(&a.0)); println!("above 0.2 m/s: {}", top.len()); for t in top.iter().take(15) { println!("{t:?}"); }
    let _ = DT; Ok(())
}
/// Does the velocity that the law sees add up to the way a body really goes? Windows of 128 ticks inside one cell, never put back, never anchored.
/// Way by the root position and by the middle of all nodes; paid way = sum of step_vel_ms. All muscular bodies stroke when cmd > 0.
fn real(path: &str, warm: u64, ticks: u64, cmd: f64) -> anyhow::Result<()> {
    let mut w = load(path)?; for _ in 0..warm { step(&mut w)?; }
    let mid = |o: &Organism| -> [f64; 3] { let p = &o.mechanics.pos; if p.is_empty() { return o.position; } let n = p.len() as f64; std::array::from_fn(|d| p.iter().map(|x| x[d]).sum::<f64>() / n) };
    #[derive(Clone)] struct W { cell: usize, p: [f64; 3], c: [f64; 3], sum: [f64; 3], flow: [f64; 3], n: u32, k: [u32; 3], paid: u32, nodes: usize }
    let mut m: HashMap<u64, W> = HashMap::new();
    // class, stroking -> count, mean |error| root, mean |error| middle, mean paid speed, mean real speed (relative to water), mean extra factor, largest error
    let mut h: BTreeMap<(&str, bool), Vec<[f64; 6]>> = BTreeMap::new(); let mut top: Vec<(f64, u64, &str, bool, [f64; 3], [f64; 3], [f64; 3], usize)> = Vec::new();
    for _ in 0..ticks {
        if cmd > 0.0 { for o in &mut w.life.organisms { if o.expr.muscle <= 0.02 || o.nodes < 2 || o.sessile_anchored || o.land.is_some() { continue; }
            o.expr.neural = o.expr.neural.max(0.12); let x = &mut o.brain.forebrain; x.w_act[0] = [0.0; 24]; x.w_act[1] = [0.0; 24]; x.w_reflex[0] = [0.0; 8]; x.w_reflex[1] = [0.0; 8]; x.w_reflex[0][0] = cmd as f32; o.action_vec[0] = cmd.tanh(); o.action_vec[1] = 0.0; } }
        step(&mut w)?;
        let paid: std::collections::BTreeSet<u64> = w.life.last_step_paid_strokes.iter().map(|x| x.org_id).collect();
        let mut keep: HashMap<u64, W> = HashMap::new();
        for o in &w.life.organisms {
            let e = &w.env_buf()[o.cell]; if o.sessile_anchored || o.land.is_some() || e.elevation_m >= e.sea_level_m { continue; }
            let rr = o.position[0].hypot(o.position[1]); if (rr - 1.98).abs() < 1e-9 || (rr - 1.48).abs() < 1e-9 { continue; }
            let c = mid(o); let fresh = W { cell: o.cell, p: o.position, c, sum: [0.0; 3], flow: [0.0; 3], n: 0, k: [0; 3], paid: 0, nodes: o.nodes };
            let Some(mut x) = m.remove(&o.id) else { keep.insert(o.id, fresh); continue; };
            if x.cell != o.cell || x.nodes != o.nodes { keep.insert(o.id, fresh); continue; }
            let s = slip(o, e); for d in 0..3 { x.sum[d] += o.step_vel_ms[d] * DT; x.flow[d] += (o.step_vel_ms[d] - s[d]) * DT; }
            let (lo, hi) = ext(o); x.k[if e.sea_level_m - hi < 1e-4 { 0 } else if lo - e.elevation_m < 1e-5 { 1 } else { 2 }] += 1; x.paid += u32::from(paid.contains(&o.id)); x.n += 1;
            if x.n == 128 {
                let k = if x.k[0] > 100 { "surface" } else if x.k[1] > 100 { "bed" } else if x.k[2] > 100 { "mid" } else { "mixed" }; let st = x.paid > 16;
                let a: [f64; 3] = std::array::from_fn(|d| (o.position[d] - x.p[d]) / 4.0); let b: [f64; 3] = std::array::from_fn(|d| (c[d] - x.c[d]) / 4.0); let u = x.sum.map(|y| y / 4.0); let f = x.flow.map(|y| y / 4.0);
                let sub = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] { std::array::from_fn(|d| a[d] - b[d]) };
                let (er, ec, pu, re) = (n3(sub(a, u)), n3(sub(b, u)), n3(sub(u, f)), n3(sub(a, f)));
                h.entry((k, st)).or_default().push([er, ec, pu, re, rel(pu) / rel(re), rel(pu) / rel(n3(sub(b, f)))]); top.push((rel(pu) / rel(re), o.id, k, st, a, b, u, o.nodes)); continue;
            }
            keep.insert(o.id, x);
        }
        m = keep;
    }
    println!("{path} law on, {ticks} ticks, command {cmd}: mm/s; paid = as the law sees it, real = way of the root, both relative to the water");
    for (k, v) in &h { let n = v.len() as f64; let q = |i: usize| v.iter().map(|x| x[i]).sum::<f64>() / n; let mx = |i: usize| v.iter().map(|x| x[i]).fold(0.0, f64::max); let mut s: Vec<f64> = v.iter().map(|x| x[4]).collect(); s.sort_by(f64::total_cmp);
        println!("  {k:?} windows {} | error root mean {:.4} max {:.4} middle mean {:.4} max {:.3} | paid {:.3} real {:.3} | factor paid/real mean {:.5}, 1 % {:.4}, 99 % {:.4}, max {:.4}; by the middle mean {:.5}", v.len(), q(0) * 1e3, mx(0) * 1e3, q(1) * 1e3, mx(1) * 1e3, q(2) * 1e3, q(3) * 1e3, q(4), s[s.len() / 100], s[s.len() * 99 / 100], mx(4), q(5)); }
    top.sort_by(|a, b| b.0.total_cmp(&a.0)); for t in top.iter().take(6) { println!("    {t:?}"); } Ok(())
}
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() { "real" => real(&a[2], a[3].parse()?, a[4].parse()?, a[5].parse()?), "cross" => cross(&a[2], a[3].parse()?, a[4].parse()?, a[5].parse()?, a[6].parse()?, &a[7]), "exact" => exact(&a[2], a[3].parse()?, a[4].parse()?), "trace" => trace(&a[2], a[3].parse()?, a[4].parse()?), "edge" => edge(&a[2], a[3].parse()?, a[4].parse()?), "miss" => miss(&a[2], a[3].parse()?, a[4].parse()?), "fast" => fast(&a[2], a[3].parse()?, a[4].parse()?), _ => anyhow::bail!("mode") }
}
