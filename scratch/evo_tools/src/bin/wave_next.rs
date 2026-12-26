// What would a working aim earn? Not part of the engine. Read with an_next.py.
// worth WORLD PROFILE OUT TICKS SPEED: grown free bodies are carried for free at SPEED (m/s) in one of eight ways; eight arms, every body gets every way once.
//   0 nothing, 1 up, 2 down, 3 sideways to more light, 4 sideways to less light, 5 to the richest bed patch of the cell, 6 to the nearest other body of the cell, 7 one random sideways direction.
//   The slope of the light is taken from the engine's own light at the body when it is put 0.3 m aside, not from the eye.
// frame WORLD PROFILE OUT [N]: single bodies in open water by the engine's own mechanics, without weight as in the swim test and with weight as in the sea. The true frame of the body
//   is the best rotation of its resting shape onto its present shape (own code). Does the body turn as told about its OWN up axis, how long is it upside down, and does a hand-made
//   brain bring it to a light from one side when the side is felt in the level frame (as the engine does) and in the true one?
// food WORLD...: the food on the bed of a saved world, patch by patch. Eight steps are made first.
// lift WORLD PROFILE OUT [N]: single bodies that steer by the light from above, with 3, 10 and 100 % of their weight: do they gain height?
// feed WORLD TICKS: how much of the food of the bodies with a gut comes over the edges of their patch.
// lumps WORLD WARM TICKS OUT: a book beside the engine: dead bodies stay as lumps where they came to the bed. What would sitting, a random way and a way to the nearest lump bring?
//   LAW=1 the engine's own feeding law on lumps (use it), SPEEDS=5,15 in mm/s.
// NOMIX=1 (worth): the exchange of food between the patches of a cell is taken back after every step.
// tilt WORLD PROFILE TICKS: how do bodies lie in the water (frame), how far is the nearest other body, who eats.
use sim_life::brain::SegmentCpg;
use sim_life::mechanics::{Mechanics, MediumProps, StepEnv};
use sim_life::{compute_funded_actuation_with_turn_prepaid, Organism};
use sim_world::World;
use std::collections::BTreeMap;
use std::io::Write;
type R = anyhow::Result<()>;
const DT: f64 = 1.0 / 32.0;
const SIDE: f64 = 0.3;
const KINDS: usize = 8;

fn load(path: &str, profile: &str) -> anyhow::Result<World> {
    let mut w: World = world_server::history::unpack(&std::fs::read(path)?)?;
    if profile != "none" {
        let rate = w.life.mutation_rate;
        w.apply_physics_profile(profile.parse().map_err(|e| anyhow::anyhow!("{e}"))?).map_err(anyhow::Error::msg)?;
        w.life.mutation_rate = rate;
    }
    w.life.track_ecology_ledger = true;
    Ok(w)
}
/// One tick. NOMIX=1 takes back the exchange of food between the 16 patches of a cell that the engine makes every 128 ticks (one umol over each edge when the two differ by 4 or more).
fn step(w: &mut World) -> R {
    let undo = nomix() && (w.tick + 1) % 128 == 0; let was = if undo { w.life.cell_labile_patches().to_vec() } else { Vec::new() };
    w.step().map_err(anyhow::Error::msg)?;
    if undo && !was.is_empty() { anyhow::ensure!(w.tick % 128 == 0, "tick"); let now = w.life.cell_labile_patches_mut(); for (a, b) in was.iter().zip(now.iter_mut()) { for (from, to) in moved(a) { if b[to] > 0 { b[to] -= 1; b[from] += 1; } } } }
    Ok(())
}
fn nomix() -> bool { static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *N.get_or_init(|| std::env::var("NOMIX").is_ok()) }
/// Edges over which the engine moves one umol, from the fuller to the emptier patch (sim-life/src/lib.rs, "bedload mixing").
fn moved(p: &[i64; 16]) -> Vec<(usize, usize)> {
    let mut v = Vec::new(); if p.iter().sum::<i64>() < 4 { return v; }
    for a in 0..16usize { for b in [if a % 4 < 3 { a + 1 } else { 99 }, a + 4] { if b < 16 { if p[a] >= p[b] + 4 { v.push((a, b)); } else if p[b] >= p[a] + 4 { v.push((b, a)); } } } }
    v
}
fn mix(mut x: u64) -> u64 { x = x.wrapping_add(0x9E37_79B9_7F4A_7C15); x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); x ^ (x >> 31) }
fn ends(o: &Organism) -> (f64, f64) {
    if o.mechanics.pos.is_empty() { let r = o.root_r_p_fast(); return (o.position[2] - r, o.position[2] + r); }
    o.mechanics.pos.iter().zip(&o.mechanics.radii).fold((f64::MAX, f64::MIN), |(a, b), (p, r)| (a.min(p[2] - r), b.max(p[2] + r)))
}
/// 0 surface, 1 bed, 2 mid-water
fn place(w: &World, o: &Organism) -> u8 { let e = &w.env_buf()[o.cell]; let (lo, hi) = ends(o); if e.sea_level_m - hi < 0.02 { 0 } else if lo - e.elevation_m < 0.02 { 1 } else { 2 } }
fn free(w: &World, o: &Organism) -> bool { let e = &w.env_buf()[o.cell]; o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && e.elevation_m < e.sea_level_m }
/// The condition of `could_bite` in the series of run-world.
fn bites(o: &Organism) -> bool { o.expr.gut >= 0.06 && o.expr.muscle >= 0.04 && o.expr.neural > 1e-4 }
fn swims(o: &Organism) -> bool { o.expr.muscle > 0.02 && o.expr.neural > 1e-4 && o.cpg.amplitude > 0.02 }
fn slope(w: &mut World, i: usize) -> [f64; 2] {
    let p = w.life.organisms[i].position; let mut g = [0.0; 2];
    for d in 0..2 { let mut v = [0.0; 2];
        for (k, s) in [SIDE, -SIDE].iter().enumerate() { w.life.organisms[i].position[d] = p[d] + s; v[k] = w.life.organism_local_par_3d(i, w.env_buf()); w.life.organisms[i].position = p; }
        g[d] = v[0] - v[1]; }
    let n = g[0].hypot(g[1]); if n > 1e-9 { [g[0] / n, g[1] / n] } else { [0.0; 2] }
}
/// Nearest other body of the same cell: the way to it and the distance between the two centres.
fn nearest(w: &World, at: &BTreeMap<usize, Vec<usize>>, i: usize) -> Option<([f64; 3], f64)> {
    let o = &w.life.organisms[i]; let mut best: Option<([f64; 3], f64)> = None;
    for &j in &at[&o.cell] { if j == i { continue; } let q = w.life.organisms[j].position; let d = [q[0] - o.position[0], q[1] - o.position[1], q[2] - o.position[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt(); if best.map_or(true, |b| l < b.1) { best = Some((d, l)); } }
    best
}
fn cells(w: &World) -> BTreeMap<usize, Vec<usize>> { let mut m: BTreeMap<usize, Vec<usize>> = BTreeMap::new(); for (i, o) in w.life.organisms.iter().enumerate() { m.entry(o.cell).or_default().push(i); } m }

#[derive(Clone, Default)]
struct Q { kind: usize, head: String, dir: [f64; 3], f0: u64, i0: u64, x0: u64, f: u64, i: u64, x: u64, births: u32, n: u32, last: u64, up: f64, light: f64, nl: u32, way: f64, path: f64, z0: f64 }

fn worth(path: &str, profile: &str, out: &str, ticks: u64, v: f64) -> R {
    let mut w0 = load(path, profile)?; for _ in 0..8 { step(&mut w0)?; }
    let pick: BTreeMap<u64, usize> = w0.life.organisms.iter().filter(|o| free(&w0, o)).map(|o| (o.id, (mix(o.id ^ 0xA1B2) % KINDS as u64) as usize)).collect();
    println!("{path} tick {} bodies {} chosen {}", w0.tick, w0.life.organisms.len(), pick.len());
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "arm\tt\tkind\talive\tn\tfixed\ting\tburnt\tbirths\tup\tlight\tcarried\tpath\tid\tcell\tplace\tnodes\tmuscle\tneural\tgut\tdens\tbite\tswam\tkin")?;
    let d = v * DT;
    for arm in 0..KINDS {
        let mut w = w0.clone();
        let mut m: BTreeMap<u64, Q> = w.life.organisms.iter().filter_map(|o| pick.get(&o.id).map(|k| { let kind = (k + arm) % KINDS; let a = mix(o.id ^ 0x77) as f64 / u64::MAX as f64 * std::f64::consts::TAU;
            (o.id, Q { kind, dir: if kind == 7 { [a.cos(), a.sin(), 0.0] } else { [0.0; 3] }, f0: o.fixed, i0: o.ingested, x0: o.oxidized + o.fermented, z0: o.position[2],
                head: format!("{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.1}\t{}\t{}\t{}", o.id, o.cell, place(&w0, o), o.nodes, o.expr.muscle, o.expr.neural, o.expr.gut, o.live_density_kg_m3(), u8::from(bites(o)), u8::from(swims(o)), o.genome.loci.first().map_or(0, |l| l.innovation)), ..Q::default() }) })).collect();
        for t in 1..=ticks {
            if t % 8 == 1 { // new directions, one ecology step apart
                let at = cells(&w); let patches = w.life.cell_labile_patches().to_vec();
                for i in 0..w.life.organisms.len() {
                    let id = w.life.organisms[i].id; let Some(kind) = m.get(&id).map(|q| q.kind) else { continue };
                    let l = w.life.organism_local_par_3d(i, w.env_buf());
                    let dir = match kind {
                        1 => [0.0, 0.0, 1.0], 2 => [0.0, 0.0, -1.0],
                        3 | 4 => { let g = slope(&mut w, i); let s = if kind == 3 { 1.0 } else { -1.0 }; [s * g[0], s * g[1], 0.0] }
                        5 => { let o = &w.life.organisms[i]; let p = &patches[o.cell]; let here = sim_life::Life::bed_patch_idx(o.position[0], o.position[1]); let mut b = here; for k in 0..16 { if p[k] > p[b] + 8 { b = k; } }
                            if b == here { [0.0; 3] } else { let (x, y) = (-1.125 + 0.75 * (b % 4) as f64 - o.position[0], -1.125 + 0.75 * (b / 4) as f64 - o.position[1]); let n = x.hypot(y).max(1e-9); [x / n, y / n, 0.0] } }
                        6 => match nearest(&w, &at, i) { Some((g, l)) if l > 0.01 => [g[0] / l, g[1] / l, g[2] / l], _ => [0.0; 3] },
                        _ => m[&id].dir,
                    };
                    let q = m.get_mut(&id).unwrap(); q.dir = dir; q.light += l; q.nl += 1;
                }
            }
            let env: Vec<_> = w.env_buf().to_vec();
            for o in &mut w.life.organisms { let Some(q) = m.get_mut(&o.id) else { continue }; if q.kind == 0 || o.sessile_anchored || o.land.is_some() { continue; }
                let e = &env[o.cell]; let (lo, hi) = ends(o); let mut s = q.dir.map(|x| x * d);
                s[2] = s[2].clamp(-(lo - e.elevation_m).max(0.0), (e.sea_level_m - 0.005 - hi).max(0.0));
                q.way += (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                for k in 0..3 { o.position[k] += s[k]; } if !o.mechanics.pos.is_empty() { o.mechanics.translate(s); } }
            step(&mut w)?;
            for x in &w.life.last_step_births { for p in [x.parent_a, x.parent_b] { if let Some(q) = m.get_mut(&p) { q.births += 1; } } }
            for o in &w.life.organisms { let Some(q) = m.get_mut(&o.id) else { continue }; q.n += 1; q.last = t; q.f = o.fixed; q.i = o.ingested; q.x = o.oxidized + o.fermented; q.up += o.position[2] - q.z0; if o.active_speed_ms.is_finite() { q.path += o.active_speed_ms * DT; } }
            if t == ticks || t == ticks / 2 || t == ticks / 4 { for q in m.values() { let n = f64::from(q.n.max(1));
                writeln!(f, "{arm}\t{t}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}", q.kind, u8::from(q.last == t), q.n, q.f.saturating_sub(q.f0), q.i.saturating_sub(q.i0), q.x.saturating_sub(q.x0), q.births, q.up / n, q.light / f64::from(q.nl.max(1)), q.way, q.path, q.head)?; } f.flush()?; }
        }
        println!("{out} arm {arm} bodies {}", w.life.organisms.len());
    }
    Ok(())
}

fn quant(v: &mut Vec<f64>, q: f64) -> f64 { if v.is_empty() { return f64::NAN; } v.sort_by(f64::total_cmp); v[((v.len() - 1) as f64 * q) as usize] }
fn tilt(path: &str, profile: &str, ticks: u64) -> R {
    let mut w = load(path, profile)?; for _ in 0..8 { step(&mut w)?; }
    let start: BTreeMap<u64, (u64, u64)> = w.life.organisms.iter().map(|o| (o.id, (o.fixed, o.ingested))).collect();
    let at = cells(&w); let near: Vec<(f64, u8, bool)> = (0..w.life.organisms.len()).filter(|&i| free(&w, &w.life.organisms[i])).filter_map(|i| nearest(&w, &at, i).map(|n| (n.1, place(&w, &w.life.organisms[i]), bites(&w.life.organisms[i])))).collect();
    println!("{path} tick {} bodies {} free and grown {}, could bite {}", w.tick, w.life.organisms.len(), near.len(), w.life.organisms.iter().filter(|o| bites(o)).count());
    for (name, k) in [("bed", 1u8), ("mid-water", 2)] { let mut v: Vec<f64> = near.iter().filter(|n| n.1 == k).map(|n| n.0).collect(); let c = v.len(); println!("nearest other body, {name}: n {c} median {:.3} m, a tenth is nearer than {:.3}", quant(&mut v, 0.5), quant(&mut v, 0.1)); }
    let mut v: Vec<f64> = near.iter().filter(|n| n.2).map(|n| n.0).collect(); println!("nearest other body, those that could bite: n {} median {:.3} m", v.len(), quant(&mut v, 0.5));
    let mut s: BTreeMap<(u8, bool), Vec<[f64; 4]>> = BTreeMap::new();
    for t in 0..ticks { step(&mut w)?; if t % 16 != 0 { continue; } for o in &w.life.organisms { if !free(&w, o) || o.expr.muscle <= 0.02 { continue; } let fr = o.body_frame(); s.entry((place(&w, o), swims(o) && o.expr.muscle > 0.1)).or_default().push([fr.right[2].abs(), fr.forward[2].abs(), fr.forward[2], fr.up[2]]); } }
    for ((p, sw), r) in &s { let col = |k: usize, q: f64| quant(&mut r.iter().map(|x| x[k]).collect(), q); println!("place {p} strong swimmer {sw} looks {}: |right z| median {:.3} 90 % {:.3}; |forward z| median {:.3} 90 % {:.3}; forward z mean {:.3}; up z median {:.3}", r.len(), col(0, 0.5), col(0, 0.9), col(1, 0.5), col(1, 0.9), r.iter().map(|x| x[2]).sum::<f64>() / r.len() as f64, col(3, 0.5)); }
    // the same from the parts themselves: slope of the line between the two parts farthest apart, bodies with a flat plan apart from the others
    for flat in [true, false] { let (mut v, mut turned) = (Vec::new(), 0u32); for o in &w.life.organisms { if !free(&w, o) || place(&w, o) != 2 || o.expr.muscle <= 0.02 || o.mechanics.pos.len() < 3 { continue; }
        let n = o.nodes.min(o.graph.nodes.len()); let z = |a: fn(f64, f64) -> f64, s: f64| o.graph.nodes[..n].iter().map(|g| g.rest[2]).fold(s, a); if (z(f64::max, f64::MIN) - z(f64::min, f64::MAX) < 1e-6) != flat { continue; }
        let p = &o.mechanics.pos; let mut b = (0.0, 0.0); for i in 0..p.len() { for j in 0..i { let d = [p[i][0] - p[j][0], p[i][1] - p[j][1], p[i][2] - p[j][2]]; let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt(); if l > b.0 { b = (l, d[2].abs() / l); } } } v.push(b.1); turned += u32::from(b.1 > 0.17); }
        println!("mid-water, flat plan {flat}: n {} slope of the body axis median {:.4} 90 % {:.4} largest {:.4}; steeper than 10 degrees {turned}", v.len(), quant(&mut v, 0.5), quant(&mut v, 0.9), quant(&mut v, 1.0)); }
    let (mut fx, mut ig, mut n, mut e) = (0u64, 0u64, 0u32, 0u32); for o in &w.life.organisms { if let Some(a) = start.get(&o.id) { if o.nodes < 3 { continue; } let (f, i) = (o.fixed.saturating_sub(a.0), o.ingested.saturating_sub(a.1)); fx += f; ig += i; n += 1; e += u32::from(i > 0); } }
    println!("grown bodies alive after {ticks} ticks {n}: from light {fx}, eaten {ig} ({:.1} %), {e} of them ate", 100.0 * ig as f64 / (fx + ig).max(1) as f64);
    Ok(())
}
/// Largest eigenvector of a symmetric 4x4 matrix (Jacobi).
fn top4(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.0; 4]; 4]; for i in 0..4 { v[i][i] = 1.0; }
    for _ in 0..30 { let mut off = 0.0; for p in 0..3 { for q in p + 1..4 { off += a[p][q].abs(); if a[p][q].abs() < 1e-300 { continue; }
        let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]); let t = if th >= 0.0 { 1.0 } else { -1.0 } / (th.abs() + (th * th + 1.0).sqrt()); let c = 1.0 / (t * t + 1.0).sqrt(); let s = t * c;
        for k in 0..4 { let (x, y) = (a[k][p], a[k][q]); a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
        for k in 0..4 { let (x, y) = (a[p][k], a[q][k]); a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
        for k in 0..4 { let (x, y) = (v[k][p], v[k][q]); v[k][p] = c * x - s * y; v[k][q] = s * x + c * y; } } } if off < 1e-18 { break; } }
    let b = (0..4).max_by(|i, j| a[*i][*i].total_cmp(&a[*j][*j])).unwrap(); [v[0][b], v[1][b], v[2][b], v[3][b]]
}
/// Rotation that lays the resting shape best onto the present one.
fn turned(rest: &[[f64; 3]], now: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let n = rest.len() as f64; let mid = |p: &[[f64; 3]]| { let mut c = [0.0; 3]; for q in p { for k in 0..3 { c[k] += q[k] / n; } } c }; let (a, b) = (mid(rest), mid(now));
    let l: f64 = rest.iter().map(|p| (0..3).map(|k| (p[k] - a[k]).powi(2)).sum::<f64>()).sum::<f64>().max(1e-30);
    let mut s = [[0.0; 3]; 3]; for (p, q) in rest.iter().zip(now) { for i in 0..3 { for j in 0..3 { s[i][j] += (p[i] - a[i]) * (q[j] - b[j]) / l; } } }
    let m = [[s[0][0] + s[1][1] + s[2][2], s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]], [s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2]],
        [s[2][0] - s[0][2], s[0][1] + s[1][0], s[1][1] - s[0][0] - s[2][2], s[1][2] + s[2][1]], [s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], s[2][2] - s[0][0] - s[1][1]]];
    let [w, x, y, z] = top4(m);
    [[w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)], [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z]]
}
fn rot(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] { std::array::from_fn(|i| (0..3).map(|k| m[i][k] * v[k]).sum()) }
#[derive(Default)] struct S { x: f64, dz: f64, own: f64, level: f64, down: f64, tip: f64, way: f64, frame_off: f64 }
/// One body, 256 ticks. rule 0: fixed command s; 1: command from the light (along +x) on the right hand of the level frame; 2: on the right hand of the true frame;
/// 3: by the height of the true right hand (light from above); 4: no strokes.
fn alone(o: &Organism, g: f64, rule: u8, s: f64, h0: f64) -> S { alone_for(o, g, rule, s, h0, 256) }
fn alone_for(o: &Organism, g: f64, rule: u8, s: f64, h0: f64, ticks: u32) -> S {
    let n = o.nodes.min(o.graph.nodes.len()).min(32); let muscle = (10.0 * o.expr.muscle).tanh();
    let env = StepEnv { water: MediumProps::water(), air: MediumProps::air(0.6), sea_level_m: 1e6, ground_z_m: -1e6, ground_mu: 0.0, gravity_ms2: g, current: [0.0; 3], wind: [0.0; 3] };
    let mut b = Mechanics::default(); b.swim_pitched = o.mechanics.swim_pitched; for _ in 0..n { b.append_with_yaw(&o.graph, [0.0; 3], 0.0); }
    let shape = b.pos.clone(); let f0 = b.cached_rest_forward_angle(&o.graph); b.rotate_about_center_z(h0 - f0);
    let (f_r, r_r) = ([f0.cos(), f0.sin(), 0.0], [f0.sin(), -f0.cos(), 0.0]);
    let look = |b: &Mechanics| { let m = turned(&shape, &b.pos); (rot(&m, f_r), rot(&m, r_r), rot(&m, [0.0, 0.0, 1.0])) };
    let (mut c, mut rest, c0, mut head, mut q) = (SegmentCpg::default(), 0.0, b.center(), h0, S::default()); let mut fr = look(&b); let mut at = c0;
    let every = 1.0 / f64::from(ticks);
    for _ in 0..ticks {
        let turn = match rule { 0 => s, 1 => (1.5 * s * head.sin()).clamp(-1.0, 1.0), 3 => (1.5 * s * fr.1[2]).clamp(-1.0, 1.0), 4 => 0.0, _ => (1.5 * s * fr.1[0]).clamp(-1.0, 1.0) } * 0.85;
        c.step_intero(if rule == 4 { 0.0 } else { 1.0 }, turn, 1.0, DT);
        let (f, next) = compute_funded_actuation_with_turn_prepaid(c.amplitude, muscle, c.turn, n, 50_000_000, rest); rest = next;
        let (_, y, fw, _, _) = b.step_3d_driven_cpg_bounds_budget(&o.graph, &c.outputs, f.act_scale, f.turn_bias, &env, None);
        if let Some(y) = y { let p = std::f64::consts::PI; let h = y + fw; q.level -= (h - head + p).rem_euclid(2.0 * p) - p; head = h; }
        let t = look(&b); q.own += (0..3).map(|k| (t.0[k] - fr.0[k]) * fr.1[k]).sum::<f64>(); fr = t; q.down += f64::from(u8::from(fr.2[2] < 0.0)) * every; q.tip += fr.2[2].clamp(-1.0, 1.0).acos().to_degrees() * every;
        q.frame_off += (fr.1[0] * head.sin() - fr.1[1] * head.cos()) * every; let e = b.center(); q.way += (e[0] - at[0]).hypot(e[1] - at[1]); at = e;
    }
    q.x = at[0] - c0[0]; q.dz = at[2] - c0[2]; q
}
fn frame(path: &str, profile: &str, out: &str, limit: usize) -> R {
    let mut w = load(path, profile)?; for _ in 0..8 { step(&mut w)?; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    // own_*, level_*: turn to the right in radians for a fixed command right or left, about the own up axis and as seen from above; down: share of the time upside down; tip: mean angle between own up and up;
    // agree: mean cosine between the right hand of the two frames; level_to .. true_away: way to the light in m, mean of 8 headings
    writeln!(f, "g\town_right\town_left\tlevel_right\tlevel_left\tdown\ttip\tagree\tdz\tway\tlevel_to\tlevel_away\ttrue_to\ttrue_away\tflat\tid\tcell\tplace\tnodes\tmuscle\tdens\tswam\tkin")?;
    let mut v: Vec<&Organism> = w.life.organisms.iter().filter(|o| free(&w, o) && o.expr.muscle >= 0.05).collect();
    v.sort_by_key(|o| (!swims(o), mix(o.id))); let mut seen = std::collections::BTreeSet::new();
    for o in v { if seen.len() >= limit { break; } if !seen.insert((o.genome_hash(), o.nodes)) { continue; }
        let z = |a: fn(f64, f64) -> f64, s: f64| o.graph.nodes[..o.nodes.min(o.graph.nodes.len())].iter().map(|g| g.rest[2]).fold(s, a); let flat = z(f64::max, f64::MIN) - z(f64::min, f64::MAX) < 1e-6;
        for g in [0.0, 0.3, 1.0, 3.0, 9.81] { let (r, l) = (alone(o, g, 0, 1.0, 0.4), alone(o, g, 0, -1.0, 0.4)); let mut m = [0.0; 8];
            for k in 0..8 { let h = 0.2 + k as f64 * std::f64::consts::TAU / 8.0; for (j, (rule, s)) in [(1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)].iter().enumerate() { let q = alone(o, g, *rule, *s, h); m[j] += q.x / 8.0; m[4] += q.down / 32.0; m[5] += q.tip / 32.0; m[6] += q.frame_off / 32.0; m[7] += q.way / 32.0; } }
            writeln!(f, "{g}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.3}\t{:.1}\t{:.3}\t{:.4}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.1}\t{}\t{}", r.own, l.own, r.level, l.level, m[4], m[5], m[6], r.dz, m[7], m[0], m[1], m[2], m[3], u8::from(flat), o.id, o.cell, place(&w, o), o.nodes, o.expr.muscle, o.live_density_kg_m3(), u8::from(swims(o)), o.genome.loci.first().map_or(0, |l| l.innovation))?; }
    }
    Ok(())
}
/// Does a body that steers by the light from above gain height? Vertical way in m over 512 ticks: without strokes, strokes without turning, turning to the light above, turning away from it.
fn lift(path: &str, profile: &str, out: &str, limit: usize) -> R {
    let mut w = load(path, profile)?; for _ in 0..8 { step(&mut w)?; }
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?); writeln!(f, "g\tstill\tstraight\tup\tdown\ttip\tway\tid\tcell\tplace\tnodes\tmuscle\tdens\tswam\tkin")?;
    let mut v: Vec<&Organism> = w.life.organisms.iter().filter(|o| free(&w, o) && o.expr.muscle >= 0.05).collect();
    v.sort_by_key(|o| (!swims(o), mix(o.id))); let mut seen = std::collections::BTreeSet::new();
    for o in v { if seen.len() >= limit { break; } if !seen.insert((o.genome_hash(), o.nodes)) { continue; }
        for g in [0.3, 1.0, 9.81] { let q: Vec<S> = [(4, 0.0), (0, 0.0), (3, 1.0), (3, -1.0)].iter().map(|&(rule, s)| alone_for(o, g, rule, s, 0.4, 512)).collect();
            writeln!(f, "{g}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.1}\t{:.5}\t{}\t{}\t{}\t{}\t{:.4}\t{:.1}\t{}\t{}", q[0].dz, q[1].dz, q[2].dz, q[3].dz, q[2].tip, q[1].way, o.id, o.cell, place(&w, o), o.nodes, o.expr.muscle, o.live_density_kg_m3(), u8::from(swims(o)), o.genome.loci.first().map_or(0, |l| l.innovation))?; }
    }
    Ok(())
}
/// The food on the bed as it lies in a saved world: how full the 16 patches are, how much they differ inside a cell, and what the bodies with a gut lie on. Eight steps are made first.
fn food(path: &str) -> R {
    let mut w = load(path, "none")?; for _ in 0..8 { step(&mut w)?; } let p = w.life.cell_labile_patches(); let at = cells(&w); let cap = sim_life::PATCH_CAP as f64;
    let (mut all, mut best, mut own, mut ratio, mut guts, mut bed) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0u32, 0u32);
    for (c, v) in &at { let e = &w.env_buf()[*c]; if e.elevation_m >= e.sea_level_m { continue; } let m = *p[*c].iter().max().unwrap() as f64; for q in p[*c] { all.push(q as f64 / cap); } best.push(m / cap);
        for &i in v { let o = &w.life.organisms[i]; if o.nodes < 3 || o.land.is_some() { continue; } bed += u32::from(place(&w, o) == 1); if o.expr.gut < 0.03 || place(&w, o) != 1 { continue; } guts += 1; let q = p[*c][sim_life::Life::bed_patch_idx(o.position[0], o.position[1])] as f64; own.push(q / cap); ratio.push(if m > 0.0 { q / m } else { 1.0 }); } }
    println!("{path} tick {}: cells with life {}; a patch holds, share of its limit of {cap} umol: median {:.2}, a quarter under {:.2}, a quarter over {:.2}; best patch of the cell median {:.2}", w.tick, best.len(), quant(&mut all, 0.5), quant(&mut all, 0.25), quant(&mut all, 0.75), quant(&mut best, 0.5));
    println!("   grown bodies on the bed {bed}, of them with a gut of 0.03 or more {guts}: own patch median {:.2} of the limit, own / best of the cell median {:.2}, a quarter under {:.2}", quant(&mut own, 0.5), quant(&mut ratio, 0.5), quant(&mut ratio, 0.25));
    Ok(())
}
/// Where the food of the bodies with a gut comes from: over the edges of their patch, or from below and above.
fn feed(path: &str, ticks: u64) -> R {
    let mut w = load(path, "none")?; for _ in 0..8 { step(&mut w)?; }
    let mut ate0: BTreeMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, o.ingested)).collect(); let (mut by_edge, mut ate_bed, mut ate_other, mut looks, mut eaters) = (0i64, 0u64, 0u64, 0u32, 0u64);
    let (tick0, mut t) = (w.tick, 0); while t < ticks { t += 1;
        let mix = (w.tick + 1) % 128 == 0; let was = if mix { w.life.cell_labile_patches().to_vec() } else { Vec::new() };
        w.step().map_err(anyhow::Error::msg)?;
        for o in &w.life.organisms { let b = ate0.entry(o.id).or_insert(o.ingested); let d = o.ingested.saturating_sub(*b); *b = o.ingested; if d > 0 { if place(&w, o) == 1 { ate_bed += d; } else { ate_other += d; } } }
        if mix { looks += 1; let mut seat: std::collections::BTreeSet<(usize, usize)> = Default::default(); for o in &w.life.organisms { if o.expr.gut > 0.02 && o.land.is_none() && place(&w, o) == 1 { eaters += 1; seat.insert((o.cell, sim_life::Life::bed_patch_idx(o.position[0], o.position[1]))); } }
            for (c, p) in was.iter().enumerate() { for (from, to) in moved(p) { by_edge += i64::from(seat.contains(&(c, to))) - i64::from(seat.contains(&(c, from))); } } }
    }
    println!("{path} tick {tick0} + {ticks}: bodies with a gut on the bed {}, eaten on the bed {ate_bed} umol, elsewhere {ate_other}; brought over the edges into the patches they lie in (net) {by_edge} umol = {:.0} % of what is eaten on the bed", eaters / u64::from(looks.max(1)), 100.0 * by_edge as f64 / ate_bed.max(1) as f64);
    Ok(())
}
#[derive(Clone, Copy)] struct Lump { cell: usize, at: [f64; 2], mass: f64 }
/// What would dead bodies be worth if they lay on the bed as lumps, where they fell? A book beside the engine, which runs untouched.
fn lumps(path: &str, warm: u64, ticks: u64, out: &str) -> R {
    let mut w = load(path, "none")?; for _ in 0..8 { step(&mut w)?; } let bed_of = |w: &World| (0..2562).map(|c| w.life.bed_detritus(c)).sum::<i64>();
    let (mut book, mut masses, mut room, mut lost_in_water, mut from_bed, mut seeds) = (Vec::<Lump>::new(), Vec::<f64>::new(), 0.0, 0.0, 0.0, 0.0);
    struct Body { id: u64, cell: usize, start: [f64; 2], real0: u64, gut: f64 }
    struct Run { speed: f64, perm: u64, lumps: Vec<Lump>, pos: Vec<[f64; 2]>, got: Vec<f64> }
    let mut bodies: Vec<Body> = Vec::new(); let mut runs: Vec<Run> = Vec::new(); let (mut rate_sum, mut rate_n) = (0.0, 0u32); let (mut b0, mut rot0, mut eat_bed, mut came) = (0i64, 0u64, 0u64, 0.0); let mut rate = 0.0;
    // LAW=1: each body eats a lump by the engine's own feeding law and its own gut, the lump spread over a circle of 5 cm; otherwise at the rate of this world on a patch at least half full
    let speeds: Vec<f64> = std::env::var("SPEEDS").unwrap_or_else(|_| "5,15".into()).split(',').map(|x| x.parse::<f64>().map(|v| v / 1000.0)).collect::<Result<_, _>>()?;
    let law = std::env::var("LAW").is_ok(); let bite = |mass: f64, gut: f64| { let e = gut.powf(2.0 / 3.0) * 0.44 * mass * 0.5625 / (std::f64::consts::PI * 0.0025); let k = 3.5 * gut; k * e / (k + e).max(1e-12) / 8.0 };
    for t in 0..warm + ticks {
        let old: BTreeMap<u64, (usize, [f64; 3], i64, u64, bool, i64)> = w.life.organisms.iter().map(|o| (o.id, (o.cell, o.position, o.biomass, o.ingested, place(&w, o) == 1, w.life.cell_labile_patches()[o.cell][sim_life::Life::bed_patch_idx(o.position[0], o.position[1])]))).collect();
        let seeds0: BTreeMap<u64, (usize, [f64; 3], i64)> = w.life.spores.iter().map(|s| (s.id, (s.cell, s.position, s.biomass))).collect();
        let sink0: BTreeMap<u64, (usize, [f64; 3], i64)> = w.life.aggregates.iter().map(|a| (a.id, (a.cell, a.pos, a.mass_umol))).collect(); let patches: Vec<[i64; 16]> = w.life.cell_labile_patches().to_vec(); let pom0 = w.life.cell_pom().to_vec();
        if t == warm { // the bodies of the test, and how fast this world eats where food is
            b0 = bed_of(&w); rot0 = w.life.bed_remineralized; eat_bed = 0; came = 0.0; rate = if rate_n > 0 { rate_sum / f64::from(rate_n) } else { 0.0 };
            for o in &w.life.organisms { if free(&w, o) && o.expr.gut >= 0.03 && place(&w, o) == 1 { bodies.push(Body { id: o.id, cell: o.cell, start: [o.position[0], o.position[1]], real0: o.fixed + o.ingested, gut: o.built_gut_weights_and_capacity(&mut [0.0; 32]).1 }); } }
            let near: Vec<f64> = bodies.iter().map(|b| book.iter().filter(|l| l.cell == b.cell && l.mass >= 5.0).map(|l| (l.at[0] - b.start[0]).hypot(l.at[1] - b.start[1])).fold(9.0, f64::min)).collect();
            let lumped: std::collections::BTreeSet<usize> = bodies.iter().map(|b| b.cell).collect(); let there: Vec<&Lump> = book.iter().filter(|l| lumped.contains(&l.cell) && l.mass >= 5.0).collect();
            println!("{path} tick {}: gut bodies on the bed {} in {} cells; lumps of 5 umol or more in these cells {} ({:.1} a cell, {:.0} umol together); nearest: median {:.2} m, a quarter nearer than {:.2}, none in the cell {:.2}; eaten on a patch at least half full {:.3} umol a tick ({rate_n} looks)", w.tick, bodies.len(), lumped.len(), there.len(), there.len() as f64 / lumped.len().max(1) as f64, there.iter().map(|l| l.mass).sum::<f64>(), quant(&mut near.clone(), 0.5), quant(&mut near.clone(), 0.25), near.iter().filter(|x| **x > 8.0).count() as f64 / near.len().max(1) as f64, rate);
            println!("   feeding law on lumps: {law}; the most a gut takes, umol a tick: median {:.3}", quant(&mut bodies.iter().map(|b| 3.5 * b.gut / 8.0).collect(), 0.5));
            for speed in speeds.iter().copied() { for perm in 0..3 { runs.push(Run { speed, perm, lumps: book.clone(), pos: bodies.iter().map(|b| b.start).collect(), got: vec![0.0; bodies.len()] }); } }
        }
        w.step().map_err(anyhow::Error::msg)?;
        let mut fresh: Vec<Lump> = Vec::new(); let elev = |c: usize| w.env_buf()[c].elevation_m; let now: std::collections::BTreeSet<u64> = w.life.organisms.iter().map(|o| o.id).chain(w.life.spores.iter().map(|s| s.id)).collect();
        for (id, (c, p, m, ..)) in &old { if !now.contains(id) && w.env_buf()[*c].sea_level_m > elev(*c) && p[2] - elev(*c) <= 0.05 { fresh.push(Lump { cell: *c, at: [p[0], p[1]], mass: *m as f64 }); from_bed += *m as f64; } }
        for (id, (c, p, m)) in &seeds0 { if !now.contains(id) && w.env_buf()[*c].sea_level_m > elev(*c) && p[2] - elev(*c) <= 0.05 { fresh.push(Lump { cell: *c, at: [p[0], p[1]], mass: *m as f64 }); seeds += *m as f64; } }
        let sink1: std::collections::BTreeSet<u64> = w.life.aggregates.iter().map(|a| a.id).collect();
        let mut meals: BTreeMap<usize, u64> = BTreeMap::new(); for o in &w.life.organisms { if let Some(b) = old.get(&o.id) { *meals.entry(b.0).or_default() += o.ingested.saturating_sub(b.3); } }
        for (id, (c, p, m)) in &sink0 { if !sink1.contains(id) { let eaten: u64 = meals.get(c).copied().unwrap_or(0); if p[2] - elev(*c) < 0.15 || ((pom0[*c] - w.life.cell_pom()[*c]) as f64 >= 0.9 * *m as f64 && (eaten as f64) < 0.5 * *m as f64) { fresh.push(Lump { cell: *c, at: [p[0], p[1]], mass: *m as f64 }); } else { lost_in_water += *m as f64; } } }
        for o in &w.life.organisms { if let Some(b) = old.get(&o.id) { if b.4 { let d = o.ingested.saturating_sub(b.3); eat_bed += d; if t < warm && w.tick % 8 == 0 && o.expr.gut >= 0.03 && b.5 >= 30 { rate_sum += d as f64 / 8.0; rate_n += 1; } } } }
        let rot = |v: &mut Vec<Lump>| { if t % 8 == 0 { for l in v.iter_mut() { l.mass *= 1.0 - 0.0009; } } v.retain(|l| l.mass >= 0.5); };
        for l in &fresh { masses.push(l.mass); came += l.mass; let free_here = (60 - patches[l.cell][sim_life::Life::bed_patch_idx(l.at[0], l.at[1])]).max(0) as f64; room += l.mass.min(free_here); }
        if t < warm { book.extend(&fresh); rot(&mut book); continue; }
        for r in runs.iter_mut() { r.lumps.extend(&fresh); rot(&mut r.lumps); let mut in_cell: BTreeMap<usize, Vec<usize>> = BTreeMap::new(); for (k, l) in r.lumps.iter().enumerate() { in_cell.entry(l.cell).or_default().push(k); }
            for k in 0..bodies.len() { let i = (k + t as usize) % bodies.len(); let b = &bodies[i]; let arm = (mix(b.id) + r.perm) % 3; let here = in_cell.get(&b.cell); let p = r.pos[i];
                let dist = |l: &Lump| (l.at[0] - p[0]).hypot(l.at[1] - p[1]);
                let best = here.and_then(|v| v.iter().copied().filter(|&q| r.lumps[q].mass > 0.0).min_by(|&x, &y| dist(&r.lumps[x]).total_cmp(&dist(&r.lumps[y]))).map(|q| (q, dist(&r.lumps[q]))));
                if let Some((q, d)) = best { if d <= 0.05 { let e = r.lumps[q].mass.min(if law { bite(r.lumps[q].mass, b.gut) } else { rate }); r.lumps[q].mass -= e; r.got[i] += e; if arm > 0 { continue; } } }
                let go = r.speed / 32.0;
                let dir = match arm { 1 => { let a = (mix(b.id ^ 77) % 6283) as f64 / 1000.0; Some([a.cos(), a.sin()]) }
                    2 => here.and_then(|v| v.iter().map(|&q| &r.lumps[q]).filter(|l| l.mass >= 5.0 && dist(l) <= 0.5).min_by(|x, y| dist(x).total_cmp(&dist(y)))).map(|l| { let d = dist(l).max(1e-9); [(l.at[0] - p[0]) / d, (l.at[1] - p[1]) / d] }), _ => None };
                if let Some(d) = dir { r.pos[i] = [(p[0] + d[0] * go).clamp(-1.5, 1.5), (p[1] + d[1] * go).clamp(-1.5, 1.5)]; } } }
    }
    let real: BTreeMap<u64, u64> = w.life.organisms.iter().map(|o| (o.id, o.fixed + o.ingested)).collect(); let alive = bodies.iter().filter(|b| real.contains_key(&b.id)).count();
    let engine = (bed_of(&w) - b0) as f64 + eat_bed as f64 + (w.life.bed_remineralized - rot0) as f64; let n = masses.len(); let total: f64 = masses.iter().sum();
    println!("   lumps that came to the bed in {} ticks: {n}, {total:.0} umol, median {:.0}, a tenth over {:.0}; from bodies that died on the bed {from_bed:.0}, from resting stages {seeds:.0}, the rest sank; room in the patch under them for {:.2} of it, the rest is buried at once; gone in the water {lost_in_water:.0}", warm + ticks, quant(&mut masses.clone(), 0.5), quant(&mut masses.clone(), 0.9), room / total.max(1.0));
    println!("   check, last {ticks} ticks: book {came:.0} umol; engine, change of the bed + eaten + rotted {engine:.0} (eaten {eat_bed}); alive at the end {alive} of {}", bodies.len());
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?); writeln!(f, "speed\tperm\tid\tcell\tarm\tgot\treal")?;
    for r in &runs { for (i, b) in bodies.iter().enumerate() { writeln!(f, "{}\t{}\t{}\t{}\t{}\t{:.3}\t{}", r.speed, r.perm, b.id, b.cell, (mix(b.id) + r.perm) % 3, r.got[i], real.get(&b.id).map_or(-1, |x| (*x - b.real0) as i64))?; } }
    Ok(())
}
fn main() -> R {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "worth" => worth(&a[2], &a[3], &a[4], a[5].parse()?, a[6].parse()?),
        "frame" => frame(&a[2], &a[3], &a[4], a.get(5).map_or(Ok(200), |x| x.parse())?),
        "lift" => lift(&a[2], &a[3], &a[4], a.get(5).map_or(Ok(200), |x| x.parse())?),
        "food" => { for f in &a[2..] { food(f)?; } Ok(()) }
        "lumps" => lumps(&a[2], a[3].parse()?, a[4].parse()?, &a[5]),
        "feed" => feed(&a[2], a[3].parse()?),
        "tilt" => tilt(&a[2], &a[3], a[4].parse()?),
        _ => anyhow::bail!("worth | frame | lift | food | lumps | feed | tilt"),
    }
}
