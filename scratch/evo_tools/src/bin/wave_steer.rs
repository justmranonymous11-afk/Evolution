// Study program: why do the swimmers steer away from food? Not part of the engine.
// arms WORLD OUT.tsv [extra]: the swimmers of the swim test one by one, cue by cue and weight by weight. TO=TICK: after the world has lived on to that tick.
// signs WORLD|chain OUT.tsv [N]: hand-made brains that must come to the cue, on real, mirrored and turned-round body plans.
// ocean WORLD OUT.tsv [TICKS]: which direction signals bodies get in their own water, and where they swim.
// compass WORLD OUT.tsv: every body with nerve turned to 8 headings in its own water: where does its sense say is more?
// flip WORLD OUTPREFIX TICKS [WARM] [own,flip,aim,drv]: the same swimmers steering as grown, the other way round, or straight at or away from light and food; drv: every body with muscle.
// paths WORLD OUT.tsv TICKS: the way the strokes add (same world with strokes stopped), next to the signals of `compass`.
// kinesis WORLD OUT.tsv [N]: hand-made brains without steering whose stroke hangs on one direction signal.
// newborn WORLD|- OUT.tsv LINES BIRTHS: signs of the steering weights of genomes that only mutate.
use protocol::Genome;
use sim_life::brain::{encode_local_sensory, PredictiveForebrain, SegmentCpg};
use sim_life::development::{basal, develop, mutate_detailed, Graph};
use sim_life::mechanics::Mechanics;
use sim_life::{canonical_anguilliform_swimmer, select_taxis_cohort_indices, taxis_assay_cohort_full_r2, Organism, TaxisTransferMode, TaxisWorldSettings};
use sim_world::World;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;
use std::io::Write;
use world_server::history::unpack;

const DT: f64 = 1.0 / 32.0;
type R = anyhow::Result<()>;
fn load(path: &str) -> anyhow::Result<World> { unpack(&std::fs::read(path)?) }
fn step(w: &mut World) -> R { w.step().map_err(anyhow::Error::msg) }
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15); x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); x ^ (x >> 31)
}
fn out(path: &str, head: &str) -> anyhow::Result<std::io::BufWriter<std::fs::File>> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "{head}")?;
    Ok(f)
}
fn mean_se(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n.max(1.0);
    (m, (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0).max(1.0) / n.max(1.0)).sqrt())
}

/// One arm of the test for one body: the gate's own swim test, `k` pairs of opposite start headings spread evenly.
#[derive(Clone, Copy)]
struct Arm { light: f64, chem: f64, amp: f64, light_on: bool, chem_on: bool, eta: f64 }
const BOTH: Arm = Arm { light: 1.0, chem: 1.0, amp: 1.0, light_on: true, chem_on: true, eta: 0.04 };
#[derive(Default, Clone, Copy)]
struct Res { v: f64, gain: f64, se: f64, real: f64, shuf: f64, align: f64, yaw: f64, yaw_abs: f64, straight: f64, turn: f64, pos: usize }
fn test(o: &Organism, s: &TaxisWorldSettings, seed: u64, a: Arm, k: usize) -> Res {
    let one = std::slice::from_ref(o);
    let mut r = Res::default();
    let mut g = Vec::new();
    for j in 0..k {
        let off = TAU * j as f64 / (2 * k) as f64;
        let (d, t) = taxis_assay_cohort_full_r2(one, 0, &[0], seed.wrapping_add(j as u64 * 7919), a.amp, a.eta, a.eta, a.light, a.chem, TaxisTransferMode::CleanCadence4, a.light_on, a.chem_on, off,
            s.use_prepaid_stroke_escrow, s.disable_fixed_rollout_candidates, s.use_funded_target_slew, s.use_settled_interoception);
        g.push(1000.0 * d.taxis_gain);
        let n = k as f64;
        r.v += d.v_ratio / n; r.real += 1000.0 * d.dx_real / n; r.shuf += 1000.0 * d.dx_shuf / n;
        r.align += t.mean_fwd_align / n; r.yaw += t.mean_signed_yaw_rad / n; r.yaw_abs += t.mean_abs_yaw_rad / n; r.straight += t.mean_straightness / n; r.turn += t.mean_signed_turn_cmd / n;
        r.pos += usize::from(d.taxis_gain > 0.0);
    }
    (r.gain, r.se) = mean_se(&g);
    r
}
/// The surroundings of a stored state exist only after a step, so they are taken from a copy.
fn surroundings(w: &World) -> anyhow::Result<World> { let mut c = w.clone(); step(&mut c)?; Ok(c) }

fn arms(path: &str, file: &str, world_extra: bool) -> R {
    let mut w = load(path)?;
    // TO=TICK lets the stored world live on to that tick first.
    if let Ok(to) = std::env::var("TO") { let to: u64 = to.parse()?; while w.tick < to { step(&mut w)?; } }
    let s = w.life.taxis_world_settings();
    let around = surroundings(&w)?;
    let orgs = &w.life.organisms;
    let gate = w.life.taxis_assay_world(w.seed);
    println!("tick {} settings {:?} gate: tier {} n {} v {:.3} gain {:.2} mm", w.tick, s, gate.cohort_tier, gate.cohort_size, gate.diagnostics.v_ratio, 1000.0 * gate.diagnostics.taxis_gain);
    let (_, mut ix) = select_taxis_cohort_indices(orgs);
    let gate_n = ix.len();
    if world_extra { ix.extend((0..orgs.len()).filter(|&i| { let o = &orgs[i]; o.land.is_none() && o.nodes >= 2 && o.expr.muscle > 0.02 && o.expr.neural > 1e-3 && o.cpg.amplitude > 1e-3 })); let mut seen = std::collections::BTreeSet::new(); ix.retain(|i| seen.insert(*i)); }
    let mut f = out(file, "id\tingate\tghash\tgen\tparent\tcell\tnodes\tmuscle\tneural\tphoto\tgut\tchemo\tdepth\tz\tw00\tw01\tw02\tw03\tw05\tt0\tt1\tt2\tt3\tt4\tt5\tt6\tt7\tact0max\tact1max\tarm\tv\tgain\tse\treal\tshuf\talign\tyaw\tyawabs\tstraight\tturn\tpos")?;
    for (n, &i) in ix.iter().enumerate() {
        let o = &orgs[i];
        let e = &around.env_buf()[o.cell];
        let b = &o.brain.forebrain;
        let mx = |a: usize| b.w_act[a].iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let head = format!("{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.3}\t{:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.4}\t{:.4}", o.id, u8::from(n < gate_n), o.genome_hash(), o.generation, o.parent, o.cell, o.nodes, o.expr.muscle, o.expr.neural, o.expr.photo, o.expr.gut, o.expr.chemo,
            e.sea_level_m - o.position[2], o.position[2] - e.elevation_m, b.w_reflex[0][0], b.w_reflex[0][1], b.w_reflex[0][2], b.w_reflex[0][3], b.w_reflex[0][5], (0..8).map(|k| format!("{:.4}", b.w_reflex[1][k])).collect::<Vec<_>>().join("\t"), mx(0), mx(1));
        let mut put = |name: &str, o: &Organism, a: Arm| -> R {
            let r = test(o, &s, w.seed, a, 8);
            writeln!(f, "{head}\t{name}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}", r.v, r.gain, r.se, r.real, r.shuf, r.align, r.yaw, r.yaw_abs, r.straight, r.turn, r.pos)?;
            Ok(())
        };
        // In the sea a body feels its own stroke (strain); the test leaves that sense at zero. Here it is given as a constant.
        let strain = around.life.organisms.iter().find(|x| x.id == o.id).map_or(0.0, |x| x.strain) as f32;
        let mut felt = o.clone();
        for a in 0..4 { let b = &mut felt.brain.forebrain; b.w_reflex[a][0] += b.w_reflex[a][7] * strain; }
        put("both", o, BOTH)?;
        put("feelstroke", &felt, BOTH)?;
        put("feelstroke_rev", &felt, Arm { light: -1.0, chem: -1.0, ..BOTH })?;
        put("light", o, Arm { chem: 0.0, ..BOTH })?;
        put("chem", o, Arm { light: 0.0, ..BOTH })?;
        put("reversed", o, Arm { light: -1.0, chem: -1.0, ..BOTH })?;
        put("none", o, Arm { light: 0.0, chem: 0.0, ..BOTH })?;
        put("weak10", o, Arm { light: 0.1, chem: 0.1, ..BOTH })?;
        put("weak100", o, Arm { light: 0.01, chem: 0.01, ..BOTH })?;
        put("nolearn", o, Arm { eta: 0.0, ..BOTH })?;
        let edit = |g: &dyn Fn(&mut PredictiveForebrain)| { let mut c = o.clone(); g(&mut c.brain.forebrain); c };
        put("cut_light", &edit(&|b| { b.w_reflex[1][2] = 0.0; b.w_reflex[1][3] = 0.0; }), BOTH)?;
        put("cut_chem", &edit(&|b| b.w_reflex[1][5] = 0.0), BOTH)?;
        put("cut_latent", &edit(&|b| b.w_act[1] = [0.0; 24]), BOTH)?;
        put("cut_drive_latent", &edit(&|b| b.w_act[0] = [0.0; 24]), BOTH)?;
        put("cut_drive_dir", &edit(&|b| { b.w_reflex[0][2] = 0.0; b.w_reflex[0][3] = 0.0; b.w_reflex[0][5] = 0.0; }), BOTH)?;
        put("cut_turn_all", &edit(&|b| { b.w_act[1] = [0.0; 24]; b.w_reflex[1] = [0.0; 8]; }), BOTH)?;
        put("flip_dir", &edit(&|b| for k in [2, 3, 5] { b.w_reflex[1][k] = -b.w_reflex[1][k]; }), BOTH)?;
        put("genome", &edit(&|b| *b = PredictiveForebrain::from_genome(&o.genome)), BOTH)?;
    }
    Ok(())
}

/// A rested, well fed body with a hand-made brain: constant drive, one turning rule, no learning state, no latent path.
fn hand(o: &Organism, drive: f32, turn: &[(usize, f32)]) -> Organism {
    let mut c = o.clone();
    let mut b = PredictiveForebrain::default();
    b.w_act = [[0.0; 24]; 4]; b.w_reflex = [[0.0; 8]; 4];
    b.w_reflex[0][0] = drive;
    for &(k, v) in turn { b.w_reflex[1][k] = v; }
    c.brain.forebrain = b;
    c.action_vec = [0.0; 4];
    c.cpg = SegmentCpg::default();
    c.expr.neural = c.expr.neural.max(0.12);
    c.expr.muscle = c.expr.muscle.max(0.12);
    c.atp_uj = 1_000_000; c.biomass = c.biomass.max(48 + 2 * c.nodes as i64); c.damage = 0.0;
    c
}
fn with_graph(o: &Organism, g: Graph) -> Organism {
    let mut c = o.clone();
    c.nodes = c.nodes.min(g.nodes.len());
    c.graph = g;
    c.graph.revision = c.graph.revision.wrapping_add(700_001 + (o.id as u32 & 0xFFFF));
    c.mechanics = Mechanics::default();
    c.refresh_biomech_cache();
    c
}
/// Left and right exchanged (about the body's own forward plane x-z of the rest frame).
fn mirrored(o: &Organism) -> Organism {
    let mut g = o.graph.clone();
    for n in &mut g.nodes { n.rest[1] = -n.rest[1]; n.axis[1] = -n.axis[1]; }
    with_graph(o, g)
}
/// Front and back exchanged.
fn back_to_front(o: &Organism) -> Organism {
    let mut g = o.graph.clone();
    for n in &mut g.nodes { n.rest[0] = -n.rest[0]; n.axis[0] = -n.axis[0]; }
    with_graph(o, g)
}
/// For a simple chain: the root (where the wave starts) at the other end of the same body.
fn root_at_tail(o: &Organism) -> Option<Organism> {
    let n = o.nodes.min(o.graph.nodes.len());
    let g = &o.graph;
    if g.nodes.len() != n || !g.webs.is_empty() || (1..n).any(|i| g.nodes[i].parent != Some(i as u8 - 1)) { return None; }
    let mut h = g.clone();
    let tail = g.nodes[n - 1].rest;
    for i in 0..n {
        let q = &g.nodes[n - 1 - i];
        let t = &mut h.nodes[i];
        *t = q.clone();
        t.rest = [q.rest[0] - tail[0], q.rest[1] - tail[1], q.rest[2] - tail[2]];
        t.parent = if i == 0 { None } else { Some(i as u8 - 1) };
        t.level = g.nodes[i].level;
    }
    Some(with_graph(o, h))
}

fn signs(path: &str, file: &str, limit: usize) -> R {
    let mut pool: Vec<(String, Organism)> = Vec::new();
    let s;
    let seed;
    if path == "chain" {
        s = TaxisWorldSettings { use_prepaid_stroke_escrow: true, disable_fixed_rollout_candidates: true, use_funded_target_slew: true, use_settled_interoception: true };
        seed = 7;
        for n in 3..=9 { let o = canonical_anguilliform_swimmer(n); if o.nodes == n { pool.push((format!("chain{n}"), o)); } }
    } else {
        let w = load(path)?;
        s = w.life.taxis_world_settings(); seed = w.seed;
        println!("tick {} {:?}", w.tick, s);
        let (_, gate) = select_taxis_cohort_indices(&w.life.organisms);
        for &i in &gate { pool.push(("gate".into(), w.life.organisms[i].clone())); }
        let mut rest: Vec<&Organism> = w.life.organisms.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.05).collect();
        rest.sort_by_key(|o| splitmix(o.id ^ 0x51_6E5));
        let mut seen = std::collections::BTreeSet::new();
        for o in rest { if pool.len() >= gate.len() + limit { break; } if seen.insert((o.genome_hash(), o.nodes)) { pool.push(("other".into(), o.clone())); } }
    }
    let mut f = out(file, "group\tid\tghash\tnodes\tmuscle\tneural\tbody\tbrain\tv\tgain\tse\treal\tshuf\talign\tyaw\tyawabs\tstraight\tturn\tpos")?;
    for (g, o) in &pool {
        let mut bodies = vec![("own", o.clone()), ("mirror", mirrored(o)), ("backfront", back_to_front(o))];
        if let Some(t) = root_at_tail(o) { bodies.push(("tailroot", t)); }
        for (bn, b) in &bodies {
            let brains: Vec<(&str, Vec<(usize, f32)>)> = if *bn == "own" {
                vec![("light+", vec![(2, 1.2)]), ("light-", vec![(2, -1.2)]), ("smooth+", vec![(3, 1.2)]), ("chem+", vec![(5, 1.2)]), ("chem-", vec![(5, -1.2)]), ("right", vec![(0, 1.2)]), ("left", vec![(0, -1.2)]), ("straight", vec![])]
            } else { vec![("light+", vec![(2, 1.2)]), ("chem+", vec![(5, 1.2)]), ("right", vec![(0, 1.2)]), ("left", vec![(0, -1.2)])] };
            for (name, t) in &brains {
                let c = hand(b, 2.0, t);
                let r = test(&c, &s, seed, BOTH, 4);
                writeln!(f, "{g}\t{}\t{:016x}\t{}\t{:.4}\t{:.4}\t{bn}\t{name}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}", o.id, o.genome_hash(), o.nodes, o.expr.muscle, o.expr.neural, r.v, r.gain, r.se, r.real, r.shuf, r.align, r.yaw, r.yaw_abs, r.straight, r.turn, r.pos)?;
            }
        }
        f.flush()?;
    }
    Ok(())
}

/// Bodies that can not turn: the stroke hangs on one direction signal alone, with either sign of its weight.
fn kinesis(path: &str, file: &str, limit: usize) -> R {
    let w = load(path)?;
    let s = w.life.taxis_world_settings();
    let mut pool: Vec<(String, Organism)> = (3..=8).map(|n| (format!("chain{n}"), canonical_anguilliform_swimmer(n))).filter(|(_, o)| o.nodes >= 3).collect();
    let mut rest: Vec<&Organism> = w.life.organisms.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.05).collect();
    rest.sort_by_key(|o| splitmix(o.id ^ 0x51_6E5));
    let mut seen = std::collections::BTreeSet::new();
    for o in rest { if pool.len() >= limit { break; } if seen.insert((o.genome_hash(), o.nodes)) { pool.push(("world".into(), o.clone())); } }
    let mut f = out(file, "group\tid\tnodes\tbrain\tv\tgain\tse\talign\tyaw\tstraight")?;
    for (g, o) in &pool {
        for (name, k, x) in [("light+", 2, 0.5), ("light-", 2, -0.5), ("smooth+", 3, 0.5), ("smooth-", 3, -0.5), ("light+weak", 2, 0.05), ("chem+", 5, 0.3), ("chem-", 5, -0.3), ("const", 0, 0.2)] {
            let mut c = hand(o, 0.0, &[]);
            c.brain.forebrain.w_reflex[0][k] = x;
            let r = test(&c, &s, w.seed, BOTH, 8);
            writeln!(f, "{g}\t{}\t{}\t{name}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}", o.id, o.nodes, r.v, r.gain, r.se, r.align, r.yaw, r.straight)?;
        }
        f.flush()?;
    }
    Ok(())
}

/// The two direction signals as the brain sees them: light right minus left, chemical right minus left.
fn signals(o: &Organism) -> (f64, f64) {
    let q = encode_local_sensory(&o.brain.last_sense);
    ((q[6] + q[8]) - (q[5] + q[7]), (2.5 * o.brain.last_sense.chemicals[2]).tanh())
}
/// What each input adds to the turn command (before the saturation): eight inputs, the latent state, then strain and contact.
fn parts(o: &Organism) -> String {
    let b = &o.brain.forebrain;
    let s = &b.s_last;
    let u = [1.0, 1.0 - 0.5 * (s[14] + 1.0), (s[6] + s[8]) - (s[5] + s[7]), b.optomotor_int, s[10] - s[9], (2.5 * o.brain.last_sense.chemicals[2]).tanh(), s[15], s[13]];
    let mut v: Vec<f64> = (0..8).map(|k| f64::from(b.w_reflex[1][k]) * u[k]).collect();
    v.push((0..24).map(|j| f64::from(b.w_act[1][j]) * b.z[j]).sum());
    v.push(s[13]); v.push(s[15]);
    v.iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>().join("\t")
}
fn swims(o: &Organism) -> bool { o.land.is_none() && o.nodes >= 2 && o.expr.muscle > 0.02 && o.expr.neural > 1e-3 && o.cpg.amplitude > 1e-3 }

fn ocean(path: &str, file: &str, ticks: u64) -> R {
    let mut w = load(path)?;
    let mut f = out(file, "tick\tid\tgate\tswims\tanch\tcell\tnodes\tmuscle\tneural\tphoto\tgut\tdepth\tz\tncell\tlr\tchem\tsmooth\tmeanlight\treserves\tfz\trz\tuz\theading\tx\ty\tactive\tvx\tvy\tcu\tcv\ta0\ta1\tamp\tfwdturn\tcconst\tchunger\tclight\tcsmooth\tcsound\tcchem\tccontact\tcstrain\tclatent\tstrain\tcontact")?;
    for k in 1..=ticks {
        step(&mut w)?;
        if k % 32 != 0 && k != 8 { continue; }
        let (_, gate) = select_taxis_cohort_indices(&w.life.organisms);
        let mut n: HashMap<usize, u32> = HashMap::new();
        for o in &w.life.organisms { *n.entry(o.cell).or_default() += 1; }
        for (i, o) in w.life.organisms.iter().enumerate() {
            if o.land.is_some() || o.expr.neural <= 1e-3 || o.nodes < 2 { continue; }
            let e = &w.env_buf()[o.cell];
            if e.elevation_m >= e.sea_level_m { continue; }
            let (lr, ch) = signals(o);
            let h = &o.brain.last_sense.eye_hexels;
            let fr = o.body_frame();
            let b = &o.brain.forebrain;
            writeln!(f, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{lr:.6}\t{ch:.6}\t{:.6}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.6}\t{:.6}\t{:.6}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}", w.tick, o.id, u8::from(gate.contains(&i)), u8::from(swims(o)), u8::from(o.sessile_anchored), o.cell, o.nodes, o.expr.muscle, o.expr.neural, o.expr.photo, o.expr.gut,
                e.sea_level_m - o.position[2], o.position[2] - e.elevation_m, n[&o.cell], b.optomotor_int, h.iter().map(|x| f64::from(*x)).sum::<f64>() / 16.0, o.brain.last_sense.reserves, fr.forward[2], fr.right[2], fr.up[2], o.heading_rad, o.position[0], o.position[1], o.active_speed_ms, o.step_vel_ms[0], o.step_vel_ms[1], e.current_uv[0], e.current_uv[1], o.action_vec[0], o.action_vec[1], o.cpg.amplitude, o.cpg.turn, parts(o))?;
        }
    }
    Ok(())
}

fn compass(path: &str, file: &str) -> R {
    let w0 = load(path)?;
    let mut rec: BTreeMap<u64, (Vec<[f64; 5]>, String)> = BTreeMap::new();
    for a in 0..8 {
        let mut w = w0.clone();
        let ang = TAU * a as f64 / 8.0;
        for o in &mut w.life.organisms {
            if o.land.is_some() || o.expr.neural <= 1e-3 || o.nodes < 2 { continue; }
            // Turn the live body; a body without live nodes only has a heading.
            o.mechanics.rotate_about_center_z(ang); o.heading_rad += ang;
        }
        let vel: HashMap<u64, f64> = w.life.organisms.iter().map(|o| (o.id, 0.0)).collect();
        let _ = vel;
        // The eye is read every fourth tick, staggered; the first four ticks give each body one fresh look.
        let mut last: HashMap<u64, ([f64; 2], [f64; 3], [f64; 3])> = HashMap::new();
        for _ in 0..4 {
            let before: HashMap<u64, [f32; 16]> = w.life.organisms.iter().map(|o| (o.id, o.brain.last_sense.eye_hexels)).collect();
            let frames: HashMap<u64, _> = w.life.organisms.iter().filter(|o| o.expr.neural > 1e-3).map(|o| (o.id, o.body_frame())).collect();
            step(&mut w)?;
            for o in &w.life.organisms {
                if o.land.is_some() || o.expr.neural <= 1e-3 || o.nodes < 2 { continue; }
                if before.get(&o.id).map_or(false, |b| *b != o.brain.last_sense.eye_hexels) { let (l, c) = signals(o); if let Some(fr) = frames.get(&o.id) { last.entry(o.id).or_insert(([l, c], fr.right, fr.forward)); } }
            }
        }
        for o in &w.life.organisms {
            if let Some((s, r, _)) = last.get(&o.id) {
                let e = &w.env_buf()[o.cell];
                rec.entry(o.id).or_insert_with(|| (Vec::new(), format!("{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}", o.cell, u8::from(swims(o)), o.nodes, o.expr.photo, o.expr.gut, o.expr.muscle, o.expr.neural, e.sea_level_m - o.position[2], o.position[2] - e.elevation_m))).0.push([s[0], s[1], r[0], r[1], r[2]]);
            }
        }
    }
    // Fit signal = gx * right_x + gy * right_y + gz * right_z + c by least squares over the headings.
    let mut f = out(file, "id\tcell\tswims\tnodes\tphoto\tgut\tmuscle\tneural\tdepth\tz\tn\tlgx\tlgy\tlgz\tlc\tlrms\tcgx\tcgy\tcgz\tcc\tcrms\tmaxrz")?;
    for (id, (v, h)) in &rec {
        if v.len() < 6 { continue; }
        let mut s = format!("{id}\t{h}\t{}", v.len());
        for q in 0..2 {
            let c = fit(v, q);
            let rms = (v.iter().map(|x| { let e = x[q] - (c[0] * x[2] + c[1] * x[3] + c[2] * x[4] + c[3]); e * e }).sum::<f64>() / v.len() as f64).sqrt();
            s += &format!("\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{rms:.6}", c[0], c[1], c[2], c[3]);
        }
        writeln!(f, "{s}\t{:.4}", v.iter().fold(0.0f64, |a, x| a.max(x[4].abs())))?;
    }
    Ok(())
}
/// Least squares with a tiny ridge, so a body that never rolls gets no up-down part.
fn fit(v: &[[f64; 5]], q: usize) -> [f64; 4] {
    let mut a = [[0.0f64; 5]; 4];
    for x in v { let u = [x[2], x[3], x[4], 1.0]; for i in 0..4 { for j in 0..4 { a[i][j] += u[i] * u[j]; } a[i][4] += u[i] * x[q]; } }
    for i in 0..4 { a[i][i] += 1e-6; }
    for i in 0..4 {
        let p = (i..4).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs())).unwrap(); a.swap(i, p);
        for r in 0..4 { if r != i { let m = a[r][i] / a[i][i]; for c in i..5 { a[r][c] -= m * a[i][c]; } } }
    }
    std::array::from_fn(|i| a[i][4] / a[i][i])
}

/// own: as grown. flipA/flipB: direction weights turned round in half of the swimmers, then in the other half. aimA/aimB: all swimmers
/// lose the constant turn; one half steers hard towards light and food, the other half away; then the halves change.
/// drvA/drvB: the same, but for every grown free body with muscle, which gets nerve and full strokes too: what would the world pay for the aim?
fn flip(path: &str, prefix: &str, ticks: u64, warm: u64, which: &str) -> R {
    let mut w0 = load(path)?;
    for _ in 0..warm.max(1) { step(&mut w0)?; }
    w0.life.track_stroke_telemetry = true;
    w0.life.track_ecology_ledger = true;
    let wild: Vec<u64> = w0.life.organisms.iter().filter(|o| swims(o) && !o.sessile_anchored).map(|o| o.id).collect();
    // Bodies that could swim if they had the brain for it: grown, free, in water, some muscle.
    let able: Vec<u64> = w0.life.organisms.iter().filter(|o| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.05).map(|o| o.id).collect();
    println!("tick {} swimmers {} able {}", w0.tick, wild.len(), able.len());
    for (arm, act) in [("own", 0), ("flipA", 1), ("flipB", 2), ("aimA", 5), ("aimB", 6), ("drvA", 7), ("drvB", 8)] {
        if !which.is_empty() && !which.split(',').any(|x| arm.starts_with(x)) { continue; }
        let mut w = w0.clone();
        #[derive(Default, Clone)]
        struct Q { tr: u8, f0: u64, i0: u64, f: u64, i: u64, ox0: u64, ox: u64, births: u32, ticks: u32, strokes: u32, d: [f64; 2], path: f64, kids: u32, z0: f64, z: f64, cell: usize }
        let mut m: BTreeMap<u64, Q> = BTreeMap::new();
        let chosen: std::collections::HashSet<u64> = if act >= 7 { able.iter().copied().collect() } else { wild.iter().copied().collect() };
        for o in &mut w.life.organisms {
            if !chosen.contains(&o.id) { continue; }
            let even = splitmix(o.id ^ 0xF11F) % 2 == 0;
            let tr = match act { 1 | 5 | 7 => even, 2 | 6 | 8 => !even, _ => false };
            let b = &mut o.brain.forebrain;
            if tr && act <= 2 { for k in [2, 3, 5] { b.w_reflex[1][k] = -b.w_reflex[1][k]; } }
            // aim: nobody circles any more; one half steers towards light and food, the other half away from it.
            if act >= 5 { let s = if tr { 1.0 } else { -1.0 }; b.w_act[1] = [0.0; 24]; b.w_reflex[1] = [0.0, 0.0, 0.2 * s, 1.4 * s, 0.0, 0.8 * s, 0.0, 0.0]; }
            m.insert(o.id, Q { tr: u8::from(tr), f0: o.fixed, i0: o.ingested, f: o.fixed, i: o.ingested, ox0: o.oxidized + o.fermented, ox: o.oxidized + o.fermented, z0: o.position[2], cell: o.cell, ..Default::default() });
        }
        let mut kids: HashMap<u64, [u64; 2]> = HashMap::new();
        for _ in 0..ticks {
            if act >= 7 { for o in &mut w.life.organisms { if let Some(q) = m.get(&o.id) {
                // The same strong strokes for both halves, only the aim differs.
                o.expr.neural = o.expr.neural.max(0.12);
                let b = &mut o.brain.forebrain; let s = if q.tr == 1 { 1.0 } else { -1.0 };
                b.w_act[0] = [0.0; 24]; b.w_act[1] = [0.0; 24];
                b.w_reflex[0] = [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; b.w_reflex[1] = [0.0, 0.0, 0.2 * s, 1.4 * s, 0.0, 0.8 * s, 0.0, 0.0];
            } } }
            step(&mut w)?;
            for b in &w.life.last_step_births { let mut any = false; for p in [b.parent_a, b.parent_b] { if let Some(q) = m.get_mut(&p) { q.births += 1; any = true; } } if any { kids.insert(b.child_id, [b.parent_a, b.parent_b]); } }
            for x in &w.life.last_step_paid_strokes { if let Some(q) = m.get_mut(&x.org_id) { q.strokes += 1; } }
            for o in &w.life.organisms { if let Some(q) = m.get_mut(&o.id) { q.ticks += 1; q.f = o.fixed; q.i = o.ingested; q.ox = o.oxidized + o.fermented; q.z = o.position[2]; if o.active_speed_ms.is_finite() { q.path += o.active_speed_ms * DT; } q.d[0] += o.step_vel_ms[0] * DT; q.d[1] += o.step_vel_ms[1] * DT; } }
        }
        let live: std::collections::HashSet<u64> = w.life.organisms.iter().map(|o| o.id).collect();
        for (k, p) in &kids { if live.contains(k) { for x in p { if let Some(q) = m.get_mut(x) { q.kids += 1; } } } }
        let mut f = out(&format!("{prefix}_{arm}.tsv"), "id\ttreated\talive\tticks\tstrokes\tfixed\ting\tburnt\tbirths\tkids\tpath\tdx\tdy\tz0\tz\tcell")?;
        for (id, q) in &m { writeln!(f, "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{:.5}\t{:.4}\t{:.4}\t{}", q.tr, u8::from(live.contains(id)), q.ticks, q.strokes, q.f - q.f0, q.i - q.i0, q.ox - q.ox0, q.births, q.kids, q.path, q.d[0], q.d[1], q.z0, q.z, q.cell)?; }
        println!("{arm}: pop {} fixed {}", w.life.organisms.len(), m.values().map(|q| q.f - q.f0).sum::<u64>());
    }
    Ok(())
}

/// The same world with and without the strokes of its swimmers: what the strokes themselves add to the way, against the places of light, food and neighbours.
fn paths(path: &str, file: &str, ticks: u64) -> R {
    let mut w0 = load(path)?;
    step(&mut w0)?;
    let sw: Vec<u64> = w0.life.organisms.iter().filter(|o| swims(o) && !o.sessile_anchored).map(|o| o.id).collect();
    let set: std::collections::HashSet<u64> = sw.iter().copied().collect();
    let mut start: BTreeMap<u64, String> = BTreeMap::new();
    for o in w0.life.organisms.iter().filter(|o| set.contains(&o.id)) {
        // Neighbours: mean direction to the others in the cell within 0.5 m of depth.
        let (mut cx, mut cy, mut n) = (0.0, 0.0, 0);
        for q in &w0.life.organisms { if q.cell == o.cell && q.id != o.id && (q.position[2] - o.position[2]).abs() < 0.5 { let (dx, dy) = (q.position[0] - o.position[0], q.position[1] - o.position[1]); let d = dx.hypot(dy).max(1e-6); cx += dx / d; cy += dy / d; n += 1; } }
        let e = &w0.env_buf()[o.cell];
        start.insert(o.id, format!("{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{n}\t{:.5}\t{:.5}\t{}", o.cell, o.nodes, o.expr.photo, o.expr.gut, e.sea_level_m - o.position[2], o.position[2] - e.elevation_m, o.cpg.amplitude, cx / f64::from(n.max(1)), cy / f64::from(n.max(1)), turn_row(o)));
    }
    let mut way: Vec<BTreeMap<u64, [f64; 6]>> = Vec::new();
    for still in [false, true] {
        let mut w = w0.clone();
        if still { w.life.actuator_mask_diag = sim_life::ActuatorMaskDiag::new_suppress_listed(sw.clone()); }
        let mut m: BTreeMap<u64, [f64; 6]> = BTreeMap::new();
        let mut last: HashMap<u64, f64> = w.life.organisms.iter().map(|o| (o.id, o.heading_rad)).collect();
        for _ in 0..ticks {
            step(&mut w)?;
            for o in w.life.organisms.iter().filter(|o| set.contains(&o.id)) {
                let r = m.entry(o.id).or_default();
                r[0] += o.step_vel_ms[0] * DT; r[1] += o.step_vel_ms[1] * DT; r[2] += o.active_speed_ms * DT; r[5] += 1.0;
                let l = last.insert(o.id, o.heading_rad).unwrap_or(o.heading_rad);
                let d = (o.heading_rad - l + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
                r[3] += d; r[4] += o.action_vec[1] * DT;
            }
        }
        way.push(m);
    }
    let mut f = out(file, "id\tcell\tnodes\tphoto\tgut\tdepth\tz\tamp\tnnear\tcrowdx\tcrowdy\tt0\tt1\tt2\tt3\tt4\tt5\tt6\tt7\tticks\townx\towny\tpath\tyaw\tturn\tdriftx\tdrifty\tyawstill")?;
    for (id, h) in &start {
        if let (Some(a), Some(b)) = (way[0].get(id), way[1].get(id)) {
            if a[5] < ticks as f64 || b[5] < ticks as f64 { continue; }
            writeln!(f, "{id}\t{h}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.4}\t{:.4}\t{:.6}\t{:.6}\t{:.4}", a[5], a[0] - b[0], a[1] - b[1], a[2], a[3], a[4], b[0], b[1], b[3])?;
        }
    }
    Ok(())
}
fn turn_row(o: &Organism) -> String { o.brain.forebrain.w_reflex[1].iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join("\t") }

/// Lines of descent that only mutate. Start: the first genome of every world ("-") or random members of a stored world.
fn newborn(path: &str, file: &str, lines: usize, births: u64) -> R {
    let mut start: Vec<Genome> = vec![basal(false)];
    let mut seed = 99;
    if path != "-" {
        let w = load(path)?; seed = w.seed;
        let wet: Vec<&Organism> = w.life.organisms.iter().filter(|o| o.land.is_none()).collect();
        start = (0..lines).map(|l| (*wet[(splitmix(l as u64 ^ 0xBEE) % wet.len() as u64) as usize].genome).clone()).collect();
    }
    let s = TaxisWorldSettings { use_prepaid_stroke_escrow: true, disable_fixed_rollout_candidates: true, use_funded_target_slew: true, use_settled_interoception: true };
    let body = canonical_anguilliform_swimmer(5);
    let mut f = out(file, "line\tbirths\tloci\tnodes\tdrive\ttc\tth\ttl\tts\ttchem\tactmax\tgain\tse\tgain_light\tgain_chem\tv\td0\td1\td2\td3\td5\tgain_own\tv_own")?;
    for l in 0..lines {
        let mut g = start[l % start.len()].clone();
        for b in 1..=births {
            mutate_detailed(&mut g, seed ^ 0x57EE2, b, (l as u64) << 24 | b, 1.0);
            if b != births && b != births / 4 { continue; }
            let br = PredictiveForebrain::from_genome(&g);
            let t = br.w_reflex[1];
            let mut c = body.clone();
            let d0 = br.w_reflex[0].iter().chain(br.w_act[0].iter()).fold(0.0f32, |a, x| a.max(x.abs()));
            c.brain.forebrain = br;
            let own = c.clone();
            // The drive is given, so that the steering part of every newborn brain can be read.
            c.brain.forebrain.w_reflex[0] = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; c.brain.forebrain.w_act[0] = [0.0; 24];
            let any = t[2] != 0.0 || t[3] != 0.0 || t[5] != 0.0 || c.brain.forebrain.w_act[1].iter().any(|x| *x != 0.0);
            let (r, rl, rc) = if any { (test(&c, &s, seed, BOTH, 4), test(&c, &s, seed, Arm { chem: 0.0, ..BOTH }, 4), test(&c, &s, seed, Arm { light: 0.0, ..BOTH }, 4)) } else { Default::default() };
            let am = c.brain.forebrain.w_act[1].iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let ro = if d0 > 1e-4 { test(&own, &s, seed, BOTH, 4) } else { Res::default() };
            let d = own.brain.forebrain.w_reflex[0];
            writeln!(f, "{l}\t{b}\t{}\t{}\t{d0:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{am:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}", g.loci.len(), develop(&g, 1.0, 0.0).nodes.len(), t[0], t[1], t[2], t[3], t[5], r.gain, r.se, rl.gain, rc.gain, r.v, d[0], d[1], d[2], d[3], d[5], ro.gain, ro.v)?;
        }
    }
    Ok(())
}

fn main() -> R {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("arms") => arms(&a[2], &a[3], a.get(4).is_some()),
        Some("signs") => signs(&a[2], &a[3], a.get(4).map_or(Ok(100), |x| x.parse())?),
        Some("kinesis") => kinesis(&a[2], &a[3], a.get(4).map_or(Ok(100), |x| x.parse())?),
        Some("ocean") => ocean(&a[2], &a[3], a.get(4).map_or(Ok(8), |x| x.parse())?),
        Some("compass") => compass(&a[2], &a[3]),
        Some("flip") => flip(&a[2], &a[3], a[4].parse()?, a.get(5).map_or(Ok(1), |x| x.parse())?, a.get(6).map_or("", String::as_str)),
        Some("paths") => paths(&a[2], &a[3], a[4].parse()?),
        Some("newborn") => newborn(&a[2], &a[3], a[4].parse()?, a[5].parse()?),
        _ => anyhow::bail!("arms | signs | kinesis | ocean | compass | flip | paths | newborn"),
    }
}
