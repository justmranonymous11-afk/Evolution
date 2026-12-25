// Throwaway: follows every body of an old world (checkpoint format 5) with the engine of that time.
use bincode::Options;
use sim_world::World;
use std::collections::HashMap;
use std::io::{Read, Write};

#[derive(Default)]
struct R { pa: u64, pb: u64, birth: u64, first: u64, last: u64, mus: f64, neu: f64, gut: f64, photo: f64, nodes: usize, cell: usize, z: f64, fx0: u64, fx: u64, ig0: u64, ig: u64, ox0: u64, ox: u64, path: f64, ticks: u32, act_ticks: u32, births: u32, bio: i64 }

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1])?;
    anyhow::ensure!(&data[..4] == b"GNSC" && u32::from_le_bytes(data[4..8].try_into()?) == 5, "format");
    let mut raw = Vec::new();
    zstd::stream::read::Decoder::new(&data[48..])?.read_to_end(&mut raw)?;
    let codec = bincode::DefaultOptions::new().with_fixint_encoding().with_little_endian();
    let mut w: World = codec.allow_trailing_bytes().deserialize(&raw)?;
    w.audit().map_err(anyhow::Error::msg)?;
    let ticks: u64 = a[2].parse()?;
    let t0 = w.tick;
    let mut m: HashMap<u64, R> = HashMap::new();
    let mut s = std::fs::File::create(format!("{}.series", a[3]))?;
    writeln!(s, "tick\tn\tbirths\tactive\tmus_nerve\tfixed")?;
    for k in 0..=ticks {
        if k > 0 { w.step().map_err(anyhow::Error::msg)?; }
        let mut born = Vec::new();
        for o in &w.life.organisms {
            let r = m.entry(o.id).or_insert_with(|| {
                if k > 0 && o.birth_tick >= t0 { born.push((o.parent, o.second_parent)); }
                R { pa: o.parent, pb: o.second_parent, birth: o.birth_tick, first: w.tick, mus: o.expr.muscle, neu: o.expr.neural, gut: o.expr.gut, photo: o.expr.photo, nodes: o.graph.nodes.len(), fx0: o.fixed, ig0: o.ingested, ox0: o.oxidized + o.fermented, ..Default::default() }
            });
            r.last = w.tick; r.ticks += 1; r.cell = o.cell; r.z += o.position[2];
            r.fx = o.fixed; r.ig = o.ingested; r.ox = o.oxidized + o.fermented; r.bio = o.biomass;
            if o.active_speed_ms.is_finite() { r.path += o.active_speed_ms / 32.0; r.act_ticks += u32::from(o.active_speed_ms > 0.002); }
        }
        for (p, q) in born { for x in [p, q] { if x != 0 { if let Some(r) = m.get_mut(&x) { r.births += 1; } } } }
        if k % 128 == 0 {
            let o = &w.life.organisms;
            writeln!(s, "{}\t{}\t{}\t{}\t{}\t{}", w.tick, o.len(), w.life.births, o.iter().filter(|x| x.active_speed_ms > 0.002).count(), o.iter().filter(|x| x.expr.muscle > 0.02 && x.expr.neural > 1e-4).count(), w.life.gross_fixed)?;
        }
    }
    let end = w.tick;
    let mut f = std::io::BufWriter::new(std::fs::File::create(format!("{}.tsv", a[3]))?);
    writeln!(f, "id\tpa\tpb\tbirth\tfirst\tlast\talive\tstart\tmuscle\tneural\tgut\tphoto\tnodes\tcell\tz\tfixed\ting\tox\tpath\tticks\tact_ticks\tbirths\tbio")?;
    let mut ids: Vec<_> = m.keys().copied().collect(); ids.sort_unstable();
    for id in ids { let r = &m[&id];
        writeln!(f, "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{t0}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{:.3}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}", r.pa, r.pb, r.birth, r.first, r.last, u8::from(r.last == end), r.mus, r.neu, r.gut, r.photo, r.nodes, r.cell, r.z / f64::from(r.ticks), r.fx - r.fx0, r.ig - r.ig0, r.ox - r.ox0, r.path, r.ticks, r.act_ticks, r.births, r.bio)?; }
    Ok(())
}
