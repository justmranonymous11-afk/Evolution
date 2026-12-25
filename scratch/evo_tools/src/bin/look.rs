// Second reader's own check program. look WORLD...: static measures of saved worlds, written without the first reader's code.
use sim_world::World;
use world_server::history::unpack;
const CELLS: usize = sim_life::sphere::CELLS;
const B: usize = 12;
fn us(t: f64) -> f64 { let d = (t - 291.0) / 23.0; (-(d * d)).exp() }
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let worlds: Vec<(String, World)> = a.iter().map(|p| Ok((p.clone(), unpack(&std::fs::read(p)?)?))).collect::<anyhow::Result<_>>()?;
    let sp = sim_life::sphere::sphere();
    let temp = |w: &World, c: usize| if w.env_buf().len() == CELLS { let e = &w.env_buf()[c]; if e.is_vent { e.vent_temp_k } else { e.temperature_k } } else { w.geo.cell_temperature_k(c) };
    for (p, w) in &worlds {
        let sea = w.geo.sea_level_m(w.tick);
        let (mut live, mut store, mut heavy, mut heavy_c, mut fl, mut flc, mut nodes) = (0i64, 0i64, 0, 0i64, 0, 0i64, 0usize);
        let mut top: Vec<i64> = vec![];
        // per band: wet cells, sum T, bodies, live C, income rate (lifetime fixed / age)
        let mut b = [(0u32, 0f64, 0u32, 0i64, 0f64, 0f64); B];
        let band = |c: usize| (((sp.pos[c][2] + 1.0) * 0.5 * B as f64) as usize).min(B - 1);
        for c in 0..CELLS { if w.geo.elevation_m(c, w.tick) < sea { let k = &mut b[band(c)]; k.0 += 1; k.1 += temp(w, c); k.5 += us(temp(w, c)); } }
        let mut inc: Vec<(usize, f64)> = vec![];
        for o in &w.life.organisms {
            live += o.biomass; nodes += o.nodes; top.push(o.biomass);
            let need = 2 * 24 + 2 * (o.nodes as i64 - 1);
            let have = o.biomass - o.dismantled_struct_c;
            if have >= need { heavy += 1; heavy_c += o.biomass; store += have - need; }
            if o.live_density_kg_m3() < 1025.0 { fl += 1; flc += o.biomass; }
            let r = o.fixed as f64 / (w.tick - o.birth_tick).max(64) as f64 * 1000.0;
            let k = &mut b[band(o.cell)]; k.2 += 1; k.3 += o.biomass; k.4 += r; inc.push((o.cell, r));
        }
        top.sort_unstable_by(|x, y| y.cmp(x));
        println!("\n{p}\ntick {} pop {} live {live} | ripe bodies {heavy} hold {heavy_c} C, above the birth mass {store} ({:.1} % of live) | heaviest tenth holds {:.1} % | lighter than sea {fl} ({flc} C) | nodes/body {:.2} | air CO2 {} CH4 {}",
            w.tick, w.life.organisms.len(), 100.0 * store as f64 / live as f64, 100.0 * top.iter().take(top.len() / 10).sum::<i64>() as f64 / live as f64, nodes as f64 / w.life.organisms.len() as f64,
            w.ledger.amount(protocol::chemistry::Pool::Air, protocol::chemistry::Species::Co2), w.ledger.amount(protocol::chemistry::Pool::Air, protocol::chemistry::Species::Ch4));
        let tot: f64 = inc.iter().map(|x| x.1).sum();
        println!("band sinlat | wet cells, mean T, light-use | bodies, live C, share of light income");
        for (i, k) in b.iter().enumerate() { if k.0 > 0 { println!("{:2} {:+.2} | {:4} {:6.1} {:.2} | {:5} {:7} {:5.1} %", i, (i as f64 + 0.5) / 6.0 - 1.0, k.0, k.1 / k.0 as f64, k.5 / k.0 as f64, k.2, k.3, 100.0 * k.4 / tot); } }
        for (q, v) in &worlds { if q != p {
            // same bodies, same places, only temperature of world v: change of light income, split into cells that got hotter past 291 K and cells that got colder below it
            let (mut n, mut hot, mut cold) = (0.0, 0.0, 0.0);
            for &(c, r) in &inc { let (t0, t1) = (temp(w, c), temp(v, c)); let d = if us(t0) > 1e-3 { r * (us(t1) / us(t0) - 1.0) } else { 0.0 }; n += d; if t1 > t0 { hot += d } else { cold += d } }
            println!("   with the temperatures of tick {}: income {:+.1} % (cells that warm {:+.1}, cells that cool {:+.1})", v.tick, 100.0 * n / tot, 100.0 * hot / tot, 100.0 * cold / tot);
        } }
    }
    Ok(())
}
