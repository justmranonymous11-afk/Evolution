//! Read-only spatial mechanism diagnostics. Run under scripts/heavy; stdout JSON.
use protocol::{chemistry::*, YEAR};
use serde_json::json;
use sim_geo::{mesh::mesh, ocean_water_umol, Geo};
use std::collections::VecDeque;
fn midranks(v: &[f64]) -> Vec<f64> {
    let mut ids: Vec<_> = (0..v.len()).collect();
    ids.sort_unstable_by(|&i, &j| v[i].total_cmp(&v[j]));
    let mut out = vec![0.; v.len()];
    let mut lo = 0;
    while lo < ids.len() {
        let mut hi = lo + 1;
        while hi < ids.len() && v[ids[hi]] == v[ids[lo]] {
            hi += 1
        }
        let mid = (lo + hi - 1) as f64 / 2.;
        for &i in &ids[lo..hi] {
            out[i] = mid
        }
        lo = hi
    }
    out
}
fn spearman(x: &[f64], y: &[f64]) -> Option<f64> {
    let x = midranks(x);
    let y = midranks(y);
    let mu = (x.len() - 1) as f64 * 0.5;
    let mut s = [0.; 3];
    for (a, b) in x.iter().zip(y) {
        let dx = a - mu;
        let dy = b - mu;
        s[0] += dx * dy;
        s[1] += dx * dx;
        s[2] += dy * dy
    }
    let den = libm::sqrt(s[1] * s[2]);
    (den > 0.).then(|| s[0] / den)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let seed = 20261126;
    let mut g = Geo::new(seed);
    let mut st = [[0; SPECIES]; POOLS];
    for (p, s, n) in [
        (Pool::Ocean, Species::Water, ocean_water_umol(&g)),
        (Pool::Air, Species::Co2, 100_000_000),
        (Pool::Air, Species::Ch4, 8_000_000),
        (Pool::Ocean, Species::Co2, 10_000_000_000),
    ] {
        st[p as usize][s as usize] = n
    }
    let mut book = Ledger::from_stock(st)?;
    let original = book.totals();
    let years = 128;
    let end = years * YEAR;
    g.planet_only(&mut book, 0, end)?;
    let m = mesh();
    let n = m.pos.len();
    let mut distance = vec![u16::MAX; n];
    let mut q = VecDeque::new();
    for (i, &ridge) in g.spreading().iter().enumerate() {
        if ridge {
            distance[i] = 0;
            q.push_back(i)
        }
    }
    while let Some(i) = q.pop_front() {
        for &j in &m.neighbors[i] {
            if distance[j] == u16::MAX {
                distance[j] = distance[i] + 1;
                q.push_back(j)
            }
        }
    }
    let mut ages = Vec::new();
    let mut distances = Vec::new();
    let (mut vents, mut near_rift) = (0, 0);
    for (i, &d) in distance.iter().enumerate() {
        let s = g.site(i, end).unwrap();
        if s.elevation_m < g.sea_level_m(end) {
            ages.push(s.crust_age_myr);
            distances.push(d as f64)
        }
        if s.vent {
            vents += 1;
            if d <= 1 {
                near_rift += 1
            }
        }
    }
    let mut ids: Vec<_> = (0..n).collect();
    ids.sort_unstable_by(|&i, &j| g.elevation_m(j, end).total_cmp(&g.elevation_m(i, end)));
    let peaks = &ids[..n.div_ceil(100)];
    let convergent = g.convergent();
    let near = peaks
        .iter()
        .filter(|&&i| convergent[i] || m.neighbors[i].iter().any(|&j| convergent[j]))
        .count();
    let rho = spearman(&ages, &distances);
    let peaks_fraction = near as f64 / peaks.len() as f64;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"seed":seed,"model_years":years,"tick":end,"initialization":"planetary mechanism fixture","grid_cells":n,"age_sample":"submerged cells","ridge_distance":"shortest path in cell adjacency","age_ridge_spearman":rho,"age_ridge_threshold_met":rho.is_some_and(|v|v>=0.8),"submerged_cells":ages.len(),"peak_cut":"ceil(N*0.01) highest cells","convergent_neighborhood":"point or immediate mesh neighbor","top_cells":peaks.len(),"top_cells_near_convergence":near,"peak_convergence_fraction":peaks_fraction,"peak_convergence_threshold_met":peaks_fraction>=0.70,"vent_cells":vents,"vent_cells_within_one_edge_of_rift":near_rift,"vent_note":"vents are assigned by divergent margin state in this model; this diagnostic tests localization only","atomic_drift":std::array::from_fn::<_,8,_>(|i|(book.totals()[i]-original[i]).to_string())})
        )?
    );
    Ok(())
}
