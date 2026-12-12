use super::*;
use crate::crust::CrustKind;
use crate::mesh::{dot, rotate, unit};
use protocol::wire::{Packet, PacketBody};
use std::collections::VecDeque;

fn setup() -> (Geo, Ledger) {
    let g = Geo::new(20261126);
    let stock = recommended_initial_stocks(&g);
    (g, Ledger::from_stock(stock).unwrap())
}

fn midranks(v: &[f64]) -> Vec<f64> {
    let mut ids: Vec<_> = (0..v.len()).collect();
    ids.sort_unstable_by(|&i, &j| v[i].total_cmp(&v[j]));
    let mut out = vec![0.0; v.len()];
    let mut lo = 0;
    while lo < ids.len() {
        let mut hi = lo + 1;
        while hi < ids.len() && v[ids[hi]] == v[ids[lo]] {
            hi += 1;
        }
        let mid = (lo + hi - 1) as f64 / 2.0;
        for &i in &ids[lo..hi] {
            out[i] = mid;
        }
        lo = hi;
    }
    out
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let xr = midranks(x);
    let yr = midranks(y);
    let mu = (xr.len() - 1) as f64 * 0.5;
    let mut s = [0.0; 3];
    for (a, b) in xr.iter().zip(&yr) {
        let dx = a - mu;
        let dy = b - mu;
        s[0] += dx * dy;
        s[1] += dx * dx;
        s[2] += dy * dy;
    }
    s[0] / libm::sqrt(s[1] * s[2])
}

#[test]
fn geometry_and_rotation() {
    let m = mesh();
    assert_eq!(m.pos.len(), 2562);
    assert_eq!(m.neighbors.iter().filter(|n| n.len() == 5).count(), 12);
    assert_eq!(m.neighbors.iter().map(Vec::len).sum::<usize>() / 2, 7680);
    for (i, n) in m.neighbors.iter().enumerate() {
        for &j in n {
            assert!(m.neighbors[j].contains(&i));
        }
    }
    let surface: f64 = m.weight.iter().map(|&n| n as f64 / 55508.0).sum();
    assert!((surface / (4.0 * std::f64::consts::PI * 80.0 * 80.0) - 1.0).abs() < 1e-6);

    let a = m.pos[0];
    let b = m.pos[777];
    let axis = unit([0.4, 0.2, 0.1]);
    let old = libm::acos(dot(a, b));
    let new = libm::acos(dot(rotate(a, axis, 0.319), rotate(b, axis, 0.319)));
    assert!((old - new).abs() < 1e-9);

    // Greedy Voronoi cell lookup matches global dot product maximum.
    for s in 0..100u64 {
        let z = 2.0 * ((draw(42, s, 0, 1) >> 11) as f64 / (1u64 << 53) as f64) - 1.0;
        let lon = ((draw(42, s, 0, 2) >> 11) as f64 / (1u64 << 53) as f64) * std::f64::consts::TAU;
        let r = libm::sqrt((1.0 - z * z).max(0.0));
        let p = [r * libm::cos(lon), r * libm::sin(lon), z];
        let hint = (s as usize * 37) % CELLS;
        let fast = crust::nearest_cell_from(p, hint);
        let exact = (0..CELLS)
            .max_by(|&u, &v| dot(p, m.pos[u]).total_cmp(&dot(p, m.pos[v])))
            .unwrap();
        assert_eq!(fast, exact);
    }
}

#[test]
fn integer_sea_volume_residual() {
    let z = [-9, 0, 3, 3, 7];
    let a = [2, 7, 3, 1, 2];
    let shape = hydrology::Hypsometry {
        bed_um: &z,
        umol_per_um: &a,
    };
    let curve = hydrology::VolumeCurve::new(&z, &a);
    for v in 0..200 {
        let w = hydrology::WaterLedger { ocean_umol: v };
        let s = hydrology::solve_sea_level(&w, &shape).unwrap();
        assert_eq!(s, curve.solve_sea_level(w).unwrap());
        let vol: i64 = z
            .iter()
            .zip(a)
            .map(|(&z, a)| (s.base_um - i64::from(z)).max(0) * a)
            .sum();
        assert_eq!(vol + s.residual_umol, v);
        assert!(s.residual_umol < s.wetted_umol_per_um);
    }
    assert!(
        hydrology::solve_sea_level(&hydrology::WaterLedger { ocean_umol: -1 }, &shape).is_err()
    );
}

#[test]
fn runoff_outlet_closure() {
    let (g, _) = setup();
    let source = (0..CELLS).map(|i| (i % 17) as i64).collect::<Vec<_>>();
    for level in [-30_000_000, 0, 30_000_000] {
        let d = hydrology::Drainage::route(&g.surface.crust.bed_um, level);
        let q = d.accumulate(&source).unwrap();
        let outlets: i64 = q
            .iter()
            .enumerate()
            .filter(|(i, _)| d.parent[*i] as usize == *i)
            .map(|(_, v)| v)
            .sum();
        assert_eq!(outlets, source.iter().sum());
        assert_eq!(d.order.len(), CELLS);
    }
}

#[test]
fn baroclinic_forcing() {
    use hydrology::*;
    assert!((0.06..=0.075).contains(&(saturation_pa(289.0) / saturation_pa(288.0) - 1.0)));

    // 1. Real 2D spherical orographic rain shadow on full Geo ridge under mid-latitude westerlies.
    let mut ridge_geo = Geo::new(20261126);
    let m = mesh();
    {
        let surf = Arc::make_mut(&mut ridge_geo.surface);
        for i in 0..CELLS {
            let p = m.pos[i];
            let lon = libm::atan2(p[1], p[0]);
            let lat = libm::asin(p[2].clamp(-1.0, 1.0));
            if (0.55..=1.05).contains(&lat) && libm::fabs(lon) < 0.18 {
                let h = 15.0 * libm::exp(-(lon / 0.08) * (lon / 0.08)) - 1.0;
                surf.crust.bed_um[i] = libm::round(h * 1e6) as i32;
                surf.crust.continental[i] = h > 0.0;
            } else {
                surf.crust.bed_um[i] = -8_000_000;
                surf.crust.continental[i] = false;
            }
        }
    }
    ridge_geo.sync_surface();
    ridge_geo.weather_enabled = false;
    let mut ridge_l = Ledger::from_stock(recommended_initial_stocks(&ridge_geo)).unwrap();
    ridge_geo.planet_only(&mut ridge_l, 0, 6 * DAY).unwrap();

    let (mut wind_sum, mut wind_n, mut lee_sum, mut lee_n) = (0.0, 0usize, 0.0, 0usize);
    for i in 0..CELLS {
        let p = m.pos[i];
        let lon = libm::atan2(p[1], p[0]);
        let lat = libm::asin(p[2].clamp(-1.0, 1.0));
        if (0.62..=0.95).contains(&lat) {
            let pr = ridge_geo.cell_precip[i] as f64 / m.weight[i] as f64;
            if (-0.15..=-0.01).contains(&lon) {
                wind_sum += pr;
                wind_n += 1;
            } else if (0.04..=0.20).contains(&lon) {
                lee_sum += pr;
                lee_n += 1;
            }
        }
    }
    assert!(wind_n > 0 && lee_n > 0);
    let wind_avg = wind_sum / wind_n as f64;
    let lee_avg = lee_sum / lee_n as f64;
    assert!(
        wind_avg >= 2.0 * lee_avg,
        "expected windward >= 2x leeward precip, got wind={wind_avg}, lee={lee_avg}"
    );

    // 2. Real full-Geo ice-albedo hysteresis sweep: solar_factor 1.00 -> 0.80 -> 1.00.
    let (mut g, mut l) = setup();
    let mut tick = 0u64;
    let step_days = 24u64;
    let mut s_down = None;
    let mut s_up = None;
    let mut t_down = [0.0f64; 21];
    let mut t_up = [0.0f64; 21];
    for k in 0..=20 {
        let sf = 1.00 - 0.01 * k as f64;
        g.solar_factor = sf;
        let next = tick + step_days * DAY;
        g.planet_only(&mut l, tick, next).unwrap();
        tick = next;
        let t_mean = g.temperature_k();
        t_down[k] = t_mean;
        if s_down.is_none() && t_mean <= 264.0 {
            s_down = Some(sf);
        }
    }
    assert!(
        g.temperature_k() < 260.0,
        "planet failed to enter snowball at 0.80 S0: T={}",
        g.temperature_k()
    );
    for k in 0..=20 {
        let sf = 0.80 + 0.01 * k as f64;
        g.solar_factor = sf;
        let next = tick + step_days * DAY;
        g.planet_only(&mut l, tick, next).unwrap();
        tick = next;
        let t_mean = g.temperature_k();
        t_up[20 - k] = t_mean;
        if s_up.is_none() && t_mean >= 273.0 {
            s_up = Some(sf);
        }
    }
    let sd = s_down.expect("did not freeze on downward sweep");
    let su = s_up.expect("did not thaw on upward sweep");
    assert!(
        su - sd >= 0.03,
        "hysteresis width too narrow: s_up={su}, s_down={sd}"
    );
    let max_gap = (0..=20)
        .map(|k| t_down[k] - t_up[k])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_gap > 8.0,
        "bistable temperature separation too narrow: max_gap={max_gap:.2} K (s_down={sd}, s_up={su})"
    );
}

#[test]
fn frozen_input_replay() {
    let (mut g, mut l) = setup();
    g.planet_only(&mut l, 0, YEAR).unwrap();
    assert!(g.pending_l5());
    let mut replay: Geo = bincode::deserialize(&bincode::serialize(&g).unwrap()).unwrap();
    let mut lr = l.clone();
    let t = YEAR + PLATE_DELAY;
    g.planet_only(&mut l, YEAR, t).unwrap();
    replay.planet_only(&mut lr, YEAR, t).unwrap();
    assert_eq!(g.macro_hash().unwrap(), replay.macro_hash().unwrap());
    assert_eq!(l, lr);
    assert!(!g.pending_l5());
}

#[test]
fn event_duration_mass_and_forcing() {
    let (mut g, mut l) = setup();
    let q = l.totals();
    let init_omega = g.ocean_omega(&l);
    let init_ocean_co2 = l.amount(Pool::Ocean, Species::Co2);

    // Build a control twin to isolate LIP temperature/carbonate/O2 signal cleanly.
    let mut g_ctrl = g.clone();
    let mut l_ctrl = l.clone();
    let site = usize::from(g.events.site);
    let pre_site_elev = g.elevation_m(site, 0);

    g.trigger_impact(100);
    g.trigger_lip(100);
    let mut g_lip_only = g_ctrl.clone();
    let mut l_lip_only = l_ctrl.clone();
    g_lip_only.trigger_lip(100);

    let mut min_dt = f64::INFINITY;
    for t in 1..=262_244 {
        g.tick(t, &mut l).unwrap();
        g_ctrl.tick(t, &mut l_ctrl).unwrap();
        g_lip_only.tick(t, &mut l_lip_only).unwrap();
        if t == 101 {
            let quota = g.events.carbon_quota.expect("LIP carbon quota initialized");
            assert!(g.events.injected_ir > 0 && g.events.injected_ir < 65536);
            assert!(g.events.released_co2 > 0 && g.events.released_co2 < quota);
            assert!(g.elevation_m(site, t) < pre_site_elev - 1.0);
        }
        if t == 356 {
            assert_eq!(g.events.injected_ir, 65536);
            assert!(g.par(t) < 0.5);
        }
        if t % DAY == 0 {
            let dt = g_lip_only.temperature_k() - g_ctrl.temperature_k();
            if dt < min_dt {
                min_dt = dt;
            }
        }
    }

    let final_dt = g_lip_only.temperature_k() - g_ctrl.temperature_k();
    assert!(
        min_dt < -1.5,
        "expected LIP SO2 cooling < -1.5 K, got {min_dt}"
    );
    assert!(
        (2.5..=8.5).contains(&final_dt),
        "expected LIP CO2 warming in +2.5..+8.5 K by day 16, got {final_dt}"
    );
    assert!(g.par(262_244) > 0.9);
    assert!(g.events.deposited_ir > 64_000);
    assert_eq!(
        g.events.cell_ir_umol.iter().sum::<i64>(),
        l.amount(Pool::Sediment, Species::Ir)
    );
    assert!(g.events.cell_ir_umol.iter().filter(|&&v| v > 0).count() > 2000);
    assert!(g.events.released_co2 > 1_000_000_000);
    assert_eq!(l.totals(), q);
    assert_eq!(
        g.ice.iter().sum::<i64>(),
        l.amount(Pool::Ice, Species::Water)
    );
    assert_eq!(
        g.cell_ice.iter().sum::<i64>(),
        l.amount(Pool::Ice, Species::Water)
    );
    assert!(l.amount(Pool::Ocean, Species::Acid) > 0);
    assert!(
        l_lip_only.amount(Pool::Ocean, Species::Co2) > init_ocean_co2,
        "LIP CO2 must dissolve into Ocean DIC via Henry's law"
    );
    assert!(
        g_lip_only.ocean_omega(&l_lip_only) < init_omega - 0.5,
        "LIP must substantially drop ocean calcite saturation: init={init_omega}, final={}",
        g_lip_only.ocean_omega(&l_lip_only)
    );
    assert!(
        l_lip_only.amount(Pool::Ocean, Species::O2) < l_ctrl.amount(Pool::Ocean, Species::O2),
        "LIP warming must drive ocean O2 deoxygenation"
    );
    assert!((events::tsunami_ms(10.0) - 9.9045).abs() < 0.001);

    let d = events::transient_crater(100.0, 12000.0, std::f64::consts::FRAC_PI_4, 1.0, 9.81);
    let reference = 1.161
        * libm::pow(100.0, 0.78)
        * libm::pow(12000.0, 0.44)
        * libm::pow(9.81, -0.22)
        * libm::pow(0.7071067811865476, 1.0 / 3.0);
    assert!((d / reference - 1.0).abs() < 0.02);
    assert!((events::attenuation(1.3, 0.65) - 0.13533528323661).abs() < 1e-9);
}

#[test]
fn tsunami_wave_speed_matches_shallow_water() {
    let mut ev = events::Events::default();
    let depth_m = vec![10.0; CELLS];
    let site = 0usize;
    ev.init_tsunami_pulse(site, 1.0, &depth_m);

    let m = mesh();
    let center = m.pos[site];
    let crest_radius = |eta: &[f64]| -> f64 {
        let mut best_r = 0.0;
        let mut best_v = f64::NEG_INFINITY;
        for i in 0..CELLS {
            let r = mesh::RADIUS * libm::acos(dot(center, m.pos[i]).clamp(-1.0, 1.0));
            if r > 15.0 && r < 230.0 && eta[i] > best_v {
                best_v = eta[i];
                best_r = r;
            }
        }
        best_r
    };

    let mut r1 = 0.0;
    let mut r2 = 0.0;
    for step in 1..=360 {
        ev.step_tsunami(&depth_m);
        if step == 120 {
            r1 = crest_radius(&ev.tsunami_m);
        }
        if step == 360 {
            r2 = crest_radius(&ev.tsunami_m);
        }
    }
    let dt = (360 - 120) as f64 * events::WAVE_DT_S;
    let c_measured = (r2 - r1) / dt;
    let c_theory = events::tsunami_ms(10.0);
    assert!(
        (c_measured / c_theory - 1.0).abs() <= 0.05,
        "tsunami speed mismatch: measured={c_measured}, theory={c_theory}"
    );
}

#[test]
fn ten_year_weather_invariance() {
    let (mut a, mut la) = setup();
    let (mut b, mut lb) = (a.clone(), la.clone());
    b.weather_enabled = false;
    a.planet_only(&mut la, 0, 10 * YEAR).unwrap();
    b.planet_only(&mut lb, 0, 10 * YEAR).unwrap();
    assert_eq!(a.macro_hash().unwrap(), b.macro_hash().unwrap());
    assert_eq!(la, lb);

    let m = mesh();
    let sum_rain: f64 = (0..CELLS)
        .map(|i| a.l2_rain_anomaly(i) * m.weight[i] as f64)
        .sum();
    let sum_wind_u: f64 = (0..CELLS)
        .map(|i| a.l2_wind_uv(i)[0] * m.weight[i] as f64)
        .sum();
    let sum_wind_v: f64 = (0..CELLS)
        .map(|i| a.l2_wind_uv(i)[1] * m.weight[i] as f64)
        .sum();
    assert!(sum_rain.abs() < 1e-8);
    assert!(sum_wind_u.abs() < 1e-8);
    assert!(sum_wind_v.abs() < 1e-8);
    let max_rain = (0..CELLS)
        .map(|i| libm::fabs(a.l2_rain_anomaly(i)))
        .fold(0.0f64, f64::max);
    let max_wind = (0..CELLS)
        .map(|i| libm::fabs(a.l2_wind_uv(i)[0]))
        .fold(0.0f64, f64::max);
    assert!(max_rain > 0.05 && max_wind > 0.2);
}

#[test]
fn jump_matches_dense() {
    let (mut a, mut la) = setup();
    let (mut b, mut lb) = (a.clone(), la.clone());
    let end = YEAR + PLATE_DELAY;
    for t in 1..=end {
        a.tick(t, &mut la).unwrap();
    }
    b.planet_only(&mut lb, 0, end).unwrap();
    assert_eq!(
        bincode::serialize(&a).unwrap(),
        bincode::serialize(&b).unwrap()
    );
    assert_eq!(la, lb);
}

#[test]
fn tectonics_128y_spearman_peaks_vents_and_rotation() {
    let (mut g, mut l) = setup();
    let end = 128 * YEAR;
    g.planet_only(&mut l, 0, end).unwrap();

    let m = mesh();
    let mut dist = vec![u16::MAX; CELLS];
    let mut q = VecDeque::new();
    for (i, &ridge) in g.spreading().iter().enumerate() {
        if ridge {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        for &j in &m.neighbors[i] {
            if dist[j] == u16::MAX {
                dist[j] = dist[i] + 1;
                q.push_back(j);
            }
        }
    }

    let mut ages = Vec::new();
    let mut distances = Vec::new();
    let (mut vents, mut near_rift) = (0usize, 0usize);
    let sea = g.sea_level_m(end);
    for (i, &d) in dist.iter().enumerate() {
        let s = g.site(i, end).unwrap();
        if s.elevation_m < sea {
            ages.push(s.crust_age_myr);
            distances.push(d as f64);
        }
        if s.vent {
            vents += 1;
            if d <= 1 {
                near_rift += 1;
            }
        }
    }
    let rho = spearman(&ages, &distances);
    assert!(rho >= 0.85, "age-ridge Spearman too low: {rho}");

    let mut ids: Vec<_> = (0..CELLS).collect();
    ids.sort_unstable_by(|&i, &j| g.elevation_m(j, end).total_cmp(&g.elevation_m(i, end)));
    let peaks = &ids[..CELLS.div_ceil(100)];
    let conv = g.convergent();
    let near_conv = peaks
        .iter()
        .filter(|&&i| conv[i] || m.neighbors[i].iter().any(|&j| conv[j]))
        .count();
    let peak_frac = near_conv as f64 / peaks.len() as f64;
    assert!(
        peak_frac >= 0.80,
        "peak convergence fraction too low: {peak_frac}"
    );

    assert!(vents > 0);
    let vent_frac = near_rift as f64 / vents as f64;
    assert!(vent_frac >= 0.85, "rift vent fraction too low: {vent_frac}");
    assert_ne!(
        g.surface.crust.vent,
        g.spreading(),
        "vents must not be a boolean copy of spreading"
    );

    // Verify rigid intra-plate particle distance invariance < 1e-9 rad across an L5 step.
    let c0 = &g.surface.crust;
    let c1 = c0.advance(g.geo_accel);
    let mut p0_by_id = Vec::new();
    for p in &c0.particles {
        if p.kind == CrustKind::Continental {
            p0_by_id.push((p.id, p.plate, p.pos));
        }
    }
    let p1_cont: Vec<_> = c1
        .particles
        .iter()
        .filter(|p| p.kind == CrustKind::Continental)
        .collect();
    assert_eq!(p0_by_id.len(), p1_cont.len());
    for plate_id in 0..crust::PLATES as u8 {
        let before: Vec<_> = p0_by_id.iter().filter(|x| x.1 == plate_id).collect();
        let after: Vec<_> = p1_cont.iter().filter(|x| x.plate == plate_id).collect();
        if before.len() >= 2 {
            let d_old = libm::acos(dot(before[0].2, before[before.len() - 1].2).clamp(-1.0, 1.0));
            let d_new =
                libm::acos(dot(after[0].pos, after[after.len() - 1].pos).clamp(-1.0, 1.0));
            assert!((d_old - d_new).abs() < 1e-9);
        }
    }
}

#[test]
fn air_ocean_gas_exchange_and_carbonate_omega() {
    let (g, l) = setup();
    let omega = g.ocean_omega(&l);
    assert!(
        (2.5..=3.5).contains(&omega),
        "recommended initial ocean Omega expected near 3.0, got {omega}"
    );

    // Ozone UV shield scales inversely with pO2^0.4.
    let uv_low = uv_transmittance(&l);
    let mut st_ox = recommended_initial_stocks(&g);
    st_ox[Pool::Air as usize][Species::O2 as usize] = 200_000_000;
    let l_high = Ledger::from_stock(st_ox).unwrap();
    let uv_high = uv_transmittance(&l_high);
    assert!(uv_high < 0.1 * uv_low);
}

#[test]
fn taphonomy_drill_core_and_strata_cap() {
    let (mut g, _) = setup();
    let cell = 42usize;
    let hard_fossil = FossilSummary {
        tick: 10_000,
        genome_hash: [1; 8],
        nodes: 8,
        mineral_q: 230,
        symmetry: 2,
        soft_body_preserved: false,
        phenotype: [0.5; 6],
    };
    let soft_fossil = FossilSummary {
        tick: 10_001,
        genome_hash: [2; 8],
        nodes: 5,
        mineral_q: 0,
        symmetry: 1,
        soft_body_preserved: true,
        phenotype: [0.2; 6],
    };

    let mut preserved_hard = 0;
    let mut preserved_soft_anoxic = 0;
    let mut preserved_soft_oxic = 0;
    for i in 0..80 {
        let mut f1 = hard_fossil.clone();
        f1.tick += i;
        if g.record_fossil(cell, f1, 2.0, 0.9) {
            preserved_hard += 1;
        }
        let mut f2 = soft_fossil.clone();
        f2.tick += i;
        if g.record_fossil(cell + 1, f2.clone(), 2.0, 0.05) {
            preserved_soft_anoxic += 1;
        }
        if g.record_fossil(cell + 2, f2, 2.0, 0.95) {
            preserved_soft_oxic += 1;
        }
    }
    assert!(preserved_hard > 20);
    assert!(preserved_soft_anoxic > preserved_soft_oxic);

    let core = g.drill_core(cell);
    assert!(!core.is_empty() && core.len() <= protocol::STRATA_CAP);
    assert!(core.iter().any(|s| s.fossil.is_some()));
}

#[test]
fn stommel_gyres_and_claw_clouds() {
    let (g, _) = setup();
    let c = &g.surface.crust;
    let mut max_land_spd = 0.0f64;
    let mut max_ocean_spd = 0.0f64;
    let mut ocean_cell = 0usize;
    for i in 0..CELLS {
        let uv = g.ocean_current_uv(i);
        let spd = libm::sqrt(uv[0] * uv[0] + uv[1] * uv[1]);
        if c.continental[i] {
            max_land_spd = max_land_spd.max(spd);
        } else {
            if spd > max_ocean_spd {
                max_ocean_spd = spd;
                ocean_cell = i;
            }
        }
    }
    assert!(max_land_spd < 1e-12);
    assert!(max_ocean_spd > 0.05);
    assert!(g.cloud_tau(ocean_cell, 2500.0) > g.cloud_tau(ocean_cell, 0.0));
}

#[test]
fn thread_determinism_1_4_16() {
    let mut hashes = Vec::new();
    for threads in [1usize, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(4 * 1024 * 1024)
            .build()
            .unwrap();
        let bytes = pool.install(|| {
            let (mut g, mut l) = setup();
            g.planet_only(&mut l, 0, YEAR - 1).unwrap();
            for t in YEAR..=YEAR + PLATE_DELAY {
                g.tick(t, &mut l).unwrap();
            }
            bincode::serialize(&(g, l)).unwrap()
        });
        hashes.push(blake3::hash(&bytes).to_hex().to_string());
    }
    assert_eq!(hashes[0], hashes[1]);
    assert_eq!(hashes[1], hashes[2]);
}

#[test]
fn phase_b_wire_packets_finite() {
    let (mut g, mut l) = setup();
    g.trigger_impact(100);
    g.trigger_lip(100);
    for t in 1..=300 {
        g.tick(t, &mut l).unwrap();
    }
    let gp = g.geology_packet(0, 300, 0, CELLS);
    assert_eq!(gp.cells.len(), CELLS);
    assert!(gp.crater_diam_m > 0.0);
    let wp = g.weather_packet(0, 300, 0, CELLS);
    assert_eq!(wp.cells.len(), CELLS);
    let oc = g.orbital_cells(0, CELLS, &vec![10.0; CELLS]);
    assert_eq!(oc.len(), CELLS);

    for body in [PacketBody::Geology(gp), PacketBody::Weather(wp)] {
        let pkt = Packet {
            world: 0,
            tick: 300,
            body,
        };
        let enc = pkt.encode().unwrap();
        assert_eq!(Packet::decode(&enc).unwrap(), pkt);
    }
}

#[test]
fn custom_physics_star_vents_and_radiation() {
    let (g_base, l_base) = setup();
    let uv_sun = g_base.uv_transmittance(&l_base);
    let base_vents = (0..CELLS)
        .filter(|&i| g_base.site(i, 0).unwrap().vent)
        .count();
    assert!(base_vents > 0);

    // M-dwarf (3200 K) lowers UV fraction physically; F-star (7200 K) raises UV fraction.
    let mut g_mdwarf = g_base.clone();
    g_mdwarf.set_custom_physics(3200.0, 1.0, 1.0);
    let uv_mdwarf = g_mdwarf.uv_transmittance(&l_base);
    assert!(uv_mdwarf < 0.25 * uv_sun);

    let mut g_fstar = g_base.clone();
    g_fstar.set_custom_physics(7200.0, 1.0, 1.0);
    let uv_fstar = g_fstar.uv_transmittance(&l_base);
    assert!(uv_fstar > 1.8 * uv_sun);

    // Radiation scale modulates UV directly (0.0 = shielded dark ocean, 2.5 = high flare flux).
    let mut g_dark = g_base.clone();
    g_dark.set_custom_physics(5778.0, 1.0, 0.0);
    assert!(libm::fabs(g_dark.uv_transmittance(&l_base)) < 1e-12);

    let mut g_rad = g_base.clone();
    g_rad.set_custom_physics(5778.0, 1.0, 2.5);
    assert!(libm::fabs(g_rad.uv_transmittance(&l_base) - 2.5 * uv_sun) < 1e-9);

    // Vent flux scale physically shuts down vents at 0.0 and expands/heats hydrothermal vents at 2.0.
    let mut g_novent = g_base.clone();
    let mut l_novent = l_base.clone();
    let initial_atoms = l_novent.totals();
    g_novent.set_custom_physics(5778.0, 0.0, 1.0);
    let zero_vents = (0..CELLS)
        .filter(|&i| g_novent.site(i, 0).unwrap().vent)
        .count();
    assert_eq!(zero_vents, 0);

    let mut g_hotvent = g_base.clone();
    g_hotvent.set_custom_physics(5778.0, 2.0, 1.0);
    let hot_vents = (0..CELLS)
        .filter(|&i| g_hotvent.site(i, 0).unwrap().vent)
        .count();
    assert!(hot_vents >= base_vents);

    g_novent.planet_only(&mut l_novent, 0, YEAR + PLATE_DELAY).unwrap();
    let post_l5_vents = (0..CELLS)
        .filter(|&i| g_novent.site(i, YEAR + PLATE_DELAY).unwrap().vent)
        .count();
    assert_eq!(post_l5_vents, 0);
    assert_eq!(l_novent.totals(), initial_atoms);
}

#[test]
fn is_geom_settled_rejects_sub_picometer_ramp_until_ice_delay() {
    let mut g = Geo::new(2026);
    g.previous_sea = 1.0;
    g.sea = SeaSolution {
        base_um: 1_000_000,
        residual_umol: 1,
        wetted_umol_per_um: 2_199_023,
    };
    g.sea_commit = 0;
    assert_eq!(g.sea_level_m(7).to_bits(), g.sea_level_m(8).to_bits());
    assert_ne!(g.sea.metres().to_bits(), g.previous_sea.to_bits());
    assert!(!g.is_geom_settled(0));
    assert!(!g.is_geom_settled(7));
    assert!(!g.is_geom_settled(ICE_DELAY - 1));
    assert!(g.is_geom_settled(ICE_DELAY));
}

#[test]
fn record_fossil_wraps_cleanly_at_u64_max() {
    let mut g = Geo::new(2026);
    g.fossil_draws = u64::MAX - 499;
    let fossil = protocol::FossilSummary {
        tick: 100,
        genome_hash: [0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0x00, 0x01],
        nodes: 4,
        symmetry: 2,
        mineral_q: 255,
        soft_body_preserved: true,
        phenotype: [0.0; 6],
    };
    let mut preserved = false;
    for t_off in 0..32u64 {
        g.fossil_draws = u64::MAX - 499;
        let mut f = fossil.clone();
        f.tick = 100 + t_off;
        if g.record_fossil(0, f, 100.0, 0.0) {
            preserved = true;
            assert_eq!(g.fossil_draws, u64::MAX - 497);
            break;
        }
        assert_eq!(g.fossil_draws, u64::MAX - 498);
    }
    assert!(preserved, "expected at least one draw to preserve fossil");
    g.fossil_draws = u64::MAX;
    let _ = g.record_fossil(0, fossil, 0.0, 1.0);
    assert!(g.fossil_draws <= 1);
}

#[test]
fn lip_released_co2_overflow_rolls_back_atomically() {
    use protocol::chemistry::{Pool, Species, POOLS, SPECIES};

    let q: i64 = 1i64 << 59;
    let mut stock = [[0i64; SPECIES]; POOLS];
    stock[Pool::Ocean as usize][Species::Co2 as usize] = 10 * q;
    stock[Pool::Mantle as usize][Species::Co2 as usize] = q;
    let mut book = Ledger::from_stock(stock).unwrap();
    let initial_totals = book.totals();

    let mut ev = events::Events::default();
    for k in 0..15u64 {
        let start = k * (events::LIP_WINDOW + 10) + 1;
        ev.add_lip(start, 0);
        ev.material(start + events::LIP_WINDOW, &mut book).unwrap();
        assert_eq!(ev.released_co2, (k as i64 + 1) * q);
        book.transfer(Pool::Air, Pool::Mantle, Species::Co2, q)
            .unwrap();
    }

    let start_15 = 15 * (events::LIP_WINDOW + 10) + 1;
    ev.add_lip(start_15, 0);
    let ev_before = bincode::serialize(&ev).unwrap();
    let book_before = bincode::serialize(&book).unwrap();

    let err = ev
        .material(start_15 + events::LIP_WINDOW, &mut book)
        .unwrap_err();
    assert_eq!(err, "events released_co2 overflow");
    assert_eq!(bincode::serialize(&ev).unwrap(), ev_before);
    assert_eq!(bincode::serialize(&book).unwrap(), book_before);
    assert_eq!(book.totals(), initial_totals);
}

#[test]
fn distribute_ir_max_usize_cursor_advances_without_overflow() {
    let mut ev = events::Events::default();
    let n_cells = ev.cell_ir_umol.len();
    assert!(n_cells > 1);
    ev.ir_cursor = usize::MAX;
    let idx0 = usize::MAX % n_cells;
    let per_cell_1 = ev.distribute_ir(1).unwrap();
    assert_eq!(per_cell_1.iter().map(|&v| i64::from(v)).sum::<i64>(), 1);
    assert_eq!(per_cell_1[idx0], 1);
    assert_eq!(ev.cell_ir_umol[idx0], 1);
    assert_eq!(ev.ir_cursor, (idx0 + 131) % n_cells);

    let per_cell_2 = ev.distribute_ir(7).unwrap();
    assert_eq!(per_cell_2.iter().map(|&v| i64::from(v)).sum::<i64>(), 7);
    assert_eq!(ev.cell_ir_umol.iter().sum::<i64>(), 8);
    assert!(ev.ir_cursor < n_cells);
}

#[test]
fn events_multi_event_and_ir_so2_overflow_roll_back_atomically() {
    use protocol::chemistry::{Pool, Species, POOLS, SPECIES};

    // Multi-event same-tick rollback: first active LIP transfers CO2 cleanly,
    // second active LIP overflows `released_co2` -> full atomic rollback of both `ev` and `book`.
    let mut stock = [[0i64; SPECIES]; POOLS];
    stock[Pool::Ocean as usize][Species::Co2 as usize] = 10_000;
    stock[Pool::Mantle as usize][Species::Co2 as usize] = 5_000;
    let mut book = Ledger::from_stock(stock).unwrap();
    let initial_totals = book.totals();
    let mut ev = events::Events::default();
    ev.released_co2 = i64::MAX - 1_500;
    ev.add_lip(1, 0);
    ev.add_lip(1, 1);

    // Pre-check: a single-LIP clone with the same headroom completes LIP #0 cleanly (+1_000 CO2).
    let mut ev_one = ev.clone();
    ev_one.active.truncate(1);
    let mut book_one = book.clone();
    ev_one
        .material(1 + events::LIP_WINDOW, &mut book_one)
        .unwrap();
    assert_eq!(ev_one.released_co2, i64::MAX - 500);
    assert_eq!(book_one.amount(Pool::Mantle, Species::Co2), 4_000);

    let ev_before = bincode::serialize(&ev).unwrap();
    let book_before = bincode::serialize(&book).unwrap();
    let err = ev
        .material(1 + events::LIP_WINDOW, &mut book)
        .unwrap_err();
    assert_eq!(err, "events released_co2 overflow");
    assert_eq!(bincode::serialize(&ev).unwrap(), ev_before);
    assert_eq!(bincode::serialize(&book).unwrap(), book_before);
    assert_eq!(book.totals(), initial_totals);

    // SO2 overflow rollback.
    let mut stock_s = [[0i64; SPECIES]; POOLS];
    stock_s[Pool::Mantle as usize][Species::So2 as usize] = 1_000_000;
    let mut book_s = Ledger::from_stock(stock_s).unwrap();
    let mut ev_s = events::Events::default();
    ev_s.released_so2 = i64::MAX - 10;
    ev_s.add_lip(1, 0);
    let ev_s_before = bincode::serialize(&ev_s).unwrap();
    let book_s_before = bincode::serialize(&book_s).unwrap();
    assert_eq!(
        ev_s.material(1 + events::LIP_WINDOW, &mut book_s)
            .unwrap_err(),
        "events released_so2 overflow"
    );
    assert_eq!(bincode::serialize(&ev_s).unwrap(), ev_s_before);
    assert_eq!(bincode::serialize(&book_s).unwrap(), book_s_before);

    // Impact injected_ir overflow rollback.
    let mut stock_i = [[0i64; SPECIES]; POOLS];
    stock_i[Pool::Space as usize][Species::Ir as usize] = 100_000;
    let mut book_i = Ledger::from_stock(stock_i).unwrap();
    let mut ev_i = events::Events::default();
    ev_i.injected_ir = i64::MAX - 10;
    ev_i.add_impact(1, 0, 0.25, 12_000.0, std::f64::consts::FRAC_PI_4);
    let ev_i_before = bincode::serialize(&ev_i).unwrap();
    let book_i_before = bincode::serialize(&book_i).unwrap();
    assert_eq!(
        ev_i.material(1 + events::IMPACT_WINDOW, &mut book_i)
            .unwrap_err(),
        "events injected_ir overflow"
    );
    assert_eq!(bincode::serialize(&ev_i).unwrap(), ev_i_before);
    assert_eq!(bincode::serialize(&book_i).unwrap(), book_i_before);

    // Impact deposited_ir overflow rollback.
    let mut stock_d = [[0i64; SPECIES]; POOLS];
    stock_d[Pool::Air as usize][Species::Ir as usize] = 100_000;
    let mut book_d = Ledger::from_stock(stock_d).unwrap();
    let mut ev_d = events::Events::default();
    ev_d.deposited_ir = i64::MAX - 10;
    ev_d.add_impact(1, 0, 0.25, 12_000.0, std::f64::consts::FRAC_PI_4);
    ev_d.active[0].ir_injected = ev_d.active[0].ir_target;
    let ev_d_before = bincode::serialize(&ev_d).unwrap();
    let book_d_before = bincode::serialize(&book_d).unwrap();
    assert_eq!(
        ev_d.material(1 + events::IMPACT_WINDOW + 1_000_000, &mut book_d)
            .unwrap_err(),
        "events deposited_ir overflow"
    );
    assert_eq!(bincode::serialize(&ev_d).unwrap(), ev_d_before);
    assert_eq!(bincode::serialize(&book_d).unwrap(), book_d_before);

    // distribute_ir cell_ir_umol and i32 truncation overflow rollback.
    let mut ev_c = events::Events::default();
    ev_c.cell_ir_umol[0] = i64::MAX;
    let ev_c_before = bincode::serialize(&ev_c).unwrap();
    assert_eq!(ev_c.distribute_ir(100_000).unwrap_err(), "cell_ir_umol overflow");
    assert_eq!(bincode::serialize(&ev_c).unwrap(), ev_c_before);
    assert_eq!(
        ev_c.distribute_ir(i64::MAX).unwrap_err(),
        "ir per_cell i32 overflow"
    );
    assert_eq!(bincode::serialize(&ev_c).unwrap(), ev_c_before);
}
