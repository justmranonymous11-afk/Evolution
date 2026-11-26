use super::*;
use crate::mesh::{dot, rotate, unit};
use protocol::chemistry::*;
fn setup() -> (Geo, Ledger) {
    let g = Geo::new(20261126);
    let mut stock = [[0; SPECIES]; POOLS];
    for (p, s, q) in [
        (Pool::Ocean, Species::Water, ocean_water_umol(&g)),
        (Pool::Air, Species::Co2, 100_000_000),
        (Pool::Ocean, Species::Co2, 10_000_000_000),
        (Pool::Air, Species::Ch4, 8_000_000),
        (Pool::Air, Species::O2, 1_000_000),
        (Pool::Mantle, Species::Co2, 2_000_000_000),
        (Pool::Mantle, Species::So2, 500_000),
        (Pool::Space, Species::Ir, 1_000_000),
    ] {
        stock[p as usize][s as usize] = q
    }
    (g, Ledger::from_stock(stock).unwrap())
}
#[test]
fn geometry_and_rotation() {
    let m = mesh();
    assert_eq!(m.pos.len(), 2562);
    assert_eq!(m.neighbors.iter().filter(|n| n.len() == 5).count(), 12);
    assert_eq!(m.neighbors.iter().map(Vec::len).sum::<usize>() / 2, 7680);
    for (i, n) in m.neighbors.iter().enumerate() {
        for &j in n {
            assert!(m.neighbors[j].contains(&i))
        }
    }
    let surface: f64 = m.weight.iter().map(|&n| n as f64 / 55508.).sum();
    assert!((surface / (4. * std::f64::consts::PI * 80. * 80.) - 1.).abs() < 1e-6);
    let a = m.pos[0];
    let b = m.pos[777];
    let axis = unit([0.4, 0.2, 0.1]);
    let old = libm::acos(dot(a, b));
    let new = libm::acos(dot(rotate(a, axis, 0.319), rotate(b, axis, 0.319)));
    assert!((old - new).abs() < 1e-9)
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
        assert!(s.residual_umol < s.wetted_umol_per_um)
    }
    assert!(hydrology::solve_sea_level(&hydrology::WaterLedger { ocean_umol: -1 }, &shape).is_err())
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
        assert_eq!(d.order.len(), CELLS)
    }
}
#[test]
fn baroclinic_forcing() {
    use hydrology::*;
    assert!((0.06..=0.075).contains(&(saturation_pa(289.) / saturation_pa(288.) - 1.)));
    assert!(rain_weight(0.12) / rain_weight(-0.12) >= 2.);
    let equilibrate = |s: f64, mut t: f64| {
        for _ in 0..1800 {
            t += 0.03 * radiation(s / 4., t, 0.63)
        }
        t
    };
    let mut cold = 235.;
    let mut warm = 300.;
    let mut thaw = None;
    let mut freeze = None;
    for s in (800..2400).step_by(5) {
        cold = equilibrate(s as f64, cold);
        if cold >= 273. {
            thaw = Some(s);
            break;
        }
    }
    for s in (500..1700).rev().step_by(5) {
        warm = equilibrate(s as f64, warm);
        if warm <= 263. {
            freeze = Some(s);
            break;
        }
    }
    assert!((thaw.unwrap() - freeze.unwrap()) as f64 / 1361. >= 0.03);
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
    g.trigger_impact(100);
    g.trigger_lip(100);
    for t in 100..=262244 {
        g.tick(t, &mut l).unwrap();
        if t == 101 {
            assert!(g.events.injected_ir < 65536 && g.events.released_co2 < 100_000)
        }
        if t == 356 {
            assert_eq!(g.events.injected_ir, 65536);
            assert!(g.par(t) < 0.5)
        }
    }
    assert!(g.par(262244) > 0.9);
    assert!(g.events.deposited_ir > 64000);
    assert!(g.events.released_co2 > 1_000_000_000);
    assert_eq!(l.totals(), q);
    assert_eq!(
        g.ice.iter().sum::<i64>(),
        l.amount(Pool::Ice, Species::Water)
    );
    assert!(l.amount(Pool::Ocean, Species::Acid) > 0);
    assert!((events::tsunami_ms(10.) - 9.9045).abs() < 0.001);
    // Independent reference to the stated analytical scaling law.
    let d = events::transient_crater(100., 12000., std::f64::consts::FRAC_PI_4, 1., 9.81);
    let reference = 1.161
        * 100_f64.powf(0.78)
        * 12000_f64.powf(0.44)
        * 9.81_f64.powf(-0.22)
        * 0.7071067811865476_f64.powf(1. / 3.);
    assert!((d / reference - 1.).abs() < 0.02);
    assert!((events::attenuation(1.3, 0.65) - 0.13533528323661).abs() < 1e-9)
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
    let sum: f64 = (0..CELLS)
        .map(|i| a.weather_anomaly(i) * mesh().weight[i] as f64)
        .sum();
    assert!(sum.abs() < 1e-9)
}
#[test]
fn jump_matches_dense() {
    let (mut a, mut la) = setup();
    let (mut b, mut lb) = (a.clone(), la.clone());
    let end = YEAR + PLATE_DELAY;
    for t in 1..=end {
        a.tick(t, &mut la).unwrap()
    }
    b.planet_only(&mut lb, 0, end).unwrap();
    assert_eq!(
        bincode::serialize(&a).unwrap(),
        bincode::serialize(&b).unwrap()
    );
    assert_eq!(la, lb)
}
