//! Lagrangian crust tectonics on the 2,562-cell sphere.
//! Plates rigidly rotate crust particles around Euler poles, spawn new oceanic
//! basalt only at divergent rifts, subduct old slabs at convergent trenches,
//! build orogenic roots with Airy + glacial isostasy, and incise river basins
//! via routed stream-power erosion.

use crate::hydrology::{mesh_geom, solve_stommel_gyres, Drainage, rain_weight};
use crate::mesh::{add, cross, dot, mesh, rotate, scale, sub, unit, CELLS, RADIUS, V};
use protocol::{draw, FossilSummary, Lithology, StratumLayer, CRUST_CAP, STRATA_CAP};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const PLATES: usize = 7;
const TAU: f64 = std::f64::consts::TAU;
const HOTSPOTS: usize = 4;

pub const FLAG_ASH: u8 = 1 << 0;
pub const FLAG_DIAMICTITE: u8 = 1 << 1;
pub const FLAG_EJECTA: u8 = 1 << 2;
pub const FLAG_FOSSIL: u8 = 1 << 3;
const MARKER_FLAGS: u8 = FLAG_ASH | FLAG_DIAMICTITE | FLAG_EJECTA | FLAG_FOSSIL;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[repr(u8)]
pub enum CrustKind {
    Oceanic = 0,
    Continental = 1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrustParticle {
    pub id: u64,
    pub pos: V,
    pub cell: u16,
    pub plate: u8,
    pub kind: CrustKind,
    pub age_kyr: u32,
    pub crust_thickness_m: f64,
    pub orogeny_m: f64,
    pub sediment_m: f64,
    pub strata: VecDeque<StratumLayer>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Plate {
    pub center: V,
    pub axis: V,
    pub radians_per_year: f64,
    pub shelf_cos: f64,
}

fn random(seed: u64, id: u64, channel: u64) -> f64 {
    (draw(seed, 0, id, channel) >> 11) as f64 / (1u64 << 53) as f64
}

fn orthogonal_axis(center: V, raw: V) -> V {
    // Project out part of center component so plates genuinely translate instead of spinning in place.
    let proj = dot(raw, center);
    let clamped = proj.clamp(-0.45, 0.45);
    let perp = add(sub(raw, scale(center, proj)), scale(center, clamped));
    let n2 = dot(perp, perp);
    if n2 > 1e-12 {
        unit(perp)
    } else {
        let fallback = if libm::fabs(center[2]) < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        unit(cross(center, fallback))
    }
}

pub fn initial_plates(seed: u64) -> [Plate; PLATES] {
    std::array::from_fn(|i| {
        let z = 2.0 * (i as f64 + 0.5) / PLATES as f64 - 1.0;
        let lon = i as f64 * 2.3999632297 + random(seed, 0, 0) * TAU;
        let r = libm::sqrt((1.0 - z * z).max(0.0));
        let c = [r * libm::cos(lon), r * libm::sin(lon), z];
        let angle = random(seed, i as u64, 1) * TAU;
        let za = 2.0 * random(seed, i as u64, 2) - 1.0;
        let ar = libm::sqrt((1.0 - za * za).max(0.0));
        let raw_axis = [ar * libm::cos(angle), ar * libm::sin(angle), za];
        let axis = orthogonal_axis(c, raw_axis);
        // ~3.2e-4 .. 5.6e-4 rad per canonical 20 kyr model-year (~6.4..11.2 rad in 400 Myr).
        let speed = 3.2e-4 + 2.4e-4 * random(seed, i as u64, 3);
        Plate {
            center: c,
            axis,
            radians_per_year: speed,
            // ~5.5-7.5% spherical cap per continental craton (6 cratons total ~32% land).
            shelf_cos: 0.875 + 0.035 * random(seed, i as u64, 4),
        }
    })
}

/// Greedy hill-climbing Voronoi lookup on the convex icosphere Delaunay mesh.
pub fn nearest_cell_from(pos: V, hint: usize) -> usize {
    let m = mesh();
    let mut cur = hint.min(CELLS - 1);
    let mut best = dot(pos, m.pos[cur]);
    for _ in 0..64 {
        let mut next = cur;
        for &nbr in &m.neighbors[cur] {
            let d = dot(pos, m.pos[nbr]);
            if d > best {
                best = d;
                next = nbr;
            }
        }
        if next == cur {
            return cur;
        }
        cur = next;
    }
    cur
}

fn particle_tangent_offsets(p: V) -> [V; 4] {
    let up = if libm::fabs(p[2]) < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e = unit(cross(up, p));
    let n = unit(cross(p, e));
    let eps = 0.016;
    [
        unit(add(p, scale(e, eps))),
        unit(add(p, scale(e, -eps))),
        unit(add(p, scale(n, eps))),
        unit(add(p, scale(n, -eps))),
    ]
}

fn is_craton_point(seed: u64, plate_id: usize, p: V, plate: &Plate) -> bool {
    // Plate 6 begins purely oceanic (Pacific analog) so land stays ~30-35% across 6 cratons.
    if plate_id >= 6 {
        return false;
    }
    let d = dot(p, plate.center);
    // Deterministic azimuthal roughness in plate-local frame so continents are irregular cratons.
    let ref_v = if libm::fabs(plate.center[2]) < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let tx = unit(cross(ref_v, plate.center));
    let ty = unit(cross(plate.center, tx));
    let phi = libm::atan2(dot(p, ty), dot(p, tx));
    let p2 = random(seed, plate_id as u64, 11) * TAU;
    let p3 = random(seed, plate_id as u64, 12) * TAU;
    let mod_cos = 0.028 * libm::cos(2.0 * phi + p2) + 0.018 * libm::cos(3.0 * phi + p3);
    d >= plate.shelf_cos + mod_cos
}

fn compact_strata(strata: &mut VecDeque<StratumLayer>) {
    while strata.len() > STRATA_CAP {
        // Prefer merging the oldest adjacent pair of non-fossil, non-marker layers.
        let mut merge_idx = None;
        for i in 0..strata.len().saturating_sub(1) {
            let a = &strata[i];
            let b = &strata[i + 1];
            let a_special = a.fossil.is_some() || a.ir_umol > 0 || (a.flags & MARKER_FLAGS) != 0;
            let b_special = b.fossil.is_some() || b.ir_umol > 0 || (b.flags & MARKER_FLAGS) != 0;
            if !a_special && !b_special {
                merge_idx = Some(i);
                break;
            }
        }
        // Fallback: merge oldest adjacent non-fossil pair if markers fill the column.
        if merge_idx.is_none() {
            for i in 0..strata.len().saturating_sub(1) {
                if strata[i].fossil.is_none() && strata[i + 1].fossil.is_none() {
                    merge_idx = Some(i);
                    break;
                }
            }
        }
        let idx = merge_idx.unwrap_or(0);
        let first = strata.remove(idx).unwrap();
        let second = &mut strata[idx];
        let t1 = i64::from(first.thickness_mm).max(1);
        let t2 = i64::from(second.thickness_mm).max(1);
        let d13 = (i64::from(first.delta13c_x10) * t1 + i64::from(second.delta13c_x10) * t2)
            / (t1 + t2);
        second.age_kyr = second.age_kyr.max(first.age_kyr);
        second.deposited_tick = second.deposited_tick.min(first.deposited_tick);
        second.thickness_mm = first.thickness_mm.saturating_add(second.thickness_mm);
        second.delta13c_x10 = d13.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        second.ir_umol = second.ir_umol.saturating_add(first.ir_umol);
        second.flags |= first.flags;
        if second.fossil.is_none() {
            second.fossil = first.fossil;
        }
    }
}

pub fn push_stratum(strata: &mut VecDeque<StratumLayer>, layer: StratumLayer) {
    // Coalesce identical top non-marker, non-fossil lithology if recent and thin to keep columns crisp.
    if let Some(top) = strata.back_mut() {
        let same_plain = top.lithology == layer.lithology
            && top.fossil.is_none()
            && layer.fossil.is_none()
            && top.ir_umol == 0
            && layer.ir_umol == 0
            && (top.flags & MARKER_FLAGS) == 0
            && (layer.flags & MARKER_FLAGS) == 0
            && top.thickness_mm.saturating_add(layer.thickness_mm) <= 5000
            && top.age_kyr.abs_diff(layer.age_kyr) <= 10_000;
        if same_plain {
            let t1 = i64::from(top.thickness_mm).max(1);
            let t2 = i64::from(layer.thickness_mm).max(1);
            let d13 = (i64::from(top.delta13c_x10) * t1 + i64::from(layer.delta13c_x10) * t2)
                / (t1 + t2);
            top.thickness_mm = top.thickness_mm.saturating_add(layer.thickness_mm);
            top.delta13c_x10 = d13.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            top.deposited_tick = layer.deposited_tick;
            return;
        }
    }
    strata.push_back(layer);
    compact_strata(strata);
}

fn default_one() -> f64 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Crust {
    pub seed: u64,
    pub plates: [Plate; PLATES],
    pub particles: Vec<CrustParticle>,
    pub next_particle_id: u64,
    pub hotspot_pos: [V; HOTSPOTS],
    pub bed_um: Vec<i32>,
    pub age_kyr: Vec<u32>,
    pub owner: Vec<u8>,
    pub continental: Vec<bool>,
    pub vent: Vec<bool>,
    pub vent_temp_k: Vec<f64>,
    pub convergent: Vec<bool>,
    pub spreading: Vec<bool>,
    pub orogeny_m: Vec<f64>,
    pub arc_uplift_m: Vec<f64>,
    pub glacial_load_m: Vec<f64>,
    pub lava_flux: Vec<f64>,
    pub lava_temp_k: Vec<f64>,
    pub rain_gain: Vec<f64>,
    pub ocean_current_uv: Vec<[f64; 2]>,
    pub subducted_organic_count: u64,
    pub wilson_dispersing: bool,
    pub mantle_insulation: f64,
    #[serde(default = "default_one")]
    pub vent_flux_scale: f64,
    #[serde(skip)]
    hotspot_heat_cache: Vec<f64>,
}

fn plate_kinematics_at(plates: &[Plate; PLATES], p: V) -> (usize, usize, f64, f64) {
    let mut best0 = (f64::NEG_INFINITY, 0usize);
    let mut best1 = (f64::NEG_INFINITY, 0usize);
    for (id, pl) in plates.iter().enumerate() {
        let d = dot(p, pl.center);
        if d > best0.0 {
            best1 = best0;
            best0 = (d, id);
        } else if d > best1.0 {
            best1 = (d, id);
        }
    }
    let theta0 = libm::acos(best0.0.clamp(-1.0, 1.0));
    let theta1 = libm::acos(best1.0.clamp(-1.0, 1.0));
    let delta = (theta1 - theta0).max(0.0);

    let k0 = best0.1;
    let k1 = best1.1;
    let diff_c = sub(plates[k1].center, plates[k0].center);
    let tan_c = sub(diff_c, scale(p, dot(diff_c, p)));
    let n2 = dot(tan_c, tan_c);
    let vr = if n2 > 1e-18 {
        let n01 = scale(tan_c, 1.0 / libm::sqrt(n2));
        let v0 = scale(cross(plates[k0].axis, p), plates[k0].radians_per_year);
        let v1 = scale(cross(plates[k1].axis, p), plates[k1].radians_per_year);
        dot(sub(v1, v0), n01)
    } else {
        0.0
    };
    (k0, k1, delta, vr)
}

fn compute_cell_margins(plates: &[Plate; PLATES]) -> (Vec<u8>, Vec<bool>, Vec<bool>, Vec<f64>, Vec<f64>) {
    let m = mesh();
    let mut owner = Vec::with_capacity(CELLS);
    let mut spreading = Vec::with_capacity(CELLS);
    let mut convergent = Vec::with_capacity(CELLS);
    let mut delta_out = Vec::with_capacity(CELLS);
    let mut vr_out = Vec::with_capacity(CELLS);

    for i in 0..CELLS {
        let (k0, _k1, delta, vr) = plate_kinematics_at(plates, m.pos[i]);
        owner.push(k0 as u8);
        spreading.push(delta < 0.088 && vr > 4.5e-5);
        convergent.push(delta < 0.115 && vr < -4.5e-5);
        delta_out.push(delta);
        vr_out.push(vr);
    }
    (owner, spreading, convergent, delta_out, vr_out)
}

fn ridge_geodesic_distances(spreading: &[bool]) -> Vec<f64> {
    let m = mesh();
    let mut dist_rad = vec![f64::INFINITY; CELLS];
    let mut queue = VecDeque::new();
    for (i, &is_ridge) in spreading.iter().enumerate() {
        if is_ridge {
            dist_rad[i] = 0.0;
            queue.push_back(i);
        }
    }
    if queue.is_empty() {
        dist_rad.fill(0.5);
        return dist_rad;
    }
    while let Some(i) = queue.pop_front() {
        let pi = m.pos[i];
        for &j in &m.neighbors[i] {
            let step = libm::acos(dot(pi, m.pos[j]).clamp(-1.0, 1.0));
            let cand = dist_rad[i] + step;
            if cand + 1e-12 < dist_rad[j] {
                dist_rad[j] = cand;
                queue.push_back(j);
            }
        }
    }
    dist_rad
}

impl Crust {
    fn ensure_hotspot_heat(&mut self) {
        if self.hotspot_heat_cache.len() == CELLS {
            return;
        }
        let m = mesh();
        self.hotspot_heat_cache.clear();
        self.hotspot_heat_cache.reserve(CELLS);
        for i in 0..CELLS {
            let p = m.pos[i];
            let mut h_sum = 0.0;
            for &hp in &self.hotspot_pos {
                let ang = libm::acos(dot(p, hp).clamp(-1.0, 1.0));
                h_sum += libm::exp(-(ang / 0.055) * (ang / 0.055));
            }
            self.hotspot_heat_cache.push(h_sum);
        }
    }

    pub fn initial(seed: u64) -> Self {
        let m = mesh();
        let plates = initial_plates(seed);
        let hotspot_pos: [V; HOTSPOTS] = std::array::from_fn(|h| {
            let z = 1.6 * random(seed, h as u64, 30) - 0.8;
            let lon = random(seed, h as u64, 31) * TAU;
            let r = libm::sqrt((1.0 - z * z).max(0.0));
            [r * libm::cos(lon), r * libm::sin(lon), z]
        });

        let (owner, spreading, convergent, delta, vr) = compute_cell_margins(&plates);
        let ridge_dist = ridge_geodesic_distances(&spreading);

        // Initial steady-state convergent belt indicator (convergent + immediate overriding arc cells).
        let mut init_arc: Vec<f64> = vec![0.0; CELLS];
        for i in 0..CELLS {
            if convergent[i] {
                let strength = (-vr[i] / 5.0e-4).clamp(0.7, 1.5)
                    * libm::exp(-(delta[i] / 0.085) * (delta[i] / 0.085));
                init_arc[i] = init_arc[i].max(16.5 * strength);
                for &nbr in &m.neighbors[i] {
                    init_arc[nbr] = init_arc[nbr].max(10.5 * strength);
                }
            }
        }

        let mut particles = Vec::with_capacity(CELLS * 4);
        let mut next_id = 1u64;
        for i in 0..CELLS {
            let p_cell = m.pos[i];
            let offsets = particle_tangent_offsets(p_cell);
            let d_ridge = ridge_dist[i];
            let base_age_kyr = ((d_ridge / 2.2e-5) as u32).clamp(0, 175_000);

            for (slot, pos) in offsets.into_iter().enumerate() {
                let (pk, _, _, _) = plate_kinematics_at(&plates, pos);
                let cont = is_craton_point(seed, pk, pos, &plates[pk]);
                let jitter_kyr = ((draw(seed, 0, next_id, 44) % 900) as u32).min(899);
                let age_kyr = if cont {
                    850_000 + ((draw(seed, 0, next_id, 45) % 900_000) as u32)
                } else if spreading[i] {
                    jitter_kyr / 2
                } else {
                    base_age_kyr.saturating_add(jitter_kyr).min(180_000)
                };
                let orog = if cont {
                    (init_arc[i] * 0.65).clamp(0.0, 15.0)
                } else {
                    0.0
                };
                let thick = if cont {
                    (49.0 + 4.4 * orog).clamp(49.0, 128.0)
                } else {
                    7.0
                };
                let sed = if cont { 0.4 } else { 0.1 + 0.3 * (age_kyr as f64 / 180_000.0) };
                let mut strata = VecDeque::with_capacity(4);
                strata.push_back(StratumLayer {
                    age_kyr,
                    deposited_tick: 0,
                    thickness_mm: if cont { 2000 } else { 1500 },
                    lithology: if cont {
                        Lithology::Sandstone
                    } else {
                        Lithology::Basalt
                    },
                    delta13c_x10: if cont { -40 } else { 0 },
                    ir_umol: 0,
                    flags: 0,
                    fossil: None,
                });
                if !cont && age_kyr > 10_000 {
                    strata.push_back(StratumLayer {
                        age_kyr: age_kyr / 2,
                        deposited_tick: 0,
                        thickness_mm: ((age_kyr / 500).clamp(50, 800)) as u16,
                        lithology: Lithology::PelagicOoze,
                        delta13c_x10: -120,
                        ir_umol: 0,
                        flags: 0,
                        fossil: None,
                    });
                }
                particles.push(CrustParticle {
                    id: next_id,
                    pos,
                    cell: i as u16,
                    plate: pk as u8,
                    kind: if cont {
                        CrustKind::Continental
                    } else {
                        CrustKind::Oceanic
                    },
                    age_kyr,
                    crust_thickness_m: thick,
                    orogeny_m: orog,
                    sediment_m: sed,
                    strata,
                });
                let _ = slot;
                next_id += 1;
            }
        }

        let mut crust = Self {
            seed,
            plates,
            particles,
            next_particle_id: next_id,
            hotspot_pos,
            bed_um: vec![0; CELLS],
            age_kyr: vec![0; CELLS],
            owner,
            continental: vec![false; CELLS],
            vent: vec![false; CELLS],
            vent_temp_k: vec![288.0; CELLS],
            convergent,
            spreading,
            orogeny_m: vec![0.0; CELLS],
            arc_uplift_m: init_arc,
            glacial_load_m: vec![0.0; CELLS],
            lava_flux: vec![0.0; CELLS],
            lava_temp_k: vec![288.0; CELLS],
            rain_gain: vec![1.0; CELLS],
            ocean_current_uv: vec![[0.0; 2]; CELLS],
            subducted_organic_count: 0,
            wilson_dispersing: false,
            mantle_insulation: 0.0,
            vent_flux_scale: 1.0,
            hotspot_heat_cache: Vec::new(),
        };
        crust.rebuild_cell_fields(0, &vec![0.0; CELLS], &vec![0.5; CELLS], 0.0, false, true);
        crust
    }

    pub fn advance(&self, accel: u32) -> Self {
        let zero_ice = vec![0.0; CELLS];
        let default_runoff = vec![0.6; CELLS];
        self.advance_with_forcing_mode(accel, 0, &zero_ice, &default_runoff, 0.0, true)
    }

    pub fn advance_with_forcing(
        &self,
        accel: u32,
        sea_um: i64,
        ice_m: &[f64],
        runoff_m_yr: &[f64],
        root_index: f64,
    ) -> Self {
        self.advance_with_forcing_mode(accel, sea_um, ice_m, runoff_m_yr, root_index, true)
    }

    pub fn advance_with_forcing_mode(
        &self,
        accel: u32,
        sea_um: i64,
        ice_m: &[f64],
        runoff_m_yr: &[f64],
        root_index: f64,
        parallel: bool,
    ) -> Self {
        let m = mesh();
        let mut next = self.clone();
        let dt_model_yr = f64::from(accel) / 20_000.0;
        let dt_kyr = accel / 1000;

        // 1. Evolve Euler poles smoothly under geodynamic Wilson-cycle torques (slab pull vs
        // supercontinent thermal blanketing) BEFORE applying this step's rigid Euler rotation.
        next.evolve_geodynamics(dt_model_yr);

        // 2. Rotate plate centers rigidly around each plate's axis.
        for plate in &mut next.plates {
            plate.center = unit(rotate(
                plate.center,
                plate.axis,
                plate.radians_per_year * dt_model_yr,
            ));
        }

        // 3. Rigidly rotate all particles in deterministic fixed chunks (1/4/16-thread bit-exact).
        let plates_snap = next.plates;
        let rotate_chunk = |chunk: &mut [CrustParticle]| {
            for p in chunk {
                let pl = &plates_snap[usize::from(p.plate)];
                p.pos = unit(rotate(p.pos, pl.axis, pl.radians_per_year * dt_model_yr));
                p.age_kyr = p.age_kyr.saturating_add(dt_kyr);
                p.cell = nearest_cell_from(p.pos, usize::from(p.cell)) as u16;
            }
        };
        if parallel {
            next.particles.par_chunks_mut(256).for_each(rotate_chunk);
        } else {
            next.particles.chunks_mut(256).for_each(rotate_chunk);
        }

        // 4. Recompute current cell boundaries.
        let (owner, spreading, convergent, delta, vr) = compute_cell_margins(&next.plates);
        next.owner = owner;
        next.spreading = spreading;
        next.convergent = convergent;

        // Update island-arc volcanic root at convergent margins.
        let arc_decay = libm::exp(-dt_model_yr / 450.0);
        for i in 0..CELLS {
            next.arc_uplift_m[i] *= arc_decay;
            if next.convergent[i] {
                let rate = (-vr[i] / 5.0e-4).clamp(0.5, 1.8)
                    * libm::exp(-(delta[i] / 0.085) * (delta[i] / 0.085));
                next.arc_uplift_m[i] =
                    (next.arc_uplift_m[i] + 0.045 * dt_model_yr * 20.0 * rate).min(18.5);
                for &nbr in &m.neighbors[i] {
                    next.arc_uplift_m[nbr] =
                        (next.arc_uplift_m[nbr] + 0.020 * dt_model_yr * 20.0 * rate).min(13.0);
                }
            }
        }

        // 5. Subduct oceanic slabs at convergent boundaries (NEVER reset age at convergent margins!)
        // and thicken colliding/overriding continental crust.
        let mut cell_cont_plate_mask = [0u8; CELLS];
        let mut cell_plates_mask = [0u8; CELLS];
        for p in &next.particles {
            let c = usize::from(p.cell);
            if p.kind == CrustKind::Continental {
                cell_cont_plate_mask[c] |= 1u8 << (p.plate & 7);
            }
            cell_plates_mask[c] |= 1u8 << (p.plate & 7);
        }

        let mut kept = Vec::with_capacity(next.particles.len() + 256);
        for mut p in next.particles.drain(..) {
            let c = usize::from(p.cell);
            let (k0, _k1, _dp, vr_p) = plate_kinematics_at(&next.plates, p.pos);
            let multi_plate_collision = cell_plates_mask[c].count_ones() > 1;

            if p.kind == CrustKind::Oceanic {
                let crossed_convergent = usize::from(p.plate) != k0 && vr_p <= 0.0;
                let overridden_by_cont = cell_cont_plate_mask[c] != 0
                    && (cell_cont_plate_mask[c] & (1u8 << (p.plate & 7))) == 0;
                let abyssal_founder = p.age_kyr >= 185_000;
                if crossed_convergent || overridden_by_cont || abyssal_founder {
                    for s in &p.strata {
                        if s.lithology == Lithology::PelagicOoze || s.fossil.is_some() {
                            next.subducted_organic_count += 1;
                        }
                    }
                    continue;
                }
                if usize::from(p.plate) != k0 && vr_p > 0.0 {
                    p.plate = k0 as u8;
                }
                kept.push(p);
            } else {
                // Buoyant continental crust never subducts; thickens at convergent sutures & arcs.
                let near_conv = next.convergent[c]
                    || m.neighbors[c].iter().any(|&nbr| next.convergent[nbr]);
                if near_conv || (multi_plate_collision && vr_p < 0.0) {
                    let conv_drive = if vr_p < 0.0 {
                        (-vr_p / 4.0e-4).clamp(0.4, 2.2)
                    } else {
                        0.65
                    };
                    let dh = conv_drive * dt_model_yr * 0.065;
                    p.orogeny_m = (p.orogeny_m + dh).min(17.5);
                    p.crust_thickness_m = (49.0 + 4.4 * p.orogeny_m).clamp(49.0, 128.0);
                }
                kept.push(p);
            }
        }
        next.particles = kept;

        // 6. Index surviving particles per cell and spawn NEW age=0 oceanic basalt ONLY at divergent rifts.
        let mut cell_counts = [0usize; CELLS];
        let mut cell_ocean_counts = [0usize; CELLS];
        let mut cell_min_age = [u32::MAX; CELLS];
        for p in &next.particles {
            let c = usize::from(p.cell);
            cell_counts[c] += 1;
            if p.kind == CrustKind::Oceanic {
                cell_ocean_counts[c] += 1;
                cell_min_age[c] = cell_min_age[c].min(p.age_kyr);
            }
        }

        for i in 0..CELLS {
            if next.spreading[i] {
                let need_fresh = cell_ocean_counts[i] < 4 || cell_min_age[i] >= 2_500;
                if need_fresh {
                    let to_spawn = if cell_ocean_counts[i] < 4 {
                        4 - cell_ocean_counts[i]
                    } else {
                        1
                    };
                    let offsets = particle_tangent_offsets(m.pos[i]);
                    for s in 0..to_spawn {
                        let pos = offsets[(next.next_particle_id as usize + s) & 3];
                        let mut strata = VecDeque::with_capacity(4);
                        strata.push_back(StratumLayer {
                            age_kyr: 0,
                            deposited_tick: 0,
                            thickness_mm: 1500,
                            lithology: Lithology::Basalt,
                            delta13c_x10: 0,
                            ir_umol: 0,
                            flags: 0,
                            fossil: None,
                        });
                        next.particles.push(CrustParticle {
                            id: next.next_particle_id,
                            pos,
                            cell: i as u16,
                            plate: next.owner[i],
                            kind: CrustKind::Oceanic,
                            age_kyr: 0,
                            crust_thickness_m: 7.0,
                            orogeny_m: 0.0,
                            sediment_m: 0.02,
                            strata,
                        });
                        next.next_particle_id += 1;
                        cell_counts[i] += 1;
                        cell_ocean_counts[i] += 1;
                    }
                }
            } else if cell_counts[i] == 0 {
                // Empty wake behind diverging plates: interpolate age from neighbors (never fake 0 on non-rift!).
                let mut sum_age = 0u64;
                let mut cnt = 0u64;
                for &nbr in &m.neighbors[i] {
                    if cell_min_age[nbr] < u32::MAX {
                        sum_age += u64::from(cell_min_age[nbr]);
                        cnt += 1;
                    }
                }
                let age_kyr = if cnt > 0 {
                    (sum_age / cnt) as u32
                } else {
                    10_000
                };
                let offsets = particle_tangent_offsets(m.pos[i]);
                for pos in offsets {
                    let mut strata = VecDeque::with_capacity(2);
                    strata.push_back(StratumLayer {
                        age_kyr,
                        deposited_tick: 0,
                        thickness_mm: 1400,
                        lithology: Lithology::Basalt,
                        delta13c_x10: 0,
                        ir_umol: 0,
                        flags: 0,
                        fossil: None,
                    });
                    next.particles.push(CrustParticle {
                        id: next.next_particle_id,
                        pos,
                        cell: i as u16,
                        plate: next.owner[i],
                        kind: CrustKind::Oceanic,
                        age_kyr,
                        crust_thickness_m: 7.0,
                        orogeny_m: 0.0,
                        sediment_m: 0.05,
                        strata,
                    });
                    next.next_particle_id += 1;
                }
            }
        }

        // Keep per-cell oceanic density bounded (<= 6 oceanic particles/cell) and total <= CRUST_CAP.
        next.cap_particle_density();

        // Maintain deterministic ID ordering across particles.
        next.particles.sort_unstable_by_key(|p| p.id);

        // 7. Recompute Airy + glacial isostasy, then route rivers & erode via stream power.
        if dt_model_yr > 0.0 {
            next.rebuild_bed_um_for_erosion(ice_m);
            next.apply_stream_power_erosion(dt_model_yr, sea_um, runoff_m_yr, root_index);
            next.rebuild_cell_fields_with_margins(
                sea_um,
                ice_m,
                false,
                true,
                Some((&delta, &vr)),
            );
        } else {
            next.rebuild_cell_fields_with_margins(
                sea_um,
                ice_m,
                false,
                true,
                Some((&delta, &vr)),
            );
        }
        next
    }

    fn evolve_geodynamics(&mut self, dt_model_yr: f64) {
        if dt_model_yr <= 0.0 {
            return;
        }
        let m = mesh();
        // Estimate supercontinent assembly and continental centers of mass per plate.
        let mut plate_cont_vec = [[0.0; 3]; PLATES];
        let mut plate_cont_cnt = [0usize; PLATES];
        let mut total_cont = 0usize;
        let mut global_cont_com = [0.0; 3];

        for p in &self.particles {
            if p.kind == CrustKind::Continental {
                let k = usize::from(p.plate);
                plate_cont_vec[k] = add(plate_cont_vec[k], p.pos);
                plate_cont_cnt[k] += 1;
                global_cont_com = add(global_cont_com, p.pos);
                total_cont += 1;
            }
        }
        // Compute supercontinent clustering via mean pairwise alignment of continental centers.
        let mut active_centers = Vec::with_capacity(PLATES);
        for k in 0..PLATES {
            if plate_cont_cnt[k] > 0 {
                let n2 = dot(plate_cont_vec[k], plate_cont_vec[k]);
                if n2 > 1e-12 {
                    active_centers.push((k, scale(plate_cont_vec[k], 1.0 / libm::sqrt(n2))));
                }
            }
        }
        let mut pair_cos = 0.0;
        let mut pairs = 0usize;
        for a in 0..active_centers.len() {
            for b in (a + 1)..active_centers.len() {
                pair_cos += dot(active_centers[a].1, active_centers[b].1);
                pairs += 1;
            }
        }
        let cluster_index = if pairs > 0 {
            pair_cos / pairs as f64
        } else {
            0.0
        };
        let com_dir = if total_cont > 0 && dot(global_cont_com, global_cont_com) > 1e-12 {
            unit(global_cont_com)
        } else {
            [1.0, 0.0, 0.0]
        };

        // Mantle thermal-blanketing hysteresis (genuine Wilson cycle):
        // Assembled supercontinent insulates underlying mantle until plume rifting initiates;
        // once dispersed across hemispheres, oceanic slab pull re-initiates convergence.
        if cluster_index > 0.34 {
            self.mantle_insulation = (self.mantle_insulation + dt_model_yr / 850.0).min(1.0);
        } else if cluster_index < 0.05 {
            self.mantle_insulation = (self.mantle_insulation - dt_model_yr / 850.0).max(0.0);
        }
        if !self.wilson_dispersing && self.mantle_insulation >= 0.85 {
            self.wilson_dispersing = true;
        } else if self.wilson_dispersing && cluster_index <= -0.06 && self.mantle_insulation <= 0.15 {
            self.wilson_dispersing = false;
        }

        let phase_angle = (self.particles.len() as f64 * 0.0001)
            + (self.subducted_organic_count as f64 * 0.00001);
        let sign = if self.wilson_dispersing { -1.0 } else { 1.0 };
        let relax = (dt_model_yr / 900.0).clamp(0.0, 0.16);

        for k in 0..PLATES {
            let pl = &mut self.plates[k];
            let target_axis = if plate_cont_cnt[k] > 0 {
                let craton = unit(plate_cont_vec[k]);
                // Cross(craton, com_dir) pulls craton toward supercontinent COM when sign > 0,
                // and pushes radially away when sign < 0. Damp direct collapse if already close.
                let align = dot(craton, com_dir);
                let radial_gain = if sign > 0.0 && align > 0.86 { 0.15 } else { 1.0 };
                let t_raw = scale(cross(craton, com_dir), sign * radial_gain);
                let shear = scale(
                    m.pos[(k * 317 + 19) % CELLS],
                    0.30 * libm::cos(k as f64 * 1.7 + phase_angle),
                );
                let comb = add(t_raw, shear);
                if dot(comb, comb) > 1e-12 {
                    orthogonal_axis(pl.center, unit(comb))
                } else {
                    pl.axis
                }
            } else {
                orthogonal_axis(pl.center, pl.axis)
            };
            let blended = add(scale(pl.axis, 1.0 - relax), scale(target_axis, relax));
            if dot(blended, blended) > 1e-12 {
                pl.axis = orthogonal_axis(pl.center, unit(blended));
            }
        }
    }

    fn cap_particle_density(&mut self) {
        let mut ocean_cnt = [0u16; CELLS];
        let mut has_cell_overflow = false;
        for p in &self.particles {
            if p.kind == CrustKind::Oceanic {
                let c = usize::from(p.cell);
                let next_c = ocean_cnt[c].saturating_add(1);
                ocean_cnt[c] = next_c;
                if next_c > 6 {
                    has_cell_overflow = true;
                }
            }
        }
        if !has_cell_overflow && self.particles.len() <= CRUST_CAP {
            return;
        }

        let mut keep = vec![true; self.particles.len()];
        let mut total_kept = self.particles.len();

        if has_cell_overflow {
            let mut offsets = [0u32; CELLS + 1];
            for c in 0..CELLS {
                let n = if ocean_cnt[c] > 6 {
                    u32::from(ocean_cnt[c])
                } else {
                    0
                };
                offsets[c + 1] = offsets[c] + n;
            }
            let mut cursor = offsets;
            let mut flat = vec![0usize; offsets[CELLS] as usize];
            for (idx, p) in self.particles.iter().enumerate() {
                if p.kind == CrustKind::Oceanic {
                    let c = usize::from(p.cell);
                    if ocean_cnt[c] > 6 {
                        let pos = cursor[c] as usize;
                        flat[pos] = idx;
                        cursor[c] += 1;
                    }
                }
            }

            for c in 0..CELLS {
                if ocean_cnt[c] > 6 {
                    let start = offsets[c] as usize;
                    let end = offsets[c + 1] as usize;
                    let oceanic = &mut flat[start..end];
                    // Keep youngest oceanic particles first (preserving active ridge ages) and drop older duplicates.
                    oceanic.sort_unstable_by_key(|&ix| {
                        (self.particles[ix].age_kyr, self.particles[ix].id)
                    });
                    for &drop_ix in &oceanic[6..] {
                        if self.particles[drop_ix].strata.iter().all(|s| s.fossil.is_none()) {
                            keep[drop_ix] = false;
                            total_kept -= 1;
                        }
                    }
                }
            }
        }

        if total_kept > CRUST_CAP {
            for (ix, p) in self.particles.iter().enumerate() {
                if total_kept <= CRUST_CAP {
                    break;
                }
                if keep[ix] && p.kind == CrustKind::Oceanic && p.strata.iter().all(|s| s.fossil.is_none()) {
                    keep[ix] = false;
                    total_kept -= 1;
                }
            }
        }

        if total_kept < self.particles.len() {
            let mut write = 0usize;
            for read in 0..self.particles.len() {
                if keep[read] {
                    if write != read {
                        self.particles.swap(write, read);
                    }
                    write += 1;
                }
            }
            self.particles.truncate(write);
        }
    }

    fn rebuild_bed_um_for_erosion(&mut self, ice_m: &[f64]) {
        self.ensure_hotspot_heat();
        let geom = mesh_geom();
        let relax = 0.65;
        for i in 0..CELLS {
            let target = ice_m.get(i).copied().unwrap_or(0.0).max(0.0);
            self.glacial_load_m[i] += (target - self.glacial_load_m[i]) * relax;
        }

        let mut cont_cnt = [0usize; CELLS];
        let mut ocean_cnt = [0usize; CELLS];
        let mut sum_cont_hc = [0.0; CELLS];
        let mut sum_cont_orog = [0.0; CELLS];
        let mut sum_cont_sed = [0.0; CELLS];
        let mut sum_ocean_age = [0u64; CELLS];
        let mut sum_ocean_sed = [0.0; CELLS];

        for p in &self.particles {
            let c = usize::from(p.cell);
            match p.kind {
                CrustKind::Continental => {
                    cont_cnt[c] += 1;
                    sum_cont_hc[c] += p.crust_thickness_m;
                    sum_cont_orog[c] += p.orogeny_m;
                    sum_cont_sed[c] += p.sediment_m;
                }
                CrustKind::Oceanic => {
                    ocean_cnt[c] += 1;
                    sum_ocean_age[c] += u64::from(p.age_kyr);
                    sum_ocean_sed[c] += p.sediment_m;
                }
            }
        }

        for i in 0..CELLS {
            let rough = geom.roughness[i];
            let is_cont = cont_cnt[i] > 0 && cont_cnt[i] >= ocean_cnt[i];
            let mut z_m = if is_cont {
                let n = cont_cnt[i] as f64;
                let hc = sum_cont_hc[i] / n;
                let orog = sum_cont_orog[i] / n;
                let sed = sum_cont_sed[i] / n;
                let z_airy = -4.5 + (550.0 / 3300.0) * (hc - 7.0) + 0.35 * orog + sed;
                z_airy + 0.65 * rough
            } else {
                let age = if ocean_cnt[i] > 0 {
                    (sum_ocean_age[i] / ocean_cnt[i] as u64) as u32
                } else {
                    0
                };
                let sed = if ocean_cnt[i] > 0 {
                    sum_ocean_sed[i] / ocean_cnt[i] as f64
                } else {
                    0.0
                };
                let age_myr = f64::from(age) / 1000.0;
                -4.5 - 0.66 * libm::sqrt(age_myr).min(13.5)
                    + self.arc_uplift_m[i]
                    + 2.8 * self.hotspot_heat_cache[i]
                    + sed
                    + 0.35 * rough
            };
            z_m -= (1000.0 / 3300.0) * self.glacial_load_m[i];
            self.bed_um[i] = libm::round(z_m * 1e6) as i32;
        }
    }

    fn apply_stream_power_erosion(
        &mut self,
        dt_model_yr: f64,
        sea_um: i64,
        runoff_m_yr: &[f64],
        root_index: f64,
    ) {
        let m = mesh();
        let geom = mesh_geom();
        let drainage = Drainage::route(&self.bed_um, sea_um);
        let mut area_m2: Vec<f64> = geom.area_m2.clone();
        for &ix in drainage.order.iter().rev() {
            let i = usize::from(ix);
            let j = usize::from(drainage.parent[i]);
            if i != j {
                area_m2[j] += area_m2[i];
            }
        }

        let dt_myr = dt_model_yr * 0.02;
        let k_sp = 0.014 / (1.0 + 0.35 * root_index.clamp(0.0, 1.0));
        let mut erode_m = vec![0.0; CELLS];
        let mut deposit_m = vec![0.0; CELLS];

        for i in 0..CELLS {
            if i64::from(self.bed_um[i]) <= sea_um {
                continue;
            }
            let j = usize::from(drainage.parent[i]);
            if i == j {
                continue;
            }
            let dz = f64::from(self.bed_um[i] - self.bed_um[j]) * 1e-6;
            if dz <= 0.0 {
                continue;
            }
            let diff = sub(m.pos[i], m.pos[j]);
            let d_m = RADIUS * 2.0 * libm::asin((libm::sqrt(dot(diff, diff)) * 0.5).clamp(0.0, 1.0));
            let slope = dz / d_m.max(0.5);
            let q_factor = (0.4 + runoff_m_yr.get(i).copied().unwrap_or(0.6)).clamp(0.2, 2.5);
            let e = (k_sp * q_factor * libm::sqrt(area_m2[i]) * slope * dt_myr)
                .min(0.40 * dz);
            if e > 0.0 {
                erode_m[i] += e;
                deposit_m[j] += 0.25 * e;
            }
        }

        // Apply erosion/deposition back onto particles in cell i.
        for p in &mut self.particles {
            let c = usize::from(p.cell);
            let er = erode_m[c];
            if er > 0.0 {
                if p.kind == CrustKind::Continental {
                    let take_sed = er.min(p.sediment_m);
                    p.sediment_m -= take_sed;
                    let rem = er - take_sed;
                    if rem > 0.0 {
                        p.orogeny_m = (p.orogeny_m - rem * 1.15).max(0.0);
                        p.crust_thickness_m = (49.0 + 4.4 * p.orogeny_m).clamp(49.0, 128.0);
                    }
                }
            }
            let dep = deposit_m[c];
            if dep > 0.002 {
                let add_sed = dep.min((2.5 - p.sediment_m).max(0.0));
                if add_sed > 0.002 {
                    p.sediment_m += add_sed;
                    push_stratum(
                        &mut p.strata,
                        StratumLayer {
                            age_kyr: 0,
                            deposited_tick: 0,
                            thickness_mm: ((add_sed * 1000.0).round() as u16).clamp(1, 3000),
                            lithology: Lithology::Sandstone,
                            delta13c_x10: -30,
                            ir_umol: 0,
                            flags: 0,
                            fossil: None,
                        },
                    );
                }
            }
        }
    }

    pub fn rebuild_cell_fields(
        &mut self,
        sea_um: i64,
        ice_m: &[f64],
        _runoff_m_yr: &[f64],
        _root_index: f64,
        update_glacier: bool,
        solve_gyres: bool,
    ) {
        self.rebuild_cell_fields_with_margins(sea_um, ice_m, update_glacier, solve_gyres, None);
    }

    fn rebuild_cell_fields_with_margins(
        &mut self,
        sea_um: i64,
        ice_m: &[f64],
        update_glacier: bool,
        solve_gyres: bool,
        precomputed_margins: Option<(&[f64], &[f64])>,
    ) {
        self.ensure_hotspot_heat();
        let m = mesh();
        let geom = mesh_geom();
        if update_glacier {
            let relax = 0.65;
            for i in 0..CELLS {
                let target = ice_m.get(i).copied().unwrap_or(0.0).max(0.0);
                self.glacial_load_m[i] += (target - self.glacial_load_m[i]) * relax;
            }
        }

        let mut cont_cnt = [0usize; CELLS];
        let mut ocean_cnt = [0usize; CELLS];
        let mut sum_cont_hc = [0.0; CELLS];
        let mut sum_cont_orog = [0.0; CELLS];
        let mut sum_cont_sed = [0.0; CELLS];
        let mut sum_cont_age = [0u64; CELLS];
        let mut sum_ocean_age = [0u64; CELLS];
        let mut sum_ocean_sed = [0.0; CELLS];

        for p in &self.particles {
            let c = usize::from(p.cell);
            match p.kind {
                CrustKind::Continental => {
                    cont_cnt[c] += 1;
                    sum_cont_hc[c] += p.crust_thickness_m;
                    sum_cont_orog[c] += p.orogeny_m;
                    sum_cont_sed[c] += p.sediment_m;
                    sum_cont_age[c] += u64::from(p.age_kyr);
                }
                CrustKind::Oceanic => {
                    ocean_cnt[c] += 1;
                    sum_ocean_age[c] += u64::from(p.age_kyr);
                    sum_ocean_sed[c] += p.sediment_m;
                }
            }
        }

        let computed_margins;
        let (delta, vr) = if let Some(pair) = precomputed_margins {
            pair
        } else {
            computed_margins = compute_cell_margins(&self.plates);
            (computed_margins.3.as_slice(), computed_margins.4.as_slice())
        };
        let mut ridge_heat = [0.0; CELLS];
        for i in 0..CELLS {
            if self.spreading[i] {
                let perm = 0.55 + 0.90 * random(self.seed, i as u64, 91);
                let rate = (vr[i] / 4.0e-4).clamp(0.4, 2.0);
                ridge_heat[i] = rate * perm * libm::exp(-(delta[i] / 0.085) * (delta[i] / 0.085));
            }
        }
        // Diffuse small fraction of active ridge heat to immediate 1-ring flank faults.
        let mut vent_heat = ridge_heat;
        for i in 0..CELLS {
            if !self.spreading[i] {
                let mut max_nbr = 0.0f64;
                for &nbr in &m.neighbors[i] {
                    max_nbr = max_nbr.max(ridge_heat[nbr]);
                }
                let flank_perm = random(self.seed, i as u64, 92);
                if max_nbr > 0.7 && flank_perm > 0.78 {
                    vent_heat[i] = max_nbr * 0.72;
                }
            }
            vent_heat[i] += 0.95 * self.hotspot_heat_cache[i];
        }

        let v_scale = self.vent_flux_scale;
        let scale_vents = v_scale != 1.0;

        for i in 0..CELLS {
            let rough = geom.roughness[i];
            let hs_heat = self.hotspot_heat_cache[i];
            let is_cont = cont_cnt[i] > 0 && cont_cnt[i] >= ocean_cnt[i];
            self.continental[i] = is_cont;

            let mut z_m = if is_cont {
                let n = cont_cnt[i] as f64;
                let hc = sum_cont_hc[i] / n;
                let orog = sum_cont_orog[i] / n;
                let sed = sum_cont_sed[i] / n;
                self.orogeny_m[i] = orog;
                self.age_kyr[i] = (sum_cont_age[i] / cont_cnt[i] as u64) as u32;
                // Airy isostasy: (rho_m - rho_c) / rho_m = 550 / 3300 = 1/6.
                let z_airy = -4.5 + (550.0 / 3300.0) * (hc - 7.0) + 0.35 * orog + sed;
                z_airy + 0.65 * rough
            } else {
                let age = if ocean_cnt[i] > 0 {
                    (sum_ocean_age[i] / ocean_cnt[i] as u64) as u32
                } else {
                    0
                };
                let sed = if ocean_cnt[i] > 0 {
                    sum_ocean_sed[i] / ocean_cnt[i] as f64
                } else {
                    0.0
                };
                self.orogeny_m[i] = self.arc_uplift_m[i];
                self.age_kyr[i] = age;
                let age_myr = f64::from(age) / 1000.0;
                // Half-space cooling subsidence + convergent island arc + hotspot seamount.
                -4.5 - 0.66 * libm::sqrt(age_myr).min(13.5)
                    + self.arc_uplift_m[i]
                    + 2.8 * hs_heat
                    + sed
                    + 0.35 * rough
            };

            // Glacial Airy depression (-rho_water / rho_mantle * water_equiv_ice_m).
            z_m -= (1000.0 / 3300.0) * self.glacial_load_m[i];
            self.bed_um[i] = libm::round(z_m * 1e6) as i32;

            // Physical hydrothermal vents: high ridge/flank/hotspot geothermal flux under ocean.
            let submerged = i64::from(self.bed_um[i]) <= sea_um && !is_cont;
            let eff_vent_heat = if scale_vents {
                vent_heat[i] * v_scale.clamp(0.0, 10.0)
            } else {
                vent_heat[i]
            };
            let active_vent = submerged && eff_vent_heat > 0.68;
            self.vent[i] = active_vent;
            self.vent_temp_k[i] = if active_vent {
                292.0 + (58.0 * (eff_vent_heat - 0.68)).min(85.0)
            } else {
                280.0
            };

            // Background rift/arc/hotspot basaltic volcanism.
            let bg_lava = if self.spreading[i] {
                0.08 * ridge_heat[i]
            } else if hs_heat > 0.6 {
                0.06 * hs_heat
            } else if self.convergent[i] {
                0.04
            } else {
                0.0
            };
            self.lava_flux[i] = bg_lava;
            self.lava_temp_k[i] = if bg_lava > 0.01 {
                1220.0 + 180.0 * (bg_lava * 5.0).min(1.0)
            } else {
                288.0
            };
        }

        // Update orographic rain gains and Stommel wind-driven ocean circulation.
        for i in 0..CELLS {
            let j = usize::from(geom.west_nbr[i]);
            let dist = geom.west_dist_m[i];
            self.rain_gain[i] =
                rain_weight(f64::from(self.bed_um[i] - self.bed_um[j]) * 1e-6 / dist);
        }
        if solve_gyres {
            self.ocean_current_uv = solve_stommel_gyres(&self.bed_um, sea_um, &self.continental);
        }
    }

    pub fn nearest(&self, p: V) -> usize {
        mesh()
            .pos
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| dot(**a, p).total_cmp(&dot(**b, p)))
            .unwrap()
            .0
    }

    pub fn representative_particle_idx(&self, cell: usize) -> Option<usize> {
        let mut best: Option<(bool, usize, u64, usize)> = None;
        for (idx, p) in self.particles.iter().enumerate() {
            if usize::from(p.cell) == cell {
                let key = (p.kind == CrustKind::Continental, p.strata.len(), u64::MAX - p.id);
                if best.map_or(true, |b| (key.0, key.1, key.2) > (b.0, b.1, b.2)) {
                    best = Some((key.0, key.1, key.2, idx));
                }
            }
        }
        best.map(|b| b.3)
    }

    /// Single-pass `O(P)` lookup table mapping every cell to its representative particle index
    /// (`u32::MAX` if no particle currently resides in that cell).
    pub fn representative_particle_table(&self) -> [u32; CELLS] {
        let mut best_idx = [u32::MAX; CELLS];
        let mut best_key = [(false, 0usize, 0u64); CELLS];
        for (idx, p) in self.particles.iter().enumerate() {
            let c = usize::from(p.cell);
            if c < CELLS {
                let key = (
                    p.kind == CrustKind::Continental,
                    p.strata.len(),
                    u64::MAX - p.id,
                );
                if best_idx[c] == u32::MAX || key > best_key[c] {
                    best_key[c] = key;
                    best_idx[c] = idx as u32;
                }
            }
        }
        best_idx
    }

    pub fn drill_core(&self, cell: usize) -> Vec<StratumLayer> {
        if cell >= CELLS {
            return Vec::new();
        }
        self.representative_particle_idx(cell)
            .map(|ix| self.particles[ix].strata.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn deposit_cell_stratum(&mut self, cell: usize, layer: StratumLayer) {
        if cell >= CELLS {
            return;
        }
        if let Some(ix) = self.representative_particle_idx(cell) {
            push_stratum(&mut self.particles[ix].strata, layer);
        }
    }

    pub fn deposit_cell_strata_batch(&mut self, updates: &[(usize, StratumLayer)]) {
        if updates.is_empty() {
            return;
        }
        let rep = self.representative_particle_table();
        for (cell, layer) in updates {
            if *cell < CELLS {
                let ix = rep[*cell];
                if ix != u32::MAX {
                    push_stratum(&mut self.particles[ix as usize].strata, layer.clone());
                }
            }
        }
    }

    pub fn deposit_ir_globally(&mut self, cell_ir: &[i32], tick: u64) {
        let rep = self.representative_particle_table();
        for (cell, &ir) in cell_ir.iter().enumerate() {
            if ir > 0 && cell < CELLS {
                let ix = rep[cell];
                if ix != u32::MAX {
                    let p = &mut self.particles[ix as usize];
                    if let Some(top) = p.strata.back_mut() {
                        if top.deposited_tick == tick || (top.flags & FLAG_EJECTA) != 0 {
                            top.ir_umol = top.ir_umol.saturating_add(ir);
                            top.flags |= FLAG_EJECTA;
                            continue;
                        }
                    }
                    push_stratum(
                        &mut p.strata,
                        StratumLayer {
                            age_kyr: 0,
                            deposited_tick: tick,
                            thickness_mm: 5,
                            lithology: Lithology::ImpactEjecta,
                            delta13c_x10: -10,
                            ir_umol: ir,
                            flags: FLAG_EJECTA,
                            fossil: None,
                        },
                    );
                }
            }
        }
    }

    pub fn deposit_fossil_at(&mut self, cell: usize, fossil: FossilSummary, delta13c_x10: i16) {
        if cell >= CELLS {
            return;
        }
        if let Some(ix) = self.representative_particle_idx(cell) {
            let tick = fossil.tick;
            let lith = if self.continental[cell] {
                Lithology::Sandstone
            } else {
                Lithology::PelagicOoze
            };
            push_stratum(
                &mut self.particles[ix].strata,
                StratumLayer {
                    age_kyr: 0,
                    deposited_tick: tick,
                    thickness_mm: 20,
                    lithology: lith,
                    delta13c_x10,
                    ir_umol: 0,
                    flags: FLAG_FOSSIL,
                    fossil: Some(fossil),
                },
            );
        }
    }

    pub fn excavate_crater(&mut self, site_cell: usize, final_diam_m: f64, tick: u64) {
        if site_cell >= CELLS || final_diam_m <= 0.0 {
            return;
        }
        let m = mesh();
        let center = m.pos[site_cell];
        let r_crater = (final_diam_m * 0.5).clamp(1.0, RADIUS * 1.2);
        let depth_m = (final_diam_m * 0.22).clamp(0.5, 10.0);
        let rim_m = (final_diam_m * 0.045).clamp(0.2, 3.0);
        let rep = self.representative_particle_table();

        for i in 0..CELLS {
            let ang = libm::acos(dot(center, m.pos[i]).clamp(-1.0, 1.0));
            let r_m = RADIUS * ang;
            let u = r_m / r_crater;
            if u <= 2.4 {
                let dz_m = if u <= 1.0 {
                    // Parabolic excavated bowl transitioning to uplifted rim at u = 1.0.
                    -depth_m * (1.0 - u * u) + rim_m * libm::exp(-((u - 1.0) / 0.18) * ((u - 1.0) / 0.18))
                } else {
                    // Uplifted rim + ejecta blanket thinning as r^-3.
                    rim_m * libm::pow(u, -3.0)
                };
                self.bed_um[i] = self.bed_um[i].saturating_add(libm::round(dz_m * 1e6) as i32);
                if u <= 1.5 {
                    let ix = rep[i];
                    if ix != u32::MAX {
                        push_stratum(
                            &mut self.particles[ix as usize].strata,
                            StratumLayer {
                                age_kyr: 0,
                                deposited_tick: tick,
                                thickness_mm: ((rim_m * libm::pow(u.max(0.5), -2.5) * 400.0)
                                    as u16)
                                    .clamp(5, 2000),
                                lithology: Lithology::ImpactEjecta,
                                delta13c_x10: -15,
                                ir_umol: 0,
                                flags: FLAG_EJECTA,
                                fossil: None,
                            },
                        );
                    }
                }
            }
        }
        for p in &mut self.particles {
            let ang = libm::acos(dot(center, p.pos).clamp(-1.0, 1.0));
            let u = RADIUS * ang / r_crater;
            if u <= 1.0 {
                p.orogeny_m = (p.orogeny_m - depth_m * (1.0 - u * u)).max(-depth_m);
                p.crust_thickness_m = (p.crust_thickness_m - depth_m * 0.5).max(3.0);
            } else if u <= 1.6 {
                p.sediment_m = (p.sediment_m + rim_m * libm::pow(u, -3.0)).min(4.0);
            }
        }
    }
}
