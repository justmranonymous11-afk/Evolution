//! Conserved `PhysicalProps` arena (`PROP_CAP = 16384`) and XPBD prehensile `a_grip`
//! grasp constraint. Every discrete prop (pebble, hollow CaCO3 shell, woody stem, silk
//! thread, impact ejecta) is strictly funded from conserved planetary/detritus reservoirs
//! into `Pool::Props` and reabsorbed cleanly with exact `0` atomic drift.
use crate::mechanics::DT;
use protocol::chemistry::{Ledger, Pool, Species};
use protocol::PROP_CAP;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PropKind {
    Pebble = 0,
    Shell = 1,
    Stem = 2,
    Silk = 3,
    Ejecta = 4,
}

impl PropKind {
    pub fn species(self) -> Species {
        match self {
            PropKind::Pebble | PropKind::Ejecta => Species::Cao,
            PropKind::Shell => Species::Calcite,
            PropKind::Stem | PropKind::Silk => Species::Organic,
        }
    }

    pub fn default_source_pool(self) -> Pool {
        match self {
            PropKind::Pebble => Pool::Sediment,
            PropKind::Shell => Pool::Sediment,
            PropKind::Stem | PropKind::Silk => Pool::Detritus,
            PropKind::Ejecta => Pool::Crust,
        }
    }

    pub fn density_kg_m3(self) -> f64 {
        match self {
            PropKind::Pebble | PropKind::Ejecta => 2650.0,
            PropKind::Shell => 2710.0,
            PropKind::Stem => 820.0,
            PropKind::Silk => 1250.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhysicalProp {
    pub id: u32,
    pub kind: PropKind,
    pub species: Species,
    pub source_pool: Pool,
    pub amount_umol: i64,
    pub mass_kg: f64,
    pub radius_m: f64,
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub cell: u16,
    /// `0` means free; nonzero is holding organism ID.
    pub holder_id: u64,
    pub holder_node: u8,
    pub sleep_ticks: u32,
    pub contact_count: u8,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PropArena {
    pub props: Vec<PhysicalProp>,
    pub next_id: u32,
    pub total_grasps: u64,
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

impl PropArena {
    pub fn new() -> Self {
        Self {
            props: Vec::new(),
            next_id: 1,
            total_grasps: 0,
        }
    }

    /// Sum tracked micromoles in `Pool::Props` for a given species (must equal `ledger.amount(Pool::Props, s)`).
    pub fn tracked_umol(&self, s: Species) -> i64 {
        self.props
            .iter()
            .filter(|p| p.species == s)
            .map(|p| p.amount_umol)
            .sum()
    }

    /// Spawn a discrete prop strictly by transferring `amount_umol` from `source_pool` into `Pool::Props`.
    /// Under cap pressure (`PROP_CAP`), reabsorbs oldest sleeping non-structural prop cleanly first.
    pub fn spawn(
        &mut self,
        ledger: &mut Ledger,
        kind: PropKind,
        source_pool: Pool,
        amount_umol: i64,
        radius_m: f64,
        pos: [f64; 3],
        vel: [f64; 3],
        cell: u16,
    ) -> Result<u32, &'static str> {
        if amount_umol <= 0 || radius_m <= 0.0 || !radius_m.is_finite() {
            return Err("invalid prop parameters");
        }
        if self.props.len() >= PROP_CAP {
            self.reabsorb_oldest_sleeping(ledger)?;
        }
        if self.props.len() >= PROP_CAP {
            return Err("prop arena full");
        }
        let species = kind.species();
        ledger.transfer(source_pool, Pool::Props, species, amount_umol)?;
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let vol = (4.0 / 3.0) * std::f64::consts::PI * radius_m * radius_m * radius_m;
        let mass_kg = (kind.density_kg_m3() * vol).max(1e-8);
        self.props.push(PhysicalProp {
            id,
            kind,
            species,
            source_pool,
            amount_umol,
            mass_kg,
            radius_m,
            pos,
            vel,
            cell,
            holder_id: 0,
            holder_node: 0,
            sleep_ticks: 0,
            contact_count: 0,
        });
        Ok(id)
    }

    /// Reabsorb a specific prop back into its `source_pool` with exact atomic conservation.
    pub fn reabsorb(&mut self, ledger: &mut Ledger, prop_id: u32) -> Result<bool, &'static str> {
        let Some(idx) = self.props.iter().position(|p| p.id == prop_id) else {
            return Ok(false);
        };
        let prop = self.props.swap_remove(idx);
        ledger.transfer(Pool::Props, prop.source_pool, prop.species, prop.amount_umol)?;
        Ok(true)
    }

    /// Reabsorb the oldest sleeping non-structural prop (`holder_id == 0 && contact_count < 2`).
    pub fn reabsorb_oldest_sleeping(&mut self, ledger: &mut Ledger) -> Result<bool, &'static str> {
        let candidate = self
            .props
            .iter()
            .enumerate()
            .filter(|(_, p)| p.holder_id == 0 && p.contact_count < 2)
            .max_by_key(|(_, p)| (p.sleep_ticks, std::cmp::Reverse(p.id)))
            .map(|(i, _)| i);
        let Some(idx) = candidate else {
            return Ok(false);
        };
        let prop = self.props.swap_remove(idx);
        ledger.transfer(Pool::Props, prop.source_pool, prop.species, prop.amount_umol)?;
        Ok(true)
    }

    /// Advance free props under gravity, fluid drag, and seafloor contact; track sleep counters.
    pub fn step_free(&mut self, gravity: f64, drag_rate: f64, floor_z: f64) {
        let h = DT;
        for p in &mut self.props {
            if p.holder_id != 0 {
                p.sleep_ticks = 0;
                continue;
            }
            p.vel[2] -= gravity * h;
            let damp = 1.0 / (1.0 + drag_rate * h);
            for d in 0..3 {
                p.vel[d] *= damp;
                p.pos[d] += p.vel[d] * h;
            }
            let z_min = floor_z + p.radius_m;
            if p.pos[2] < z_min {
                p.pos[2] = z_min;
                if p.vel[2] < 0.0 {
                    p.vel[2] = 0.0;
                }
                p.vel[0] *= 0.7;
                p.vel[1] *= 0.7;
            }
            let sp2 = dot3(p.vel, p.vel);
            if sp2 < 1e-8 {
                p.sleep_ticks = p.sleep_ticks.saturating_add(1);
            } else {
                p.sleep_ticks = 0;
            }
        }
    }
}

/// Active XPBD prehensile `a_grip` grasp constraint between one organism node and one `PhysicalProp`.
/// - Forms ONLY when `contact_normal > 0.0` (physical overlap/contact) AND `adhesion > 0.0`.
/// - Conserves exact linear momentum (`m_node * v_node + m_prop * v_prop`) to `< 1e-12` in zero-g.
/// - Detaches cleanly when required tensile force exceeds `f_max = f_max_unit * adhesion` (zero catch-up impulse).
#[derive(Clone, Copy, Debug)]
pub struct GraspResult {
    pub attached: bool,
    pub tensile_force_n: f64,
    pub impulse_ns: [f64; 3],
}

pub fn step_grasp_constraint(
    node_pos: &mut [f64; 3],
    node_vel: &mut [f64; 3],
    node_mass: f64,
    node_radius: f64,
    prop: &mut PhysicalProp,
    org_id: u64,
    node_idx: u8,
    adhesion: f64,
    contact_normal: f64,
    f_max_n: f64,
    dt: f64,
) -> GraspResult {
    let f_limit = (f_max_n * adhesion.clamp(0.0, 1.0)).max(0.0);
    let already_held = prop.holder_id == org_id && prop.holder_node == node_idx;

    // Attempt formation strictly on real physical contact + positive adhesion.
    if !already_held {
        let delta = sub3(prop.pos, *node_pos);
        let dist = libm::sqrt(dot3(delta, delta));
        let contact_gap = dist - (node_radius + prop.radius_m);
        if prop.holder_id != 0 || adhesion <= 0.0 || contact_normal <= 0.0 || contact_gap > 1e-4 {
            return GraspResult {
                attached: false,
                tensile_force_n: 0.0,
                impulse_ns: [0.0; 3],
            };
        }
        prop.holder_id = org_id;
        prop.holder_node = node_idx;
    }

    if adhesion <= 0.0 || f_limit <= 0.0 {
        prop.holder_id = 0;
        return GraspResult {
            attached: false,
            tensile_force_n: 0.0,
            impulse_ns: [0.0; 3],
        };
    }

    // Equal-and-opposite momentum-conserving velocity & position binding impulse.
    let w1 = 1.0 / node_mass.max(1e-12);
    let w2 = 1.0 / prop.mass_kg.max(1e-12);
    let w_sum = w1 + w2;
    let rel_v = sub3(prop.vel, *node_vel);
    let j_vel = [rel_v[0] / w_sum, rel_v[1] / w_sum, rel_v[2] / w_sum];

    // Also evaluate radial stretch correction beyond contact distance `r1 + r2`.
    let delta = sub3(prop.pos, *node_pos);
    let dist = libm::sqrt(dot3(delta, delta));
    let target = node_radius + prop.radius_m;
    let j_pos = if dist > target && dist > 1e-12 {
        let stretch = dist - target;
        let mag = (stretch / dt) / w_sum;
        [
            delta[0] / dist * mag,
            delta[1] / dist * mag,
            delta[2] / dist * mag,
        ]
    } else {
        [0.0; 3]
    };

    let impulse = [
        j_vel[0] + j_pos[0],
        j_vel[1] + j_pos[1],
        j_vel[2] + j_pos[2],
    ];
    let force_n = libm::sqrt(dot3(impulse, impulse)) / dt;

    if force_n > f_limit {
        // Release cleanly at tensile limit with ZERO catch-up impulse!
        prop.holder_id = 0;
        return GraspResult {
            attached: false,
            tensile_force_n: force_n,
            impulse_ns: [0.0; 3],
        };
    }

    for d in 0..3 {
        node_vel[d] += impulse[d] * w1;
        prop.vel[d] -= impulse[d] * w2;
        node_pos[d] += node_vel[d] * dt;
        prop.pos[d] += prop.vel[d] * dt;
    }

    GraspResult {
        attached: true,
        tensile_force_n: force_n,
        impulse_ns: impulse,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    fn seeded_ledger() -> Ledger {
        let mut stock = [[0i64; SPECIES]; POOLS];
        stock[Pool::Sediment as usize][Species::Cao as usize] = 500_000;
        stock[Pool::Sediment as usize][Species::Calcite as usize] = 500_000;
        stock[Pool::Detritus as usize][Species::Organic as usize] = 500_000;
        stock[Pool::Crust as usize][Species::Cao as usize] = 500_000;
        Ledger::from_stock(stock).unwrap()
    }

    #[test]
    fn props_spawn_reabsorb_conserve_ledger_atoms() {
        let mut l = seeded_ledger();
        let initial = l.totals();
        let mut arena = PropArena::new();
        let p1 = arena
            .spawn(&mut l, PropKind::Pebble, Pool::Sediment, 120, 0.005, [0.0; 3], [0.0; 3], 1)
            .unwrap();
        let p2 = arena
            .spawn(&mut l, PropKind::Shell, Pool::Sediment, 80, 0.008, [0.02, 0.0, 0.0], [0.0; 3], 1)
            .unwrap();
        let p3 = arena
            .spawn(&mut l, PropKind::Stem, Pool::Detritus, 45, 0.004, [0.04, 0.0, 0.0], [0.0; 3], 2)
            .unwrap();
        assert_eq!(l.totals(), initial);
        assert_eq!(arena.tracked_umol(Species::Cao), l.amount(Pool::Props, Species::Cao));
        assert_eq!(arena.tracked_umol(Species::Calcite), l.amount(Pool::Props, Species::Calcite));
        assert_eq!(arena.tracked_umol(Species::Organic), l.amount(Pool::Props, Species::Organic));

        assert!(arena.reabsorb(&mut l, p1).unwrap());
        assert!(arena.reabsorb(&mut l, p2).unwrap());
        assert!(arena.reabsorb(&mut l, p3).unwrap());
        assert_eq!(l.totals(), initial);
        assert_eq!(l.amount(Pool::Props, Species::Cao), 0);
        assert_eq!(l.amount(Pool::Props, Species::Calcite), 0);
        assert_eq!(l.amount(Pool::Props, Species::Organic), 0);
    }

    #[test]
    fn grasp_carry_momentum_conservation_and_detachment_limit() {
        let mut l = seeded_ledger();
        let mut arena = PropArena::new();
        let body_l = 0.05;
        let pid = arena
            .spawn(
                &mut l,
                PropKind::Shell,
                Pool::Sediment,
                50,
                0.005,
                [0.01, 0.0, 0.0],
                [0.0; 3],
                0,
            )
            .unwrap();
        let mut prop_adh = arena.props[0].clone();
        let mut prop_no_adh = prop_adh.clone();
        let _ = pid;

        // 1. Carry >= 0.3 L in 50 ticks with adhesion > 0 vs < 0.05 L with adhesion == 0.
        let mut pos_a = [0.0, 0.0, 0.0];
        let mut vel_a = [0.04, 0.0, 0.0];
        let mut pos_b = [0.0, 0.0, 0.0];
        let mut vel_b = [0.04, 0.0, 0.0];
        let start_x = prop_adh.pos[0];

        for _ in 0..50 {
            vel_a[0] = 0.04; // organism swims forward gently
            vel_b[0] = 0.04;
            let r_a = step_grasp_constraint(
                &mut pos_a, &mut vel_a, 0.004, 0.005, &mut prop_adh, 7, 0, 0.9, 1.0, 5.0, DT,
            );
            assert!(r_a.attached);
            let r_b = step_grasp_constraint(
                &mut pos_b, &mut vel_b, 0.004, 0.005, &mut prop_no_adh, 8, 0, 0.0, 1.0, 5.0, DT,
            );
            assert!(!r_b.attached);
            pos_b[0] += vel_b[0] * DT;
        }
        let carry_a = (prop_adh.pos[0] - start_x).abs();
        let carry_b = (prop_no_adh.pos[0] - start_x).abs();
        assert!(carry_a >= 0.3 * body_l, "carry_a={carry_a}");
        assert!(carry_b < 0.05 * body_l, "carry_b={carry_b}");

        // 2. Zero-g momentum conservation to < 1e-9!
        let mut p_zero = arena.props[0].clone();
        p_zero.pos = [0.01, 0.0, 0.0];
        p_zero.vel = [-0.03, 0.02, 0.01];
        let mut n_pos = [0.0, 0.0, 0.0];
        let mut n_vel = [0.05, -0.01, 0.02];
        let m1 = 0.003;
        let m2 = p_zero.mass_kg;
        let p_init: [f64; 3] = std::array::from_fn(|d| m1 * n_vel[d] + m2 * p_zero.vel[d]);
        let r = step_grasp_constraint(
            &mut n_pos, &mut n_vel, m1, 0.005, &mut p_zero, 9, 0, 1.0, 1.0, 10.0, DT,
        );
        assert!(r.attached);
        let p_after: [f64; 3] = std::array::from_fn(|d| m1 * n_vel[d] + m2 * p_zero.vel[d]);
        for d in 0..3 {
            assert!((p_after[d] - p_init[d]).abs() < 1e-9);
        }

        // 3. Detaches at F_max +- 5% (ramp relative pull velocity).
        let f_max = 0.02; // N
        let mut detached_at = None;
        for step in 1..=200 {
            let mut p_t = arena.props[0].clone();
            p_t.pos = [0.01, 0.0, 0.0];
            p_t.vel = [0.0; 3];
            p_t.holder_id = 11;
            p_t.holder_node = 0;
            let mut np = [0.0, 0.0, 0.0];
            // Required force = m_reduced * v_rel / DT.
            let m_red = 1.0 / (1.0 / m1 + 1.0 / m2);
            let target_f = f_max * (0.5 + 0.01 * step as f64);
            let mut nv = [-target_f * DT / m_red, 0.0, 0.0];
            let res = step_grasp_constraint(
                &mut np, &mut nv, m1, 0.005, &mut p_t, 11, 0, 1.0, 1.0, f_max, DT,
            );
            if !res.attached {
                detached_at = Some(target_f);
                break;
            }
        }
        let f_det = detached_at.expect("never detached");
        assert!((f_det / f_max - 1.0).abs() <= 0.05, "f_det={f_det} vs f_max={f_max}");
    }
}
