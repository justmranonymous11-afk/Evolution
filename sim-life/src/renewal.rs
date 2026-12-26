//! Water renewal at the body surface (`use_water_renewal`, profile `v21-r3`; experiment 5.3 of
//! `docs/EVOLUTION_BRIEF.md`).
//!
//! A thin layer of used water surrounds a body and limits what it can take up. Water that keeps
//! passing the body thins the layer. The law sees one number: the LASTING speed of the water past
//! the body, a mean of the velocity vector over about 4 s. It is the same for a current, a fall,
//! a drift and a stroke. Moving back and forth on the spot renews next to nothing and is not paid.
//! Nothing in this file may read a force, a command, a muscle, a nerve or a recorded own speed.
//!
//! The constants come from measured physics and are never refitted to get swimmers:
//! - transfer to a ball in a flow, `2 + 0.6 Re^1/2 Sc^1/3` (Froessling; Ranz and Marshall)
//! - sea water near 20 C: viscosity 1.05e-6 m2/s; nitrate: diffusivity 1.6e-9 m2/s
//! - one body size, 14 mm across (the median). Known gap: the supply of a patch of skin goes as
//!   `Sh / d`, so small bodies are underpaid and large ones overpaid.
//! - turbulence of 1e-7 W/kg acts like a steady 1.5 mm/s, added in squares, so the first weak
//!   motion gains in second order only
//! - 15 mm/s is the speed at which the factor is 1: the income of `v21-r2` belongs to it
//! - uptake stops rising at 4 to 6 cm/s (seaweed, Hurd and Pilditch 2011), here at 5 cm/s
//! - 4 s is how long the layer takes to follow a change of speed (own flow calculation)
use super::{
    benthic_bbl_flow_factor, benthic_bbl_flow_factor_deriv, local_water_current_3d,
    organism_has_dry_bed_contact, sqrt_nonneg_exact, EnvCell, Life, Organism, CELLS,
};
use serde::{de, ser::SerializeTuple, Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

/// Kinematic viscosity of sea water near 20 C, m2/s.
pub const RENEWAL_NU_M2_S: f64 = 1.05e-6;
/// Diffusivity of nitrate in sea water, m2/s.
pub const RENEWAL_D_M2_S: f64 = 1.6e-9;
/// Diameter of the one body the law is written for, m.
pub const RENEWAL_BODY_D_M: f64 = 0.014;
/// Steady speed that renews as much water as the turbulence does, m/s.
pub const RENEWAL_TURBULENCE_MS: f64 = 0.0015;
/// Speed at which the factor is 1, m/s.
pub const RENEWAL_REFERENCE_MS: f64 = 0.015;
/// Uptake no longer rises above this lasting speed, m/s.
pub const RENEWAL_SPEED_LIMIT_MS: f64 = 0.05;
/// Averaging time of the velocity in ticks (4 s at 32 ticks per second).
pub const RENEWAL_MEAN_TICKS: u8 = 128;
/// Height of the bed layer: at and above it a body feels the free current, m.
const BED_LAYER_M: f64 = 0.25;

// `2 / Sh(ref)` and `0.6 (d / nu)^1/2 Sc^1/3 / Sh(ref)`. A test recomputes both.
const REL_STILL: f64 = 0.026_343;
const REL_FLOW: f64 = 7.930_12;

/// Water exchange at speed `u_ms` relative to that at 15 mm/s. Only a square root of a square
/// root is needed, so the result is the same on every machine.
#[inline]
pub fn water_renewal_rel(u_ms: f64) -> f64 {
    let u = if u_ms.is_finite() {
        u_ms.abs().min(RENEWAL_SPEED_LIMIT_MS)
    } else {
        0.0
    };
    let turb2 = RENEWAL_TURBULENCE_MS * RENEWAL_TURBULENCE_MS;
    REL_STILL + REL_FLOW * sqrt_nonneg_exact(sqrt_nonneg_exact(u * u + turb2))
}

/// Uptake factor of a body in water: crowding as in the other modes, times the renewal.
#[inline]
pub fn aquatic_sh_renewal(base_shading: f64, u_ms: f64) -> f64 {
    ((0.65 + 0.35 * base_shading) * water_renewal_rel(u_ms)).min(2.5)
}

/// Speed of the water `h_m` above a smooth bed under a free current `u0_ms` (two-layer wall law,
/// Werner and Wengle 1991). For uptake only: drag, drift and mixing keep the bed profile of the
/// model, whose water at the height of a lying body is about 250 times too still.
#[inline]
pub fn bed_water_speed(u0_ms: f64, h_m: f64) -> f64 {
    if !(u0_ms > 0.0 && u0_ms.is_finite() && h_m > 0.0) {
        return 0.0;
    }
    if h_m >= BED_LAYER_M {
        return u0_ms;
    }
    let us =
        libm::pow(u0_ms / 8.3, 7.0 / 8.0) * libm::pow(RENEWAL_NU_M2_S / BED_LAYER_M, 1.0 / 8.0);
    let y = h_m * us / RENEWAL_NU_M2_S;
    u0_ms.min(us * y.min(8.3 * libm::pow(y, 1.0 / 7.0)))
}

/// Lasting velocity of the water past one body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenewalMean {
    pub id: u64,
    /// Cell whose axes `v` is written in.
    pub cell: u16,
    /// Samples taken so far, at most [`RENEWAL_MEAN_TICKS`].
    pub n: u8,
    /// m/s, body relative to water; never longer than [`RENEWAL_SPEED_LIMIT_MS`].
    pub v: [f64; 3],
}

#[inline]
fn norm(v: [f64; 3]) -> f64 {
    sqrt_nonneg_exact(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

impl RenewalMean {
    /// Lasting speed relative to the water, m/s.
    pub fn speed_ms(&self) -> f64 {
        norm(self.v)
    }

    pub fn is_valid(&self) -> bool {
        usize::from(self.cell) < CELLS
            && (1..=RENEWAL_MEAN_TICKS).contains(&self.n)
            && norm(self.v) <= RENEWAL_SPEED_LIMIT_MS * (1.0 + 1e-9)
    }

    /// Takes in the velocity of one tick. `stopped`: the engine put the body back from a cell edge
    /// it could not pass, seen in this direction from the middle of the cell. That jump is no
    /// motion through water, and the body has lost its speed towards the edge; without this a
    /// stroke against an edge would be paid as if it travelled.
    ///
    /// The limit is laid on the mean and not on the single tick: cutting the fast part of a stroke
    /// and not its slow way back would turn a stroke that goes nowhere into lasting speed.
    fn next(
        old: Option<&Self>,
        id: u64,
        cell: u16,
        slip: [f64; 3],
        stopped: Option<[f64; 2]>,
    ) -> Self {
        let mut r = slip;
        let mut len = norm(r);
        if !(r.iter().all(|x| x.is_finite()) && len.is_finite())
            || (stopped.is_some() && old.is_none())
        {
            (r, len) = ([0.0; 3], 0.0);
        }
        let Some(old) = old else {
            return Self {
                id,
                cell,
                n: 1,
                v: within_limit(r),
            };
        };
        let mut m = Self { cell, ..*old };
        if old.cell != cell && len > 0.0 {
            // The axes of the new cell are turned: keep the length, take the direction of now.
            let k = norm(old.v) / len;
            m.v = r.map(|x| x * k);
        }
        if let Some(out) = stopped {
            let speed = m.v[0] * out[0] + m.v[1] * out[1];
            if speed > 0.0 {
                m.v[0] -= speed * out[0];
                m.v[1] -= speed * out[1];
            }
        } else {
            m.n = old.n.saturating_add(1).min(RENEWAL_MEAN_TICKS);
            let n = f64::from(m.n);
            for (v, x) in m.v.iter_mut().zip(r) {
                *v += (x - *v) / n;
            }
            m.v = within_limit(m.v);
        }
        m
    }
}

/// The same direction, not longer than [`RENEWAL_SPEED_LIMIT_MS`].
#[inline]
fn within_limit(v: [f64; 3]) -> [f64; 3] {
    let len = norm(v);
    if len > RENEWAL_SPEED_LIMIT_MS {
        v.map(|x| x * (RENEWAL_SPEED_LIMIT_MS / len))
    } else {
        v
    }
}

/// Direction from the middle of the cell to a body, of length 1; zero in the middle.
#[inline]
fn outward(position: [f64; 3]) -> [f64; 2] {
    let r = sqrt_nonneg_exact(position[0] * position[0] + position[1] * position[1]);
    if r > 1e-12 && r.is_finite() {
        [position[0] / r, position[1] / r]
    } else {
        [0.0; 2]
    }
}

/// How the flow of water enters the uptake factor.
///
/// In a checkpoint the first two are the single byte of the former `disable_sh_linear_slip` flag,
/// so files and state hashes of worlds without water renewal are unchanged.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ShTransport {
    /// `3 x` slip, up to 4 cm/s (`v21-base`).
    #[default]
    LinearSlip,
    /// No effect of flow (`v21-r2`).
    NoFlow,
    /// The law of this module, with one entry for each body that is free in water (`v21-r3`).
    WaterRenewal(Vec<RenewalMean>),
}

impl ShTransport {
    pub(crate) fn code(&self) -> u8 {
        match self {
            Self::LinearSlip => 0,
            Self::NoFlow => 1,
            Self::WaterRenewal(_) => 2,
        }
    }

    pub(crate) fn from_flag(disable_sh_linear_slip: bool) -> Self {
        if disable_sh_linear_slip {
            Self::NoFlow
        } else {
            Self::LinearSlip
        }
    }
}

impl Serialize for ShTransport {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::LinearSlip => s.serialize_bool(false),
            Self::NoFlow => s.serialize_bool(true),
            Self::WaterRenewal(means) => {
                let mut t = s.serialize_tuple(2)?;
                t.serialize_element(&self.code())?;
                t.serialize_element(means)?;
                t.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for ShTransport {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ModeVisitor;
        impl<'de> de::Visitor<'de> for ModeVisitor {
            type Value = ShTransport;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a flag, or 2 and the list of lasting velocities")
            }
            fn visit_bool<E: de::Error>(self, b: bool) -> Result<ShTransport, E> {
                Ok(ShTransport::from_flag(b))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut a: A) -> Result<ShTransport, A::Error> {
                match a.next_element::<u8>()? {
                    Some(0) => Ok(ShTransport::LinearSlip),
                    Some(1) => Ok(ShTransport::NoFlow),
                    Some(2) => a
                        .next_element()?
                        .map(ShTransport::WaterRenewal)
                        .ok_or_else(|| de::Error::custom("lasting velocities missing")),
                    _ => Err(de::Error::custom("unknown water uptake mode")),
                }
            }
        }
        if d.is_human_readable() {
            d.deserialize_any(ModeVisitor)
        } else {
            d.deserialize_tuple(2, ModeVisitor)
        }
    }
}

/// Finds the entries of a list that is almost in the order of the bodies: the next entry first,
/// an index over all of them (built once) after the first miss.
struct MeanLookup<'a> {
    list: &'a [RenewalMean],
    next: usize,
    index: Option<BTreeMap<u64, usize>>,
}

impl<'a> MeanLookup<'a> {
    fn new(list: &'a [RenewalMean]) -> Self {
        Self {
            list,
            next: 0,
            index: None,
        }
    }

    fn get(&mut self, id: u64) -> Option<&'a RenewalMean> {
        let mut at = self.next;
        if self.list.get(at).map(|m| m.id) != Some(id) {
            let list = self.list;
            let index = self
                .index
                .get_or_insert_with(|| list.iter().enumerate().map(|(i, m)| (m.id, i)).collect());
            at = *index.get(&id)?;
        }
        self.next = at + 1;
        self.list.get(at)
    }
}

#[inline]
fn is_wet(env: &EnvCell) -> bool {
    env.elevation_m.is_finite() && env.sea_level_m.is_finite() && env.elevation_m < env.sea_level_m
}

/// Mean height of the nodes above the bed, m.
fn mean_node_height_m(o: &Organism, elevation_m: f64) -> f64 {
    let n = o.mechanics.pos.len().min(o.mechanics.radii.len());
    let z = if n == 0 {
        o.position[2]
    } else {
        o.mechanics.pos[..n].iter().map(|p| p[2]).sum::<f64>() / n as f64
    };
    (z - elevation_m).max(0.0)
}

/// Speed of the water past a body, m/s, for [`aquatic_sh_renewal`]: its own lasting speed, and on
/// the bed the water that flows by there. Reads position, shape, anchoring, current and the
/// settled velocity only.
fn renewal_speed(o: &Organism, env: &EnvCell, mean: Option<&RenewalMean>) -> f64 {
    let u0 = sqrt_nonneg_exact(
        env.current_uv[0] * env.current_uv[0] + env.current_uv[1] * env.current_uv[1],
    );
    let u = if o.sessile_anchored {
        bed_water_speed(u0, (0.5 * o.canopy_height_m_fast()).max(o.root_r_p_fast()))
    } else {
        let own = match mean {
            Some(m) => norm(m.v),
            None if o.fluid_slip_ms.is_finite() => o.fluid_slip_ms.min(RENEWAL_SPEED_LIMIT_MS),
            None => 0.0,
        };
        if organism_has_dry_bed_contact(o, env.elevation_m) {
            let by = bed_water_speed(u0, mean_node_height_m(o, env.elevation_m));
            sqrt_nonneg_exact(own * own + by * by)
        } else {
            own
        }
    };
    u.min(RENEWAL_SPEED_LIMIT_MS)
}

/// The same for a cell that is not born yet: lying on the bed, or falling or rising freely.
pub(crate) fn newborn_renewal_speed(
    env: &EnvCell,
    z: f64,
    radius_m: f64,
    density_kg_m3: f64,
) -> f64 {
    let u = if z <= env.elevation_m + radius_m + 1e-6 {
        let u0 = sqrt_nonneg_exact(
            env.current_uv[0] * env.current_uv[0] + env.current_uv[1] * env.current_uv[1],
        );
        bed_water_speed(u0, radius_m)
    } else {
        let r = radius_m.max(1e-4);
        let vz =
            super::mechanics::terminal_vertical_speed_ms(density_kg_m3, r, env.water_viscosity_pas);
        if vz > 0.0 && z >= env.sea_level_m - r - 1e-6 {
            0.0
        } else {
            vz.abs()
        }
    };
    u.min(RENEWAL_SPEED_LIMIT_MS)
}

/// Eddies cannot cross the water surface, so mixing fades towards it as it does towards the bed.
/// `lid_m` is the height of a body whose top touches the surface. Returns the factor on the
/// strength of mixing at `z` and its slope over `z`.
#[inline]
pub(crate) fn surface_lid(lid_m: f64, z: f64) -> (f64, f64) {
    let below = lid_m - z;
    (
        benthic_bbl_flow_factor(below),
        -benthic_bbl_flow_factor_deriv(below),
    )
}

impl Life {
    /// True under `v21-r2` and `v21-r3`: the old `3 x` slip term is off.
    #[inline]
    pub fn disable_sh_linear_slip(&self) -> bool {
        !matches!(self.sh_transport, ShTransport::LinearSlip)
    }

    #[inline]
    pub fn water_renewal_on(&self) -> bool {
        matches!(self.sh_transport, ShTransport::WaterRenewal(_))
    }

    /// Turns the law of this module on or off. Lasting velocities already known are kept.
    pub fn set_water_renewal(&mut self, on: bool) {
        if on != self.water_renewal_on() {
            self.sh_transport = if on {
                ShTransport::WaterRenewal(Vec::new())
            } else {
                ShTransport::NoFlow
            };
        }
    }

    /// Mixing fades towards the water surface.
    #[inline]
    pub(crate) fn surface_lid_on(&self) -> bool {
        self.water_renewal_on() || self.surface_lid_only_diag
    }

    /// Takes the settled velocity of this tick into the lasting velocity of every free body in
    /// water. The new list has the order of the bodies.
    pub(crate) fn advance_renewal_means(&mut self, cells: &[EnvCell]) {
        let ShTransport::WaterRenewal(old) = &mut self.sh_transport else {
            return;
        };
        let old = std::mem::take(old);
        let mut known = MeanLookup::new(&old);
        let mut means = Vec::with_capacity(self.organisms.len());
        for o in &self.organisms {
            let c = o.cell % CELLS;
            let env = &cells[c];
            if o.biomass <= 0
                || o.land.is_some()
                || o.sessile_anchored
                || !is_wet(env)
                || !o.position.iter().all(|x| x.is_finite())
            {
                continue;
            }
            let u = local_water_current_3d(env, o.position[2]);
            let slip = std::array::from_fn(|d| o.step_vel_ms[d] - u[d]);
            means.push(RenewalMean::next(
                known.get(o.id),
                o.id,
                c as u16,
                slip,
                o.step_boundary_blocked.then(|| outward(o.position)),
            ));
        }
        self.sh_transport = ShTransport::WaterRenewal(means);
    }

    /// Fills `scratch_renewal_u` with the speed of the water past each body, by index.
    pub(crate) fn refresh_renewal_speeds(&mut self, cells: &[EnvCell]) {
        let mut out = std::mem::take(&mut self.scratch_renewal_u);
        out.clear();
        if let ShTransport::WaterRenewal(means) = &self.sh_transport {
            let mut known = MeanLookup::new(means);
            out.extend(self.organisms.iter().map(|o| {
                let env = &cells[o.cell % CELLS];
                if o.land.is_some() || o.biomass <= 0 || !is_wet(env) {
                    return 0.0;
                }
                let mean = if o.sessile_anchored {
                    None
                } else {
                    known.get(o.id)
                };
                renewal_speed(o, env, mean)
            }));
        }
        self.scratch_renewal_u = out;
    }

    /// Lasting velocities of the bodies free in water, in no particular order; empty when the law
    /// is off.
    pub fn renewal_means(&self) -> &[RenewalMean] {
        match &self.sh_transport {
            ShTransport::WaterRenewal(m) => m,
            _ => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reactions::Reaction;
    use crate::{
        development, mechanics, sphere, visser_vertical_mix_step,
        visser_vertical_mix_step_interface, visser_vertical_mix_step_interface_lid,
        visser_vertical_mix_step_lid, PhysicsProfile,
    };
    use protocol::chemistry::{Ledger, Pool, Species, POOLS, SPECIES};

    const DT: f64 = 1.0 / 32.0;

    fn inventory() -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::H2s, Species::Np, Species::Water] {
            a[Pool::Ocean as usize][s as usize] = 10_000_000;
        }
        a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        Ledger::from_stock(a).unwrap()
    }

    fn cell() -> usize {
        sphere::sphere().default_shelf_cells[0]
    }

    /// 10 m of water everywhere, the same current in every cell.
    fn sea(current_uv: [f64; 2]) -> Vec<EnvCell> {
        let mut env = sphere::default_env_cells(1.2, 291.0);
        for e in &mut env {
            e.elevation_m = -10.0;
            e.sea_level_m = 0.0;
            e.current_uv = current_uv;
        }
        env
    }

    /// An empty world under `v21-r3` with one body per entry of `at`, all in one cell.
    fn life_with(led: &mut Ledger, at: &[[f64; 3]], nodes: usize) -> Life {
        let mut life = Life::new(603, led);
        life.set_physics_switches(&PhysicsProfile::V21R3.switches());
        life.mutations_enabled = false;
        let old: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, old)
            .unwrap();
        life.organisms.clear();
        let mut g = development::basal(false);
        g.loci[0].weights[6] = 28_000;
        for (k, &pos) in at.iter().enumerate() {
            let mass = Reaction::Photosynthesis.react(led, 24).unwrap();
            let id = k as u64 + 1;
            let mut o = Organism::born(id, 0, 0, 0, 1, g.clone(), cell(), pos, mass, 200_000);
            o.nodes = nodes.min(o.graph.nodes.len()).max(1);
            o.expr.photo = 0.70;
            life.organisms.push(o);
        }
        life
    }

    #[test]
    fn law_constants_follow_from_the_measured_ones() {
        let flow = 0.6
            * (RENEWAL_BODY_D_M / RENEWAL_NU_M2_S).sqrt()
            * (RENEWAL_NU_M2_S / RENEWAL_D_M2_S).cbrt();
        let sh = |u: f64| 2.0 + flow * u.hypot(RENEWAL_TURBULENCE_MS).sqrt();
        let at_ref = sh(RENEWAL_REFERENCE_MS);
        assert!((2.0 / at_ref - REL_STILL).abs() < 1e-6, "{}", 2.0 / at_ref);
        assert!((flow / at_ref - REL_FLOW).abs() < 1e-5, "{}", flow / at_ref);
        for u in [0.0, 0.0005, 0.002, 0.008, 0.015, 0.03, 0.05] {
            assert!((water_renewal_rel(u) - sh(u) / at_ref).abs() < 1e-5, "{u}");
        }
    }

    #[test]
    fn law_at_stated_speeds() {
        assert!((water_renewal_rel(RENEWAL_REFERENCE_MS) - 1.0).abs() < 1e-5);
        // Exchange relative to still water, table of the design note.
        let still = water_renewal_rel(0.0);
        for (mm_s, want) in [
            (1.0, 1.09),
            (2.0, 1.27),
            (4.0, 1.63),
            (8.0, 2.22),
            (15.0, 3.00),
            (30.0, 4.20),
        ] {
            let got = water_renewal_rel(mm_s * 1e-3) / still;
            assert!(
                (got - want).abs() < 0.01,
                "{mm_s} mm/s: {got} instead of {want}"
            );
        }
        // A first weak motion gains in second order: 0.5 mm/s is worth less than 4 %.
        assert!(water_renewal_rel(0.0005) / still < 1.04);
        let mut last = still;
        for k in 1..=500 {
            let now = water_renewal_rel(f64::from(k) * 1e-4);
            assert!(now > last, "not rising at {k}");
            last = now;
        }
        assert_eq!(water_renewal_rel(0.12), water_renewal_rel(0.05));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(water_renewal_rel(bad), still);
        }
        assert!(aquatic_sh_renewal(1.0, 0.05) < 2.5);
        assert!((aquatic_sh_renewal(1.0, 0.015) - 1.0).abs() < 1e-5);
        assert!((aquatic_sh_renewal(0.0, 0.015) - 0.65).abs() < 1e-5);
    }

    #[test]
    fn bed_water_follows_the_wall_law() {
        assert_eq!(bed_water_speed(0.0, 0.01), 0.0);
        assert_eq!(bed_water_speed(0.02, 0.0), 0.0);
        assert_eq!(bed_water_speed(f64::NAN, 0.01), 0.0);
        assert_eq!(bed_water_speed(0.02, 0.25), 0.02);
        let at_5mm = bed_water_speed(0.019, 0.005);
        assert!((0.004..=0.006).contains(&at_5mm), "{at_5mm}");
        for k in 1..=200 {
            let u0 = f64::from(k) * 1e-3;
            let mut last = 0.0;
            for h in 1..=50 {
                let u = bed_water_speed(u0, f64::from(h) * 5e-3);
                assert!(u >= last && u <= u0, "u0 {u0} h {h}: {u} after {last}");
                assert!(u >= bed_water_speed(u0 - 1e-3, f64::from(h) * 5e-3));
                last = u;
            }
        }
    }

    /// Feeds `v(t)` for `ticks` ticks and returns the entry.
    fn settle(ticks: u32, v: impl Fn(f64) -> [f64; 3]) -> RenewalMean {
        let mut m = None;
        for k in 0..ticks {
            m = Some(RenewalMean::next(
                m.as_ref(),
                1,
                7,
                v(f64::from(k) * DT),
                None,
            ));
        }
        m.unwrap()
    }

    /// Mean exchange over 5 s, at the ecology steps, after 20 s of `v(t)`.
    fn exchange(v: impl Fn(f64) -> [f64; 3]) -> f64 {
        let mut m = settle(640, &v);
        let mut sum = 0.0;
        for k in 640..800 {
            m = RenewalMean::next(Some(&m), 1, 7, v(f64::from(k) * DT), None);
            if k % 8 == 0 {
                sum += aquatic_sh_renewal(0.8, m.speed_ms()) / 20.0;
            }
        }
        sum
    }

    #[test]
    fn wriggling_on_the_spot_is_not_paid_and_travel_is() {
        // 8 mm/s rms back and forth at 3.2 Hz.
        let twitch = |t: f64| 0.008 * 2f64.sqrt() * (std::f64::consts::TAU * 3.2 * t).sin();
        let wriggle = exchange(|t| [twitch(t), 0.0, 0.0]) / aquatic_sh_renewal(0.8, 0.0);
        assert!((wriggle - 1.0).abs() < 0.02, "{wriggle}");
        let travel = aquatic_sh_renewal(0.8, 0.005);
        for steady in [
            exchange(|_| [0.005, 0.0, 0.0]),
            exchange(|_| [0.0, 0.0, -0.005]),
            exchange(|t| [0.0, 0.005 + twitch(t), 0.0]),
        ] {
            assert!((steady / travel - 1.0).abs() < 0.01, "{}", steady / travel);
        }
    }

    /// One fast tick forward and five slow ones back end where they began. The fast tick is above
    /// the speed limit; cut to it alone, the pair would count as 8 mm/s and pay 2.3 times rest.
    #[test]
    fn a_fast_stroke_with_a_slow_way_back_is_not_paid() {
        let there_and_back = |t: f64| {
            if ((t / DT).round() as u32).is_multiple_of(6) {
                0.1
            } else {
                -0.02
            }
        };
        let on_the_spot =
            exchange(|t| [there_and_back(t), 0.0, 0.0]) / aquatic_sh_renewal(0.8, 0.0);
        assert!((on_the_spot - 1.0).abs() < 0.02, "{on_the_spot}");
        // The way it really covers still counts, whatever carries it.
        let travel = aquatic_sh_renewal(0.8, 0.005);
        for got in [
            exchange(|t| [there_and_back(t) + 0.005, 0.0, 0.0]),
            exchange(|t| [there_and_back(t), 0.005, 0.0]),
        ] {
            assert!((got / travel - 1.0).abs() < 0.02, "{}", got / travel);
        }
    }

    /// Whatever the shape of a stroke: if it ends where it began, it pays at most 5 % more than
    /// rest, also while the body turns. Turning never makes travel worth more.
    #[test]
    fn closed_strokes_of_every_shape_and_turning_bodies() {
        let still = aquatic_sh_renewal(0.8, 0.0);
        for cycle in 4..=16u32 {
            for quick in 1..=3u32 {
                for peak in [0.02, 0.05, 0.1] {
                    for turn_s in [f64::INFINITY, 2.0, 8.0] {
                        let back = peak * f64::from(quick) / f64::from(cycle - quick);
                        let stroke = |t: f64| {
                            let k = (t / DT).round() as u32;
                            let v = if k % cycle < quick { peak } else { -back };
                            // One heading for a whole cycle, or the stroke would not be closed.
                            let start = f64::from(k - k % cycle) * DT;
                            let (s, c) = (std::f64::consts::TAU * start / turn_s).sin_cos();
                            [v * c, v * s, 0.0]
                        };
                        if back > peak || (peak > 0.05 && turn_s.is_finite()) {
                            // The same shape turned round, or a body that swings on a circle.
                            continue;
                        }
                        let pay = exchange(stroke) / still;
                        assert!(
                            (0.99..1.05).contains(&pay),
                            "{quick} of {cycle} ticks at {peak} m/s, turn in {turn_s} s: {pay}"
                        );
                    }
                }
            }
        }
        let straight = aquatic_sh_renewal(0.8, 0.005);
        let mut last = still * 0.999;
        for turn_s in [2.0, 4.0, 8.0, 16.0, 32.0] {
            let pay = exchange(|t| {
                let (s, c) = (std::f64::consts::TAU * t / turn_s).sin_cos();
                [0.005 * c, 0.005 * s, 0.0]
            });
            assert!(pay > last && pay < straight, "turn in {turn_s} s");
            last = pay;
        }
    }

    /// A stroke against an edge that cannot be passed goes 2 cm and is put back, again and again.
    /// It must not be paid like travel; a body the current holds at the edge keeps its flow.
    #[test]
    fn swimming_against_an_edge_is_not_travel() {
        const U: f64 = 0.005;
        let pay = |own: f64, current: f64| {
            let mut led = inventory();
            let mut life = life_with(&mut led, &[[1.98, 0.0, -2.0]], 3);
            let env = sea([current, 0.0]);
            let mut sum = 0.0;
            for k in 0..3_200 {
                let o = &mut life.organisms[0];
                let x = o.position[0] + own * DT;
                o.step_boundary_blocked = x > 2.0;
                o.position[0] = if x > 2.0 { 1.98 } else { x };
                o.step_vel_ms = [if x > 2.0 { own - 0.02 / DT } else { own }, 0.0, 0.0];
                life.advance_renewal_means(&env);
                if k >= 640 {
                    life.refresh_renewal_speeds(&env);
                    sum += water_renewal_rel(life.scratch_renewal_u[0]) / 2_560.0;
                }
            }
            sum / water_renewal_rel(0.0)
        };
        let travel = water_renewal_rel(U) / water_renewal_rel(0.0);
        let against = pay(U, 0.0);
        assert!(
            travel > 1.79 && against < 1.25,
            "{against}, travel {travel}"
        );
        assert!((pay(0.0, U) - travel).abs() < 1e-3);
    }

    #[test]
    fn edges_do_not_jump_and_the_mean_stays_valid() {
        let old = settle(300, |_| [0.003, 0.001, -0.002]);
        assert_eq!(old.n, RENEWAL_MEAN_TICKS);
        // Put back from an edge: a false 0.6 m/s that must not enter.
        let back = RenewalMean::next(Some(&old), 1, 7, [-0.6, 0.0, 0.0], Some([-1.0, 0.0]));
        assert_eq!(back, old, "it was not moving towards that edge");
        let back = RenewalMean::next(Some(&old), 1, 7, [-0.6, 0.0, 0.0], Some([1.0, 0.0]));
        assert!(back.v[0].abs() < 1e-15 && back.v[1..] == old.v[1..] && back.n == old.n);
        // Into another cell: new axes, same length, at most one sample away.
        let slip = [-0.004, 0.006, 0.001];
        let over = RenewalMean::next(Some(&old), 1, 8, slip, None);
        assert_eq!(over.cell, 8);
        assert!((over.speed_ms() - old.speed_ms()).abs() <= (norm(slip) + old.speed_ms()) / 128.0);
        // Too fast, or not a number.
        let fast = RenewalMean::next(None, 1, 7, [3.0, 4.0, 0.0], None);
        assert!((fast.speed_ms() - RENEWAL_SPEED_LIMIT_MS).abs() < 1e-15 && fast.is_valid());
        let bad = RenewalMean::next(Some(&old), 1, 7, [f64::NAN, 0.0, 0.0], None);
        assert!(bad.is_valid() && bad.speed_ms() < old.speed_ms());
        let huge = RenewalMean::next(Some(&old), 1, 8, [1e200, -1e200, 0.0], None);
        assert!(huge.is_valid());
        // Put back from an edge in its first tick: at rest, not at the speed of the jump.
        let first = RenewalMean::next(None, 1, 7, [-0.6, 0.0, 0.0], Some([1.0, 0.0]));
        assert!(first.is_valid() && first.speed_ms() == 0.0);
        assert!(!RenewalMean {
            v: [f64::NAN, 0.0, 0.0],
            ..old
        }
        .is_valid());
        assert!(!RenewalMean { n: 0, ..old }.is_valid());
    }

    /// Current, fall and stroke at the same speed relative to the water count the same.
    #[test]
    fn whatever_moves_the_water_counts_the_same() {
        const U: f64 = 0.005;
        let speed_of = |current: [f64; 2], vel: [f64; 3], strokes: bool| -> f64 {
            let mut led = inventory();
            let mut life = life_with(&mut led, &[[0.0, 0.0, -2.0]], 3);
            let env = sea(current);
            for _ in 0..640 {
                let o = &mut life.organisms[0];
                o.step_vel_ms = vel;
                if strokes {
                    o.force = 1.0;
                    o.action_vec[0] = 0.9;
                    o.active_speed_ms = U;
                    o.expr.muscle = 0.4;
                    o.expr.neural = 0.2;
                }
                life.advance_renewal_means(&env);
            }
            life.refresh_renewal_speeds(&env);
            life.scratch_renewal_u[0]
        };
        let current = speed_of([U, 0.0], [0.0; 3], false);
        let fall = speed_of([0.0; 2], [0.0, 0.0, -U], false);
        let stroke = speed_of([0.0; 2], [0.0, U, 0.0], true);
        let pushed = speed_of([0.0; 2], [0.0, U, 0.0], false);
        assert!((current - U).abs() < 1e-12);
        assert!((fall - U).abs() < 1e-12);
        assert_eq!(stroke.to_bits(), pushed.to_bits());
        assert!((stroke - U).abs() < 1e-12);
        // Carried along by the water: no water passes the body.
        assert_eq!(speed_of([U, 0.0], [U, 0.0, 0.0], false), 0.0);
    }

    /// Same slip, one body with strokes and one without: the same income to the last bit, in the
    /// parallel and in the serial path, and every element stays in the books.
    #[test]
    fn income_is_blind_to_strokes_and_the_books_balance() {
        let run = |force: f64, drive: f64, own: f64, slip: f64, serial: bool| {
            let mut led = inventory();
            let mut life = life_with(&mut led, &[[0.0, 0.0, -2.0]; 100], 3);
            life.force_serial_p6_fallback = serial;
            let env = sea([0.0; 2]);
            for o in &mut life.organisms {
                o.step_vel_ms = [slip, 0.0, 0.0];
                o.fluid_slip_ms = slip;
                o.force = force;
                o.action_vec[0] = drive;
                o.active_speed_ms = own;
            }
            life.advance_renewal_means(&env);
            let before = led.totals();
            life.ecology_step_env_inner(8, &mut led, &env, true, false);
            assert_eq!(led.totals(), before);
            assert_eq!(
                led.amount(Pool::Living, Species::Organic),
                life.organic_total()
            );
            let o = &life.organisms[0];
            (life.photo_carbon, o.fixed, o.fix_residue[0].to_bits())
        };
        let income = |r: &(u64, u64, u64)| r.1 as f64 + f64::from_bits(r.2);
        for serial in [false, true] {
            let still = run(0.0, 0.0, 0.0, 0.0, serial);
            assert!(income(&still) > 0.0);
            assert_eq!(
                still,
                run(1.0, 0.9, 0.04, 0.0, serial),
                "a stroke that moves nothing"
            );
            let slow = run(0.0, 0.0, 0.0, 0.008, serial);
            assert_eq!(slow, run(1.0, 0.9, 0.008, 0.008, serial));
            let gain = income(&slow) / income(&still);
            assert!((gain - 2.22).abs() < 0.01, "8 mm/s against rest: {gain}");
        }
        assert_eq!(
            run(0.5, 0.5, 0.01, 0.01, false),
            run(0.5, 0.5, 0.01, 0.01, true)
        );
    }

    #[test]
    fn lying_anchored_and_newborn_bodies_get_the_same_bed_water() {
        let mut led = inventory();
        let mut life = life_with(&mut led, &[[0.0; 3]; 2], 1);
        let env = sea([0.019, 0.0]);
        for (k, o) in life.organisms.iter_mut().enumerate() {
            o.position[2] = env[o.cell].elevation_m + o.root_r_p_fast();
            o.sessile_anchored = k == 1;
            o.step_vel_ms = [0.0; 3];
        }
        life.advance_renewal_means(&env);
        assert_eq!(
            life.renewal_means().len(),
            1,
            "an anchored body needs no entry"
        );
        life.refresh_renewal_speeds(&env);
        let o = &life.organisms[0];
        let e = &env[o.cell];
        let by = bed_water_speed(0.019, o.root_r_p_fast());
        assert!(by > 0.003);
        let born =
            newborn_renewal_speed(e, o.position[2], o.root_r_p_fast(), o.live_density_kg_m3());
        for u in [life.scratch_renewal_u[0], life.scratch_renewal_u[1], born] {
            assert!((u / by - 1.0).abs() < 1e-3, "{u} against {by}");
        }
        // Free in the water a newborn cell falls; at the surface a light one rests.
        let fall = mechanics::terminal_vertical_speed_ms(1040.0, 0.005, e.water_viscosity_pas);
        assert!(fall < -0.01);
        assert_eq!(
            newborn_renewal_speed(e, -2.0, 0.005, 1040.0),
            fall.abs().min(0.05)
        );
        assert_eq!(newborn_renewal_speed(e, -0.005, 0.005, 900.0), 0.0);
        assert!(newborn_renewal_speed(e, -2.0, 0.005, 900.0) > 0.01);
    }

    #[test]
    fn entries_follow_the_bodies_through_any_order() {
        let list: Vec<RenewalMean> = [5u64, 2, 9, 4, 7]
            .iter()
            .map(|&id| RenewalMean {
                id,
                ..settle(1, |_| [0.0; 3])
            })
            .collect();
        let mut known = MeanLookup::new(&list);
        for id in [5, 9, 3, 4, 2, 9, 7, 7] {
            assert_eq!(known.get(id).map(|m| m.id), (id != 3).then_some(id));
        }

        let mut led = inventory();
        let mut life = life_with(&mut led, &[[0.0, 0.0, -2.0]; 6], 3);
        let env = sea([0.0; 2]);
        for o in &mut life.organisms {
            o.step_vel_ms = [o.id as f64 * 1e-3, 0.0, 0.0];
        }
        life.advance_renewal_means(&env);
        life.organisms.reverse();
        life.organisms.remove(2); // id 4
        life.refresh_renewal_speeds(&env);
        for (o, u) in life.organisms.iter().zip(&life.scratch_renewal_u) {
            assert!((u - o.id as f64 * 1e-3).abs() < 1e-15, "body {}: {u}", o.id);
        }
        life.advance_renewal_means(&env);
        assert_eq!(
            life.renewal_means()
                .iter()
                .map(|m| (m.id, m.n))
                .collect::<Vec<_>>(),
            [(6, 2), (5, 2), (3, 2), (2, 2), (1, 2)]
        );
    }

    #[test]
    fn switch_keeps_the_known_velocities_and_ends_cleanly() {
        let mut led = inventory();
        let mut life = life_with(&mut led, &[[0.0, 0.0, -2.0]], 3);
        life.advance_renewal_means(&sea([0.004, 0.0]));
        let known = life.renewal_means().to_vec();
        assert_eq!(known.len(), 1);
        let mut s = life.physics_switches();
        assert_eq!(s, PhysicsProfile::V21R3.switches());
        s.mutation_rate = 0.2;
        life.set_physics_switches(&s);
        assert_eq!(life.renewal_means(), &known[..]);
        life.set_physics_switches(&PhysicsProfile::V21R2.switches());
        assert_eq!(life.sh_transport, ShTransport::NoFlow);
        life.advance_renewal_means(&sea([0.004, 0.0]));
        assert!(life.renewal_means().is_empty() && !life.surface_lid_on());
        life.set_physics_switches(&PhysicsProfile::V21Base.switches());
        assert_eq!(life.sh_transport, ShTransport::LinearSlip);
    }

    /// The first two modes are the byte of the old flag; the third is refused by a reader of it.
    #[test]
    fn stored_modes_match_the_old_flag() {
        #[derive(Serialize, Deserialize, Debug, PartialEq)]
        struct Old(u64, bool, Vec<u32>);
        #[derive(Serialize, Deserialize, Debug, PartialEq)]
        struct New(u64, ShTransport, Vec<u32>);
        for flag in [false, true] {
            let old = bincode::serialize(&Old(7, flag, vec![1, 2])).unwrap();
            let new = New(7, ShTransport::from_flag(flag), vec![1, 2]);
            assert_eq!(old, bincode::serialize(&new).unwrap());
            assert_eq!(bincode::deserialize::<New>(&old).unwrap(), new);
        }
        let on = New(
            7,
            ShTransport::WaterRenewal(vec![settle(9, |t| [t * 1e-3, -0.0, 2e-3])]),
            vec![1, 2],
        );
        let bytes = bincode::serialize(&on).unwrap();
        assert_eq!(bincode::deserialize::<New>(&bytes).unwrap(), on);
        assert!(bincode::deserialize::<Old>(&bytes).is_err());
        let mut bad = bytes;
        bad[8] = 3;
        assert!(bincode::deserialize::<New>(&bad).is_err());
    }

    #[test]
    fn neutral_particles_stay_evenly_spread_under_the_lid() {
        // Same quadrature as the test of the bed layer. A 0.4 m column that ends at the surface.
        const NZ: usize = 400;
        const NR: usize = 32;
        const BINS: usize = 8;
        let (lo, hi) = (-0.4f64, 0.0f64);
        let mut bins = [0.0f64; BINS];
        for iz in 0..NZ {
            // The bed is far below, so only the lid shapes the mixing.
            let z0 = lo + (hi - lo) * (iz as f64 + 0.5) / NZ as f64;
            for ir in 0..NR {
                let r = (ir as f64 + 0.5) / NR as f64;
                let z1 = visser_vertical_mix_step_lid(z0, -9.0, hi, 0.0, 0.2, DT, r, Some(hi));
                // Mirror at the open lower end of the column.
                let z1 = if z1 < lo { 2.0 * lo - z1 } else { z1 };
                let b = ((z1 - lo) / (hi - lo) * BINS as f64) as usize;
                bins[b.min(BINS - 1)] += BINS as f64 / (NZ * NR) as f64;
            }
        }
        for (b, n) in bins.iter().enumerate() {
            assert!((n - 1.0).abs() < 0.01, "bin {b}: {n}");
        }
    }

    #[test]
    fn lid_stops_mixing_at_the_surface_only() {
        let (dz, r) = ([0.0, 0.01], [0.008, 0.006]);
        let lid = -0.016; // the upper node touches the surface
        for ru in [0.0, 0.3, 0.9999] {
            let step =
                |z: f64, l| visser_vertical_mix_step_lid(z, -3.0, lid, 0.0, 0.05, 0.25, ru, l);
            let near = |z: f64, l| {
                visser_vertical_mix_step_interface_lid(
                    z, -3.0, 0.008, 0.0, 0.05, 0.015, ru, &dz, &r, l,
                )
            };
            assert_eq!(step(lid, Some(lid)), lid);
            for z in [lid, lid + 0.004, 0.0] {
                assert_eq!(near(z, Some(lid)), z);
            }
            for z in [lid - 0.01, lid - 0.1] {
                assert!((step(z, Some(lid)) - z).abs() < (step(z, None) - z).abs());
                assert_ne!(near(z, Some(lid)), near(z, None));
            }
            for z in [lid - 0.6, -2.0, -2.9] {
                assert_eq!(step(z, Some(lid)).to_bits(), step(z, None).to_bits());
                assert_eq!(near(z, Some(lid)).to_bits(), near(z, None).to_bits());
            }
            // Without a lid the old functions.
            let z = lid - 0.05;
            let old = visser_vertical_mix_step(z, -3.0, lid, 0.0, 0.05, 0.25, ru);
            assert_eq!(step(z, None).to_bits(), old.to_bits());
            let old =
                visser_vertical_mix_step_interface(z, -3.0, 0.008, 0.0, 0.05, 0.015, ru, &dz, &r);
            assert_eq!(near(z, None).to_bits(), old.to_bits());
        }
    }

    /// Bodies lighter than water in a sheared current: under the lid they rest at the surface,
    /// without it the mixing keeps pushing them down and the way back up counts as flow.
    #[test]
    fn floating_bodies_rest_at_the_surface() {
        let slip = |profile: PhysicsProfile, lid: bool| -> f64 {
            let mut led = inventory();
            let at: Vec<[f64; 3]> = (0..24)
                .map(|k| [0.1 * f64::from(k) - 1.2, 0.0, -0.05])
                .collect();
            let mut life = life_with(&mut led, &at, 1);
            life.set_physics_switches(&profile.switches());
            life.surface_lid_only_diag = lid;
            let mut env = sea([0.0; 2]);
            for (k, e) in env.iter_mut().enumerate() {
                e.current_uv = if k % 2 == 0 {
                    [0.02, 0.0]
                } else {
                    [-0.02, 0.01]
                };
            }
            let mut all = Vec::new();
            for tick in 1..=640u64 {
                // Growth would turn the tissue back into what the genome asks for.
                for o in &mut life.organisms {
                    for n in &mut o.graph.nodes {
                        n.mineral = 0.0;
                        n.tissue = [0.0; 11];
                        n.tissue[development::tissue::LIPID] = 0.1;
                        n.tissue[development::tissue::HYDRO] = 0.9;
                    }
                    o.refresh_biomech_cache();
                    assert!((o.live_density_kg_m3() - 1008.5).abs() < 0.1);
                }
                life.tick_with_env(tick, &mut led, &env);
                if tick > 256 {
                    all.extend(life.organisms.iter().map(|o| o.fluid_slip_ms));
                }
            }
            all.sort_unstable_by(f64::total_cmp);
            assert!(all.len() > 384 * 12, "{} samples", all.len());
            all[all.len() / 2]
        };
        let (with, alone) = (
            slip(PhysicsProfile::V21R3, false),
            slip(PhysicsProfile::V21R2, true),
        );
        let without = slip(PhysicsProfile::V21R2, false);
        assert!(with < 0.002 && alone < 0.002, "median slip {with}, {alone}");
        assert!(without > 0.02, "without the lid {without}");
    }
}
