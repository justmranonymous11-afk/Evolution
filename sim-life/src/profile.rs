//! Named physics profiles. One profile fixes every new-physics switch and the viral strain
//! arena limits, so worlds, the server, the benchmark fixture and the gate score cannot
//! drift apart. `sim_world::World::apply_physics_profile` is the only place one is applied.
use crate::{Life, DEFAULT_P2_SPATIAL_EPS};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Default profile of `World::new`, the server, the benchmark fixture and every command.
pub const PRODUCTION_PROFILE: PhysicsProfile = PhysicsProfile::V21Base;

/// Photon ratio every profile starts from; `calibrate-ecology` and `--photon-ratio` replace it.
pub const PROFILE_PHOTON_RATIO: f64 = 4.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PhysicsProfile {
    /// `Life::apply_candidate_v21_defaults()` with the protocol strain cap (4,096).
    #[serde(rename = "v21-base")]
    V21Base,
    /// `v21-base` switches with a 16,384-strain arena.
    #[serde(rename = "v21-base-16k")]
    V21Base16k,
    /// Newest pilot physics: optical, settled-chemistry and funded-actuation switches on,
    /// same-layer PAR off, 16,384-strain arena.
    #[serde(rename = "v21-r2")]
    V21R2,
    /// `v21-r2` with water renewal at the body surface (experiment 5.3): uptake follows the
    /// lasting speed of the water past a body, whatever moves it.
    #[serde(rename = "v21-r3")]
    V21R3,
}

/// Every physics switch a profile sets. Energy level (`photon_ratio`) is kept apart because
/// calibration chooses it per world.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsSwitches {
    pub mutation_rate: f64,
    pub detritus_ratio: f64,
    pub enable_intralocus_recomb: bool,
    pub disable_p1_interface_mix: bool,
    pub p2_spatial_eps: f64,
    pub disable_p3_mass_action_bed: bool,
    pub disable_optical_relief: bool,
    pub use_projected_area_optical: bool,
    pub enable_f2_same_layer_par: bool,
    pub use_swept_contact_predation: bool,
    pub use_non_interpenetrating_birth: bool,
    pub use_age_expenditure_senescence: bool,
    pub use_stock_dependent_sediment: bool,
    pub use_unified_feeding_kernel: bool,
    pub use_energetic_germination: bool,
    pub use_prepaid_stroke_escrow: bool,
    pub use_settled_interoception: bool,
    pub disable_sh_linear_slip: bool,
    pub use_physical_modal_admission: bool,
    pub disable_fixed_rollout_candidates: bool,
    pub use_funded_target_slew: bool,
    /// Replaces both other uptake modes; `disable_sh_linear_slip` then reads true. Left out of
    /// JSON while off, so records of worlds without it stay as they were.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub use_water_renewal: bool,
}

const V21_BASE_SWITCHES: PhysicsSwitches = PhysicsSwitches {
    mutation_rate: 0.05,
    detritus_ratio: 28.0,
    enable_intralocus_recomb: true,
    disable_p1_interface_mix: false,
    p2_spatial_eps: DEFAULT_P2_SPATIAL_EPS,
    disable_p3_mass_action_bed: false,
    disable_optical_relief: false,
    use_projected_area_optical: false,
    enable_f2_same_layer_par: false,
    use_swept_contact_predation: true,
    use_non_interpenetrating_birth: true,
    use_age_expenditure_senescence: true,
    use_stock_dependent_sediment: true,
    use_unified_feeding_kernel: true,
    use_energetic_germination: true,
    use_prepaid_stroke_escrow: true,
    use_settled_interoception: false,
    disable_sh_linear_slip: false,
    use_physical_modal_admission: false,
    disable_fixed_rollout_candidates: false,
    use_funded_target_slew: false,
    use_water_renewal: false,
};

impl PhysicsProfile {
    pub const ALL: [Self; 4] = [Self::V21Base, Self::V21Base16k, Self::V21R2, Self::V21R3];

    pub const fn name(self) -> &'static str {
        match self {
            Self::V21Base => "v21-base",
            Self::V21Base16k => "v21-base-16k",
            Self::V21R2 => "v21-r2",
            Self::V21R3 => "v21-r3",
        }
    }

    pub const fn switches(self) -> PhysicsSwitches {
        match self {
            Self::V21Base | Self::V21Base16k => V21_BASE_SWITCHES,
            Self::V21R2 => PhysicsSwitches {
                disable_optical_relief: true,
                use_projected_area_optical: true,
                enable_f2_same_layer_par: false,
                use_settled_interoception: true,
                disable_sh_linear_slip: true,
                use_physical_modal_admission: true,
                disable_fixed_rollout_candidates: true,
                use_funded_target_slew: true,
                ..V21_BASE_SWITCHES
            },
            Self::V21R3 => PhysicsSwitches {
                use_water_renewal: true,
                ..Self::V21R2.switches()
            },
        }
    }

    /// Strain arena `(cap, phase-2 prune threshold)` overrides. `(0, 0)` keeps the protocol
    /// limits (4,096 / 2,048).
    pub const fn strain_arena_overrides(self) -> (usize, usize) {
        match self {
            Self::V21Base => (0, 0),
            Self::V21Base16k | Self::V21R2 | Self::V21R3 => (16_384, 2_048),
        }
    }
}

impl fmt::Display for PhysicsProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for PhysicsProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|p| p.name() == s)
            .ok_or_else(|| {
                let names = Self::ALL.map(Self::name).join(", ");
                format!("unknown physics profile '{s}' (expected one of: {names})")
            })
    }
}

impl Life {
    /// Switches currently in force, read from the state itself.
    pub fn physics_switches(&self) -> PhysicsSwitches {
        PhysicsSwitches {
            mutation_rate: self.mutation_rate,
            detritus_ratio: self.detritus_ratio,
            enable_intralocus_recomb: self.enable_intralocus_recomb,
            disable_p1_interface_mix: self.disable_p1_interface_mix,
            p2_spatial_eps: self.effective_p2_spatial_eps(),
            disable_p3_mass_action_bed: self.disable_p3_mass_action_bed,
            disable_optical_relief: self.disable_optical_relief,
            use_projected_area_optical: self.use_projected_area_optical,
            enable_f2_same_layer_par: self.enable_f2_same_layer_par,
            use_swept_contact_predation: self.use_swept_contact_predation,
            use_non_interpenetrating_birth: self.use_non_interpenetrating_birth,
            use_age_expenditure_senescence: self.use_age_expenditure_senescence,
            use_stock_dependent_sediment: self.use_stock_dependent_sediment,
            use_unified_feeding_kernel: self.use_unified_feeding_kernel,
            use_energetic_germination: self.use_energetic_germination,
            use_prepaid_stroke_escrow: self.use_prepaid_stroke_escrow,
            use_settled_interoception: self.use_settled_interoception,
            disable_sh_linear_slip: self.disable_sh_linear_slip(),
            use_physical_modal_admission: self.use_physical_modal_admission,
            disable_fixed_rollout_candidates: self.disable_fixed_rollout_candidates,
            use_funded_target_slew: self.use_funded_target_slew,
            use_water_renewal: self.water_renewal_on(),
        }
    }

    /// Sets every switch through the existing setters, which also reset the caches they own.
    pub fn set_physics_switches(&mut self, s: &PhysicsSwitches) {
        self.set_optical_modes(
            s.disable_optical_relief,
            s.use_projected_area_optical,
            s.enable_f2_same_layer_par,
        );
        self.set_predation_birth_modes(
            s.use_swept_contact_predation,
            s.use_non_interpenetrating_birth,
        );
        self.set_stage_c_modes(
            s.use_age_expenditure_senescence,
            s.use_stock_dependent_sediment,
        );
        self.set_v21_biophysical_modes(s.use_unified_feeding_kernel, s.use_energetic_germination);
        self.set_prepaid_stroke_escrow(s.use_prepaid_stroke_escrow);
        // `set_r2_modes` ends water renewal; the lasting velocities survive when it stays on.
        let renewal = s.use_water_renewal.then(|| {
            self.set_water_renewal(true);
            std::mem::take(&mut self.sh_transport)
        });
        self.set_r2_modes(
            s.use_settled_interoception,
            s.disable_sh_linear_slip,
            s.use_physical_modal_admission,
            s.disable_fixed_rollout_candidates,
            s.use_funded_target_slew,
        );
        if let Some(renewal) = renewal {
            self.sh_transport = renewal;
        }
        self.enable_intralocus_recomb = s.enable_intralocus_recomb;
        self.disable_p1_interface_mix = s.disable_p1_interface_mix;
        self.disable_p3_mass_action_bed = s.disable_p3_mass_action_bed;
        self.set_p2_spatial_eps(s.p2_spatial_eps);
        self.detritus_ratio = s.detritus_ratio;
        self.mutation_rate = s.mutation_rate;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_parse_print_and_serialize_the_same() {
        for p in PhysicsProfile::ALL {
            assert_eq!(p.name().parse::<PhysicsProfile>(), Ok(p));
            assert_eq!(p.to_string(), p.name());
        }
        let err = "v21".parse::<PhysicsProfile>().unwrap_err();
        assert!(err.contains("v21-base, v21-base-16k, v21-r2, v21-r3"), "{err}");
    }
}
