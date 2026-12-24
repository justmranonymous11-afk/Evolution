//! Record of the physics a world runs with, written into every report this binary saves.
//! Everything is read back from the world, never copied from the command line.
use serde_json::{json, Value};
use sim_world::World;

/// Name of the profile the world is on, or `custom` when explicit switches or an older file
/// leave it on none of them.
pub fn profile_name(w: &World) -> &'static str {
    w.matching_physics_profile().map_or("custom", |p| p.name())
}

pub fn physics_json(w: &World) -> Value {
    json!({
        "profile": profile_name(w),
        "switches": w.life.physics_switches(),
        "mutations_enabled": w.life.mutations_enabled,
        "photon_ratio": w.life.photon_ratio,
        "strain_cap": w.patho.arena.effective_cap(),
        "strain_phase2_threshold": w.patho.arena.effective_phase2_threshold(),
    })
}

/// One sentence for checkpoint manifests, whose entries carry only free text.
pub fn physics_sentence(w: &World) -> String {
    format!(
        "Physics profile {}, photon ratio {}, strain cap {}.",
        profile_name(w),
        w.life.photon_ratio,
        w.patho.arena.effective_cap()
    )
}
