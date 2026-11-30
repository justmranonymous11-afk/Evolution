//! Confocal antibody-probe microscopy evaluator producing wire-ready
//! `protocol::wire::MicroscopyPacket` payloads.

use crate::affinity::{is_self_reactive, memory_affinity};
use crate::host::HostPathoState;
use crate::strain::StrainArena;
use protocol::wire::{MicroVoxelWire, MicroscopyPacket};

/// Lightweight host body-node descriptor passed into confocal microscopy evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostNodeSample {
    pub pos_local: [f32; 3],
    pub radius_m: f32,
    pub tissue_density: f32,
}

impl Default for HostNodeSample {
    fn default() -> Self {
        Self {
            pos_local: [0.0, 0.0, 0.0],
            radius_m: 0.05,
            tissue_density: 1.0,
        }
    }
}

#[inline]
fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// Evaluates fluorescent signal intensity for an antibody `probe` against a voxel's
/// `(strain_id, key, load)` inventory:
/// `F(probe) = sum(load * memory_affinity(probe, key))`.
pub fn probe_fluorescence(probe: u64, loads: &[(u32, u64, f32)]) -> f64 {
    loads
        .iter()
        .map(|&(_sid, key, load)| {
            let l = if load.is_finite() && load > 0.0 {
                load as f64
            } else {
                0.0
            };
            l * memory_affinity(probe, key)
        })
        .sum()
}

/// Sums `(probe_a_fluorescence, probe_b_fluorescence)` across all voxels of a `MicroscopyPacket`.
pub fn packet_probe_totals(packet: &MicroscopyPacket) -> (f64, f64) {
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for v in &packet.voxels {
        sum_a += probe_fluorescence(packet.probe_a, &v.loads);
        sum_b += probe_fluorescence(packet.probe_b, &v.loads);
    }
    (sum_a, sum_b)
}

/// Builds a wire-protocol `MicroscopyPacket` (up to 64 voxels, up to 8 strain loads per voxel)
/// showing DAPI tissue density, Cy5 immune effector infiltration (including autoimmune hotspots),
/// and exact per-strain `(strain_id, key, load)` spatial distribution.
pub fn build_microscopy_packet(
    host_id: u64,
    self_tag: u64,
    nodes: &[HostNodeSample],
    host_state: &HostPathoState,
    arena: &StrainArena,
    probe_a: u64,
    probe_b: u64,
) -> MicroscopyPacket {
    let default_node = [HostNodeSample::default()];
    let active_nodes = if nodes.is_empty() {
        &default_node[..]
    } else {
        &nodes[..nodes.len().min(64)]
    };
    let nv = active_nodes.len();

    // Base volume weight per voxel (guaranteed strictly positive).
    let base_weights: Vec<f64> = active_nodes
        .iter()
        .map(|n| {
            let r = sanitize_f32(n.radius_m, 0.05).max(1e-3) as f64;
            let d = sanitize_f32(n.tissue_density, 1.0).max(0.05) as f64;
            r * r * r * d
        })
        .collect();

    // Active strain loads on this host, sorted deterministically by strain_id.
    let mut host_strains: Vec<(u32, u64, f64)> = host_state
        .infections
        .iter()
        .filter_map(|opt| {
            let inf = (*opt)?;
            if inf.load_umol <= 0 {
                return None;
            }
            let key = arena.get(inf.strain_id)?.key;
            Some((inf.strain_id, key, inf.load_umol as f64))
        })
        .collect();
    host_strains.sort_by_key(|&(sid, _, _)| sid);
    host_strains.truncate(8);

    // Compute baseline autoimmune Cy5 signal if any active memory slot is self-reactive.
    let mut autoimmune_cy5 = 0.0f64;
    if host_state.immune_enabled {
        for s in 0..host_state.memory.len() {
            let str_w = host_state.memory_strength[s];
            if str_w > 0.0 && is_self_reactive(host_state.memory[s], self_tag) {
                autoimmune_cy5 += (str_w as f64) * 1.5;
            }
        }
    }

    // Spatial distribution of each infection across host voxels using deterministic tropism weights.
    let mut voxel_loads: Vec<Vec<(u32, u64, f32)>> = vec![Vec::new(); nv];
    for &(sid, key, total_load) in &host_strains {
        let mut weights = Vec::with_capacity(nv);
        let mut w_sum = 0.0f64;
        for (i, &bw) in base_weights.iter().enumerate() {
            // Deterministic spatial tropism modulation in [0.35, 1.65] so distinct strains
            // localize naturally across distinct anatomical nodes while summing to exact load.
            let h = protocol::draw(0xC04F_0CA1, u64::from(sid), host_id, i as u64);
            let frac = ((h & 0xFFFF) as f64) / 65_535.0;
            let tropism = 0.35 + 1.30 * frac;
            let w = bw * tropism;
            weights.push(w);
            w_sum += w;
        }
        let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 / (nv as f64) };
        for (i, &w) in weights.iter().enumerate() {
            let local_load = sanitize_f32((total_load * w * inv_w) as f32, 0.0).max(0.0);
            if local_load > 0.0 {
                voxel_loads[i].push((sid, key, local_load));
            }
        }
    }

    let inv = sanitize_f32(host_state.immune_investment, 0.5).clamp(0.0, 1.0) as f64;
    let mut voxels = Vec::with_capacity(nv);
    for (i, node) in active_nodes.iter().enumerate() {
        let pos_local = [
            sanitize_f32(node.pos_local[0], 0.0),
            sanitize_f32(node.pos_local[1], 0.0),
            sanitize_f32(node.pos_local[2], 0.0),
        ];
        let radius_m = sanitize_f32(node.radius_m, 0.05).max(1e-4);
        let dapi_tissue = sanitize_f32(node.tissue_density, 1.0).max(0.0);

        // Cy5 immune effector infiltration responds to local matched-memory antigen + autoimmunity.
        let mut cy5 = if host_state.immune_enabled {
            0.05 * inv + autoimmune_cy5
        } else {
            0.0
        };
        if host_state.immune_enabled {
            for &(_sid, key, local_load) in &voxel_loads[i] {
                let mem_boost = host_state
                    .best_memory_match(key)
                    .map_or(0.15, |(_, eff)| 0.35 + 1.2 * eff);
                cy5 += (local_load as f64) * 0.08 * inv * mem_boost;
            }
        }

        voxels.push(MicroVoxelWire {
            pos_local,
            radius_m,
            dapi_tissue,
            cy5_immune: sanitize_f32(cy5 as f32, 0.0).max(0.0),
            loads: std::mem::take(&mut voxel_loads[i]),
        });
    }

    MicroscopyPacket {
        host_id,
        probe_a,
        probe_b,
        self_tag,
        memory_slots: host_state.memory,
        voxels,
    }
}
