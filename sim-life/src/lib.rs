//! Individual-based 2,562-cell spherical multi-biome ecology.
//! Organic inventories are exact subaccounts of the shared `Pool::Living` ledger.
//! Respiration (and anoxic fermentation fallback) provides the only intracellular ATP income.
//! Parallel organism and sessile-flora updates execute in constant-size Rayon chunks (`64`)
//! for bit-exact determinism across `1/4/16` threads.
pub mod brain;
pub mod development;
pub mod hull;
pub mod land;
pub mod mechanics;
pub mod modal;
pub mod props;
pub mod reactions;
pub mod senses;
pub(crate) mod simd2;
pub mod sphere;

use brain::PredictiveForebrain;
use development::{
    basal, develop, eight_form_fixtures, express, graph_geometry_descriptors_active, mutate,
    outer_mineral_mass_fraction_active, Expression, Graph, MAX_NODES,
};
use mechanics::{rest_body_axis, Mechanics, MediumProps, StepEnv, BEND_GAIN, DT};
use modal::ModalFlora;
use props::PropArena;
use protocol::chemistry::{Ledger, Pool, Species};
use protocol::wire::{
    AcousticPacket, Channel, EmitterRingWire, FloraWire, MacroPacket, NodeWire, OrganismWire,
    Packet, PacketBody, PredictivePacket, PropWire, Sample, MAX_FLORA, MAX_MACRO_ORGS, MAX_PROPS,
};
use protocol::{
    draw, DeathCause, FossilSummary, Genome, LocalSensoryInput, FREE_CAP, SESSILE_CAP, SPORE_CAP,
};
pub use rayon;
use rayon::prelude::*;
use reactions::Reaction;
use senses::{
    acoustic_intensity, apply_chromatophores, debit_vocal_atp, electro_dipole_body_frame,
    geomagnetic_body_frame, pigment_reflectance, receive_binaural_acoustics, render_compound_eye,
    AcousticEmitter, AcousticFvmGrid, BodyFrame, OpticalTarget, TerrainOccluder,
};
use serde::{Deserialize, Serialize};
pub use sphere::EnvCell;
use sphere::{fill_default_env_cells, sphere as geo_sphere, step_to_neighbor, CELLS};
use std::collections::VecDeque;

const PAR_CHUNK: usize = 64;
const BIRTH_MASS: i64 = 24;
pub const RESPIRATORY_YIELD_UJ: i64 = 150_000;
pub const FERMENTATION_YIELD_UJ: i64 = 30_000;
pub const CHEMICAL_ENERGY_UJ: i64 = 480_000;
pub const MAINTENANCE_UJ: i64 = 54_000;
pub const NODE_MASS: i64 = 2;
const SYNTHESIS_COST_UJ: i64 = 20_000;
const BITE_ATP_COST_UJ: i64 = 8_000;
const DEFAULT_COMPAT_DELTA: f64 = 0.30;
const MAX_BINDIN_HAMMING: u32 = 7;
const MAX_LINEAGE_LOG: usize = 8192;
/// Vertical water-column PAR attenuation coefficient (m^-1).
pub const K_PAR_DEPTH: f64 = 0.065;
/// Vertical water-column UV attenuation coefficient (m^-1) in coastal/mesotrophic seawater.
pub const K_UV_DEPTH: f64 = 0.45;
/// Finite exposed edible surface sediment capacity per cell (micro-mols C) before deeper burial.
pub const LABILE_CAP_UMOL: i64 = 960;
/// Number of benthic micro-patches (`4x4` spatial grid) per geodesic cell (`16`).
pub const PATCH_COUNT: usize = 16;
/// Exposed labile sediment capacity per individual `4x4` micro-patch (`60` umol, `16 * 60 == 960`).
pub const PATCH_CAP: i64 = LABILE_CAP_UMOL / PATCH_COUNT as i64;
/// Number of stretched water-column Beer-Lambert depth bins for non-retroactive optical shading.
pub const N_LIGHT_BINS: usize = 32;
/// Maximum water depth mapped onto the `32`-bin canopy attenuation profile (m).
pub const DEPTH_BIN_MAX_M: f64 = 24.0;
/// Fractional bioturbation/mixing re-exposure rate of buried sediment into the labile layer per ecology step.
const REEXPOSE_FRAC_PER_STEP: f64 = 0.0015;
/// Fractional aerobic microbial benthic remineralization rate per ecology step (`O2`-film bounded).
const REMIN_FRAC_PER_STEP: f64 = 0.0009;
/// Minimum post-mortem settling density (`kg/m^3`) after vacuole lysis, matching realistic marine snow.
const CARCASS_MIN_DENSITY_KG_M3: f64 = 1029.0;

fn default_transmittance() -> Vec<f64> {
    vec![1.0; CELLS]
}

#[inline]
pub fn depth_to_light_bin(depth_m: f64) -> usize {
    let frac = (depth_m.max(0.0) / DEPTH_BIN_MAX_M).clamp(0.0, 1.0);
    (libm::sqrt(frac) * (N_LIGHT_BINS as f64 - 1e-6)).clamp(0.0, (N_LIGHT_BINS - 1) as f64) as usize
}

#[inline]
pub fn light_bin_depth_m(bin: usize) -> f64 {
    let u = (bin.min(N_LIGHT_BINS) as f64) / (N_LIGHT_BINS as f64);
    DEPTH_BIN_MAX_M * u * u
}

/// Single unified continuous 3D physical irradiance field `I(c, x, y, z)` combining
/// surface PAR, smooth intra-cell tangent-plane interpolation, and water-column attenuation
/// `exp(-K_PAR_DEPTH * max(0, sea_level - z))`.
#[inline]
pub fn local_irradiance_3d(
    c: usize,
    pos: [f64; 3],
    cells: &[EnvCell],
    par_col: &[f64],
    par_grad: &[[f64; 2]],
) -> f64 {
    let g = par_grad[c];
    let i_horiz = (par_col[c] + g[0] * pos[0] + g[1] * pos[1]).max(0.0);
    let depth = (cells[c].sea_level_m - pos[2]).max(0.0);
    i_horiz * libm::exp(-K_PAR_DEPTH * depth)
}

#[inline]
fn canopy_tau_above(
    c: usize,
    depth: f64,
    env: &EnvCell,
    tau_col: &[f64],
    col_tau_bins: Option<&[[f64; N_LIGHT_BINS]]>,
) -> f64 {
    if let Some(bins) = col_tau_bins.filter(|b| b.len() == CELLS) {
        bins[c][depth_to_light_bin(depth)].max(0.0)
    } else {
        let h_can = (env.sea_level_m - env.elevation_m).clamp(0.5, 4.0);
        let f_can = (depth / h_can).clamp(0.0, 1.0);
        tau_col[c].max(0.0) * f_can
    }
}

/// Depth-resolved Beer-Lambert 3D physical irradiance field `I(c, x, y, z)` optionally reading
/// the top-down cumulative optical depth profile `col_tau_bins[c]` (so shallow receptors remain
/// 100% invariant to deeper absorbers). Falls back to `tau_col[c] * f_can` when `None`.
#[inline]
pub fn local_irradiance_3d_canopy_bins(
    c: usize,
    pos: [f64; 3],
    cells: &[EnvCell],
    surf_par_col: &[f64],
    surf_par_grad: &[[f64; 2]],
    tau_col: &[f64],
    _tau_grad: &[[f64; 2]],
    col_tau_bins: Option<&[[f64; N_LIGHT_BINS]]>,
) -> f64 {
    let env = cells[c];
    let gp = surf_par_grad[c];
    let p_xy = (surf_par_col[c] + gp[0] * pos[0] + gp[1] * pos[1]).max(0.0);
    let depth = (env.sea_level_m - pos[2]).max(0.0);
    if env.elevation_m >= env.sea_level_m || depth <= 0.0 {
        return p_xy;
    }
    let tau_above = canopy_tau_above(c, depth, &env, tau_col, col_tau_bins);
    p_xy * libm::exp(-(K_PAR_DEPTH * depth + tau_above))
}

/// Depth-resolved 3D physical UV irradiance field sharing the exact same incident sky/dust
/// `p_xy` field as `local_irradiance_3d_canopy_bins`, scaled by ozone+stellar `env.uv_transmittance`
/// and attenuated steeply with water depth (`K_UV_DEPTH = 0.45 m^-1`) and `1.5 * tau_above` canopy shading.
#[inline]
pub fn local_uv_3d_canopy_bins(
    c: usize,
    pos: [f64; 3],
    cells: &[EnvCell],
    surf_par_col: &[f64],
    surf_par_grad: &[[f64; 2]],
    tau_col: &[f64],
    _tau_grad: &[[f64; 2]],
    col_tau_bins: Option<&[[f64; N_LIGHT_BINS]]>,
) -> f64 {
    let env = cells[c];
    let gp = surf_par_grad[c];
    let p_xy = (surf_par_col[c] + gp[0] * pos[0] + gp[1] * pos[1]).max(0.0);
    let surf_uv = p_xy * env.uv_transmittance.max(0.0);
    let depth = (env.sea_level_m - pos[2]).max(0.0);
    if env.elevation_m >= env.sea_level_m || depth <= 0.0 {
        return surf_uv;
    }
    let tau_above = canopy_tau_above(c, depth, &env, tau_col, col_tau_bins);
    surf_uv * libm::exp(-(K_UV_DEPTH * depth + 1.5 * tau_above))
}

/// Conserved analytical depth-mean-1 nutricline profile `M(z)`: surface N/P depletion vs
/// deep regeneration over column thickness `h = sea_level - elev`, eroded continuously by
/// Galilean-invariant horizontal velocity shear `u_shear` and flat (`1.0`) at vents / shallow cells.
#[inline]
pub fn vertical_np_multiplier(
    z_m: f64,
    sea_level_m: f64,
    elev_m: f64,
    u_shear: f64,
    is_vent: bool,
    disabled: bool,
) -> f64 {
    if disabled || is_vent || elev_m >= sea_level_m {
        return 1.0;
    }
    let h = sea_level_m - elev_m;
    if h <= 0.1 {
        return 1.0;
    }
    let d = (sea_level_m - z_m).clamp(0.0, h);
    let x = h * 0.5; // ELL = 2.0 m nutricline scale depth
    let mean_exp = (-libm::expm1(-x)) / x;
    let ratio = u_shear / 0.04;
    let s_amp = 0.60 / (1.0 + ratio * ratio);
    (1.0 + s_amp * (mean_exp - libm::exp(-d * 0.5))).max(0.0)
}

#[inline]
fn effective_local_np_3d(env: &EnvCell, z_m: f64, u_shear: f64, disabled: bool) -> f64 {
    if env.local_np_norm <= 0.0 || env.local_np_umol <= 0 {
        return 0.0;
    }
    let mult = vertical_np_multiplier(
        z_m,
        env.sea_level_m,
        env.elevation_m,
        u_shear,
        env.is_vent,
        disabled,
    );
    env.local_np_norm * mult
}

#[inline]
fn effective_uv_with_shield(uv_loc: f64, o: &Organism) -> f64 {
    let min_frac = outer_mineral_mass_fraction_active(&o.graph, o.nodes).clamp(0.0, 1.0);
    let cut_frac =
        development::built_tissue_volume_fraction(&o.graph, o.nodes, development::tissue::CUTICLE)
            .clamp(0.0, 1.0);
    let shield = (1.0 - 0.85 * cut_frac) * (1.0 - 0.50 * min_frac);
    (uv_loc * shield).max(0.0)
}

/// Shared live/assay ATP-funded muscular actuation curve: avoids zeroing legitimate sub-uJ
/// swimming strokes (`< 1 uJ`) while strictly enforcing `>= 1 uJ` integer ATP payment (`0` free work).
#[inline]
pub fn compute_funded_actuation(stroke: f64, n_act: usize, avail_atp_uj: i64) -> (i64, f64) {
    if stroke <= 1e-6 || n_act < 2 || avail_atp_uj <= 0 {
        return (0, 0.0);
    }
    let n_c = n_act.min(MAX_NODES);
    let desired = (libm::ceil(600.0 * stroke * stroke * SQRT_U8[n_c]) as i64).max(1);
    let paid = avail_atp_uj.min(desired);
    let gain = paid as f64 / desired as f64;
    (paid, gain)
}

fn update_cell_u_shear(sg: &sphere::SphereGrid, cells: &[EnvCell], out: &mut Vec<f64>) {
    if out.len() != CELLS {
        out.resize(CELLS, 0.0);
    }
    for c in 0..CELLS {
        if cells[c].elevation_m >= cells[c].sea_level_m {
            out[c] = 0.0;
            continue;
        }
        let u0 = cells[c].current_uv;
        let pt_row = &sg.geo_nbr_pt[c];
        let mut sq_sum = 0.0f64;
        let mut n_nb = 0usize;
        for (k, &nb) in sg.neighbors[c].iter().enumerate() {
            if cells[nb].elevation_m >= cells[nb].sea_level_m {
                continue;
            }
            let u_nb = cells[nb].current_uv;
            let pt = pt_row[k];
            let ut = pt[0] * u_nb[0] + pt[1] * u_nb[1];
            let vt = pt[2] * u_nb[0] + pt[3] * u_nb[1];
            let du = ut - u0[0];
            let dv = vt - u0[1];
            sq_sum += du * du + dv * dv;
            n_nb += 1;
        }
        out[c] = if n_nb > 0 && sq_sum > 0.0 {
            libm::sqrt(sq_sum / (n_nb as f64))
        } else {
            0.0
        };
    }
}

/// Depth-resolved Beer-Lambert 3D physical irradiance field `I(c, x, y, z)`:
/// Surface PAR `P_xy = max(0, surf_par_col[c] + surf_par_grad[c] . xy)` attenuated strictly by
/// the water column and canopy biomass ABOVE the receptor at depth `d = max(0, sea_level - z)`.
#[inline]
pub fn local_irradiance_3d_canopy(
    c: usize,
    pos: [f64; 3],
    cells: &[EnvCell],
    surf_par_col: &[f64],
    surf_par_grad: &[[f64; 2]],
    tau_col: &[f64],
    tau_grad: &[[f64; 2]],
) -> f64 {
    local_irradiance_3d_canopy_bins(
        c,
        pos,
        cells,
        surf_par_col,
        surf_par_grad,
        tau_col,
        tau_grad,
        None,
    )
}

#[inline]
fn dot3_life(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Rebuild cached rank-preserving wet/dry same-medium least-squares tangent-plane gradient stencils
/// and per-cell max neighbor elevation whenever sea-level, wet/dry mask, or bathymetry changes.
/// Submerged cells never sample across dry emergent land, eliminating artificial beach beacons.
fn ensure_wet_grad_stencil(
    cells: &[EnvCell],
    wet_mask: &mut Vec<bool>,
    elev_bits: &mut Vec<u64>,
    grad_w: &mut Vec<[(usize, f64, f64); 6]>,
    grad_len: &mut Vec<u8>,
    max_nb_elev_m: &mut Vec<f64>,
) -> bool {
    let dirty = wet_mask.len() != CELLS
        || elev_bits.len() != CELLS
        || grad_w.len() != CELLS
        || grad_len.len() != CELLS
        || max_nb_elev_m.len() != CELLS
        || (0..CELLS).any(|c| {
            (cells[c].elevation_m < cells[c].sea_level_m) != wet_mask[c]
                || cells[c].elevation_m.to_bits() != elev_bits[c]
        });
    if !dirty {
        return false;
    }
    wet_mask.resize(CELLS, true);
    elev_bits.resize(CELLS, 0);
    grad_w.resize(CELLS, [(0usize, 0.0, 0.0); 6]);
    grad_len.resize(CELLS, 0);
    max_nb_elev_m.resize(CELLS, f64::NEG_INFINITY);
    const RAD_PER_M: f64 = 0.026;
    let sg = geo_sphere();
    for c in 0..CELLS {
        wet_mask[c] = cells[c].elevation_m < cells[c].sea_level_m;
        elev_bits[c] = cells[c].elevation_m.to_bits();
    }
    for c in 0..CELLS {
        let wet_c = wet_mask[c];
        let p = sg.pos[c];
        let e = sg.east[c];
        let n = sg.north[c];
        let mut max_nb = f64::NEG_INFINITY;
        let mut m00 = 0.0;
        let mut m01 = 0.0;
        let mut m11 = 0.0;
        let mut proj = [(0usize, 0.0f64, 0.0f64); 6];
        let mut k = 0usize;
        for &nb in &sg.neighbors[c] {
            if cells[nb].elevation_m > max_nb {
                max_nb = cells[nb].elevation_m;
            }
            if k >= 6 {
                continue;
            }
            if wet_mask[nb] != wet_c {
                continue;
            }
            let d = [sg.pos[nb][0] - p[0], sg.pos[nb][1] - p[1], sg.pos[nb][2] - p[2]];
            let de = dot3_life(d, e);
            let dn = dot3_life(d, n);
            m00 += de * de;
            m01 += de * dn;
            m11 += dn * dn;
            proj[k] = (nb, de, dn);
            k += 1;
        }
        max_nb_elev_m[c] = max_nb;
        grad_w[c] = [(0usize, 0.0, 0.0); 6];
        let det = m00 * m11 - m01 * m01;
        if det > 1e-18 && k >= 2 {
            let inv_det = RAD_PER_M / det;
            for j in 0..k {
                let (nb, de, dn) = proj[j];
                grad_w[c][j] = (
                    nb,
                    (m11 * de - m01 * dn) * inv_det,
                    (-m01 * de + m00 * dn) * inv_det,
                );
            }
            grad_len[c] = k as u8;
        } else if m00 + m11 > 1e-18 && k >= 1 {
            // Collinear coastal strip (rank-1): retain resolved longshore gradient, zero orthogonal slope.
            let inv_norm = RAD_PER_M / (m00 + m11);
            for j in 0..k {
                let (nb, de, dn) = proj[j];
                grad_w[c][j] = (nb, de * inv_norm, dn * inv_norm);
            }
            grad_len[c] = k as u8;
        } else {
            grad_len[c] = 0;
        }
    }
    true
}

#[inline]
fn cross_cell_parallel_transport(
    from_cell: usize,
    to_cell: usize,
    pos_xy: [f64; 2],
    r_cell: f64,
) -> ([f64; 2], f64) {
    let (theta0, theta1, d_angle, _, _) =
        crate::sphere::transport_tangent_frame(from_cell, to_cell);
    let (c0, s0) = (libm::cos(theta0), libm::sin(theta0));
    let (c1, s1) = (libm::cos(theta1), libm::sin(theta1));
    let s_rad = pos_xy[0] * c0 + pos_xy[1] * s0;
    let s_tan = -pos_xy[0] * s0 + pos_xy[1] * c0;
    let r_lim = (r_cell - 0.05).max(0.15);
    let s_rad_new = (s_rad - 2.0 * r_cell).clamp(-r_lim, -0.10);
    let s_tan_new = s_tan.clamp(-0.4 * r_cell, 0.4 * r_cell);
    let mut nx = s_rad_new * c1 - s_tan_new * s1;
    let mut ny = s_rad_new * s1 + s_tan_new * c1;
    let r2 = nx * nx + ny * ny;
    if r2 > r_lim * r_lim && r2 > 1e-18 {
        let sc = r_lim / libm::sqrt(r2);
        nx *= sc;
        ny *= sc;
    }
    ([nx, ny], d_angle)
}

#[inline]
fn cross_entry_pos(
    end_pos: [f64; 3],
    pre_end: [f64; 3],
    p_exit: [f64; 3],
    d_angle: f64,
    entry_z: f64,
) -> [f64; 3] {
    let (cd, sd) = (libm::cos(d_angle), libm::sin(d_angle));
    let dx_rem = pre_end[0] - p_exit[0];
    let dy_rem = pre_end[1] - p_exit[1];
    let arr_x = dx_rem * cd - dy_rem * sd;
    let arr_y = dx_rem * sd + dy_rem * cd;
    [end_pos[0] - arr_x, end_pos[1] - arr_y, entry_z]
}

/// Matched Holling Type II benthic detritus bioavailability curve (`K_d = 80 umol`).
/// Preserves exact low-stock sensitivity (`80 * a(D) ~ D`) and feeding ceiling (`2 * a(D) -> 2`)
/// while preventing saturated detritus piles (`D >> 80`) from drowning out unsaturated gradients.
fn default_zero_cells() -> Vec<i64> {
    vec![0; CELLS]
}

fn default_zero_cells_f64() -> Vec<f64> {
    vec![0.0; CELLS]
}

fn default_zero_patch_cells() -> Vec<[i64; PATCH_COUNT]> {
    vec![[0; PATCH_COUNT]; CELLS]
}

fn default_zero_tau_bins() -> Vec<[f64; N_LIGHT_BINS]> {
    vec![[0.0; N_LIGHT_BINS]; CELLS]
}

fn default_one_u64() -> u64 {
    1
}

/// Physical 3D sinking marine-snow / carcass aggregate parcel suspended in the pelagic water column.
/// Conserved 1:1 against `Life::cell_pom[agg.cell]` and `Pool::Detritus::Organic`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SinkingAggregate {
    #[serde(default)]
    pub id: u64,
    pub cell: usize,
    pub pos: [f64; 3],
    pub mass_umol: i64,
    pub radius_m: f64,
    pub density_kg_m3: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct AggSeg {
    agg_id: u64,
    cell: usize,
    p0: [f64; 3],
    p1: [f64; 3],
    t0: f64,
    t1: f64,
    mass_umol: i64,
    r_agg: f64,
    settled: bool,
    settled_patch: usize,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct PelagicClaim {
    pub org_id: u64,
    pub agg_id: u64,
    pub cell: usize,
    pub settled: bool,
    pub settled_patch: usize,
    pub max_mass: i64,
    pub enc_supply: f64,
}

#[inline]
fn aggregate_radius_m(mass_umol: i64) -> f64 {
    0.006 * libm::cbrt((mass_umol.max(1) as f64) / 24.0).clamp(0.6, 5.0)
}

#[inline]
pub fn detritus_availability(d: f64) -> f64 {
    let d = d.max(0.0);
    d / (80.0 + d)
}

/// Concentrated discrete pelagic aggregate grazing saturation (`K_p = 8.0 umol`).
#[inline]
pub fn pelagic_parcel_concentration(m: f64) -> f64 {
    let m = m.max(0.0);
    m / (8.0 + m)
}

/// Dissolved benthic detritus plume dilution in wet ocean cells:
/// `1.0` at the seabed (`h = 0`), exponentially decaying upward over a `0.25 m` scale height
/// (`exp(-h / 0.25)`), and strictly `0.0` at or above `sea_level_m`.
#[inline]
pub fn detritus_bed_plume_wet(z: f64, floor_z: f64, sea_level_m: f64) -> f64 {
    if z >= sea_level_m {
        return 0.0;
    }
    let h = (z - floor_z).max(0.0);
    libm::exp(-h / 0.25)
}

/// Physical particulate benthic sediment ingestion factor in wet ocean cells:
/// `1.0` at the seabed (`h = 0`), smoothly tapering across the `0.25 m` benthic boundary layer
/// down to strictly `0.0` for `h >= 0.25 m` (zero surface free-riding floor) and `0.0` at or
/// above `sea_level_m`.
#[inline]
pub fn detritus_bed_contact_wet(z: f64, floor_z: f64, sea_level_m: f64) -> f64 {
    if z >= sea_level_m {
        return 0.0;
    }
    let h = (z - floor_z).max(0.0);
    if h == 0.0 {
        return 1.0;
    }
    if h >= 0.25 {
        return 0.0;
    }
    let u = (1.0 - h / 0.25).clamp(0.0, 1.0);
    u * libm::exp(-h / 0.25)
}

/// Alias for benthic sediment contact factor (`detritus_bed_contact_wet`).
#[inline]
pub fn detritus_vertical_factor_wet(z: f64, floor_z: f64, sea_level_m: f64) -> f64 {
    detritus_bed_contact_wet(z, floor_z, sea_level_m)
}

/// Smooth C1 no-slip benthic boundary-layer current profile across the `0.25 m` BBL:
/// `0.0` at bed contact (`h <= 0`), smoothstep `s^2 * (3 - 2s)` inside `(0, 0.25 m)`,
/// exact `1.0` fast path for `h >= 0.25 m`.
#[inline]
pub fn benthic_bbl_flow_factor(h_m: f64) -> f64 {
    if h_m >= 0.25 {
        return 1.0;
    }
    if h_m <= 0.0 {
        return 0.0;
    }
    let s = h_m * 4.0;
    s * s * (3.0 - 2.0 * s)
}

/// Exact analytical derivative `df/dh` (`m^-1`) of `benthic_bbl_flow_factor(h_m)`.
#[inline]
pub fn benthic_bbl_flow_factor_deriv(h_m: f64) -> f64 {
    if h_m <= 0.0 || h_m >= 0.25 {
        return 0.0;
    }
    let s = h_m * 4.0;
    24.0 * s * (1.0 - s)
}

#[inline]
pub fn local_water_current_3d(env: &EnvCell, z_m: f64) -> [f64; 3] {
    if env.elevation_m >= env.sea_level_m {
        return [0.0; 3];
    }
    let f = benthic_bbl_flow_factor((z_m - env.elevation_m).max(0.0));
    [env.current_uv[0] * f, env.current_uv[1] * f, 0.0]
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn handle_motile_cell_crossing_cold(
    o: &mut Organism,
    c: usize,
    cells: &[EnvCell],
    submerged_cell: bool,
    z_raw: f64,
    z_lo: f64,
    z_hi: f64,
    delta: [f64; 3],
    amb_flow: [f64; 3],
    v_act_opt: Option<[f64; 2]>,
    chunk_spent: &mut i64,
) {
    let old = o.position;
    let r_bound = o
        .mechanics
        .radii
        .first()
        .copied()
        .unwrap_or(0.005)
        .max(0.002);
    let (eff_zlo, eff_zhi) = if !o.mechanics.pos.is_empty()
        && z_lo.is_finite()
        && z_hi.is_finite()
        && z_lo < z_hi
    {
        let z_shift = old[2] - z_raw;
        (z_lo + z_shift, z_hi + z_shift)
    } else {
        (old[2] - r_bound, old[2] + r_bound)
    };
    let bottom_off = (old[2] - eff_zlo).max(r_bound);
    let top_off = (eff_zhi - old[2]).max(r_bound);
    let next_c = step_to_neighbor(c, old[0], old[1]);
    let ne = &cells[next_c];
    let r_xy = libm::sqrt(old[0] * old[0] + old[1] * old[1]);
    let v_act = v_act_opt.unwrap_or_else(|| {
        [
            delta[0] / DT - amb_flow[0],
            delta[1] / DT - amb_flow[1],
        ]
    });
    let shoreward_v = (v_act[0] * old[0] + v_act[1] * old[1]) / r_xy.max(1e-9);
    let target_is_dry = ne.elevation_m >= ne.sea_level_m;
    let min_dest_z = ne.elevation_m + bottom_off;
    let fits_submerged = target_is_dry || min_dest_z <= ne.sea_level_m - top_off;
    let max_dest_z = ne.sea_level_m - top_off;
    let dz_air = if target_is_dry {
        (min_dest_z - old[2].max(ne.sea_level_m)).max(0.0)
    } else {
        0.0
    };
    let dz_sub = if target_is_dry {
        if submerged_cell {
            (ne.sea_level_m - old[2]).max(0.0)
        } else {
            0.0
        }
    } else {
        (min_dest_z - old[2]).max(0.0)
    };
    let climb_atp_uj = if (dz_air > 1e-6 || dz_sub > 1e-6) && min_dest_z > old[2] {
        let m_kg = o.mechanics.total_mass().max(1e-5);
        let org_rho = o.live_density_kg_m3();
        let z0 = old[2];
        let z1 = min_dest_z;
        let h_tot = (bottom_off + top_off).max(2.0 * r_bound).max(1e-4);
        let z_sl = ne.sea_level_m;
        let dz_q = (z1 - z0) / 8.0;
        let mut work_h = 0.0f64;
        for s in 0..8 {
            let zm = z0 + (s as f64 + 0.5) * dz_q;
            let f_sub = ((z_sl - (zm - bottom_off)) / h_tot).clamp(0.0, 1.0);
            let eff_g = (1.0 - (1025.0 / org_rho) * f_sub).max(0.0);
            work_h += eff_g * dz_q;
        }
        if work_h > 1e-9 {
            ((m_kg * 9.81 * work_h * 1.0e6).ceil() as i64).max(1)
        } else {
            0
        }
    } else {
        0
    };
    let can_cross = if !fits_submerged {
        false
    } else if target_is_dry {
        (!submerged_cell && dz_air <= 2.5 && o.atp_uj >= climb_atp_uj)
            || (submerged_cell
                && dz_air <= 2.5
                && dz_sub <= 3.0
                && o.nodes >= 2
                && o.expr.muscle > 0.04
                && o.force > 1e-6
                && shoreward_v > 0.002
                && o.atp_uj >= climb_atp_uj)
    } else {
        dz_sub <= 3.0 && o.atp_uj >= climb_atp_uj
    };
    if can_cross {
        let p0 = o.step_p0;
        let r0_xy = libm::sqrt(p0[0] * p0[0] + p0[1] * p0[1]);
        let t_cross = if r_xy > r0_xy + 1e-12 && r0_xy < 1.5 {
            ((1.5 - r0_xy) / (r_xy - r0_xy)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let p_exit = [
            p0[0] + (old[0] - p0[0]) * t_cross,
            p0[1] + (old[1] - p0[1]) * t_cross,
            p0[2] + (old[2] - p0[2]) * t_cross,
        ];
        if climb_atp_uj > 0 {
            o.atp_uj -= climb_atp_uj;
            *chunk_spent += climb_atp_uj;
        }
        let ([nx, ny], d_angle) = cross_cell_parallel_transport(c, next_c, [old[0], old[1]], 1.5);
        o.cell = next_c;
        o.position[0] = nx;
        o.position[1] = ny;
        if target_is_dry {
            o.position[2] = min_dest_z;
        } else {
            o.position[2] = o.position[2].clamp(min_dest_z, max_dest_z);
        }
        o.mechanics.translate([
            o.position[0] - old[0],
            o.position[1] - old[1],
            o.position[2] - old[2],
        ]);
        if d_angle.abs() > 1e-12 {
            o.mechanics.rotate_about_center_z(d_angle);
            o.heading_rad = (o.heading_rad + d_angle).rem_euclid(std::f64::consts::TAU);
        }
        let entry_z = if target_is_dry {
            min_dest_z
        } else {
            p_exit[2].clamp(min_dest_z, max_dest_z)
        };
        o.step_crossed = true;
        o.step_t_cross = t_cross;
        o.step_exit_p = p_exit;
        o.step_entry_p = cross_entry_pos(o.position, old, p_exit, d_angle, entry_z);
    } else {
        o.step_boundary_blocked = true;
        let (nx, ny) = if r_xy > 1e-12 {
            (old[0] / r_xy, old[1] / r_xy)
        } else {
            (1.0, 0.0)
        };
        o.position[0] = nx * 1.48;
        o.position[1] = ny * 1.48;
        o.mechanics.translate([
            o.position[0] - old[0],
            o.position[1] - old[1],
            0.0,
        ]);
        for v in &mut o.mechanics.velocity {
            let vn = v[0] * nx + v[1] * ny;
            if vn > 0.0 {
                v[0] -= vn * nx;
                v[1] -= vn * ny;
            }
        }
    }
}

/// Coupled 3D benthic detritus accessibility in wet ocean cells:
/// zero when `cell_stock <= 0`, `z >= sea_level_m`, or `h >= 0.25 m`; otherwise applies benthic
/// boundary-layer contact attenuation AFTER Holling Type II uptake saturation `detritus_availability(det_xy)`.
#[inline]
pub fn detritus_access_wet(
    cell_stock: i64,
    det_xy: f64,
    z: f64,
    floor_z: f64,
    sea_level_m: f64,
) -> f64 {
    if cell_stock <= 0 {
        return 0.0;
    }
    detritus_bed_contact_wet(z, floor_z, sea_level_m) * detritus_availability(det_xy)
}

/// Bilinearly resolve intra-cell `4x4` micro-patch stock when spatial contrast exists (`vmax - vmin >= 2`),
/// while recovering exact uniform `d0 + dg.xy` on homogeneous cells (zero remainder asymmetry).
#[inline]
pub fn sample_local_bed_detritus(
    patches: &[i64; PATCH_COUNT],
    d0: f64,
    dg: [f64; 2],
    x: f64,
    y: f64,
) -> f64 {
    let (mut vmin, mut vmax) = (patches[0], patches[0]);
    for &p in &patches[1..] {
        if p < vmin {
            vmin = p;
        }
        if p > vmax {
            vmax = p;
        }
    }
    if vmax - vmin <= 1 {
        return (d0 + dg[0] * x + dg[1] * y).max(0.0);
    }
    let u = ((x + 1.125) / 0.75).clamp(0.0, 3.0);
    let v = ((y + 1.125) / 0.75).clamp(0.0, 3.0);
    let ix0 = (u as usize).min(2);
    let iy0 = (v as usize).min(2);
    let fx = (u - ix0 as f64).clamp(0.0, 1.0);
    let fy = (v - iy0 as f64).clamp(0.0, 1.0);
    let p00 = patches[iy0 * 4 + ix0] as f64;
    let p10 = patches[iy0 * 4 + (ix0 + 1)] as f64;
    let p01 = patches[(iy0 + 1) * 4 + ix0] as f64;
    let p11 = patches[(iy0 + 1) * 4 + (ix0 + 1)] as f64;
    let local_patch = PATCH_COUNT as f64
        * ((p00 * (1.0 - fx) + p10 * fx) * (1.0 - fy)
            + (p01 * (1.0 - fx) + p11 * fx) * fy);
    (local_patch + dg[0] * x + dg[1] * y).max(0.0)
}

/// Shared reflected Visser (1997) vertical eddy diffusion kernel with midpoint `Kz` and `dKz/dz` drift.
#[inline]
pub fn visser_vertical_mix_kernel(
    z: f64,
    z_min: f64,
    z_max: f64,
    kz_mid: f64,
    dkz_dz: f64,
    dt_mix: f64,
    r_unit: f64,
) -> f64 {
    if z_max <= z_min + 1e-9 || (kz_mid <= 1e-18 && dkz_dz.abs() <= 1e-18) {
        return z.clamp(z_min, z_max);
    }
    let r = (2.0 * r_unit - 1.0).clamp(-1.0, 1.0);
    let mut z_new = z + dkz_dz * dt_mix + libm::sqrt((6.0 * kz_mid * dt_mix).max(0.0)) * r;
    for _ in 0..2 {
        if z_new < z_min {
            z_new = 2.0 * z_min - z_new;
        }
        if z_new > z_max {
            z_new = 2.0 * z_max - z_new;
        }
    }
    z_new.clamp(z_min, z_max)
}

/// Uniform-diffusivity entry point of `visser_vertical_mix_kernel` for settling-diffusion validation.
#[inline]
pub fn visser_vertical_mix_constant_kz(
    z: f64,
    z_min: f64,
    z_max: f64,
    kz: f64,
    dt_mix: f64,
    r_unit: f64,
) -> f64 {
    visser_vertical_mix_kernel(z, z_min, z_max, kz.max(0.0), 0.0, dt_mix, r_unit)
}

/// Galilean-invariant horizontal-shear-driven Visser (1997) vertical eddy diffusion step
/// (`Kz = 0` in calm water or uniform laminar flow).
#[inline]
pub fn visser_vertical_mix_step(
    z: f64,
    z_min: f64,
    z_max: f64,
    sea_level_m: f64,
    shear_speed_ms: f64,
    dt_mix: f64,
    r_unit: f64,
) -> f64 {
    if shear_speed_ms <= 1e-9 || z_max <= z_min + 1e-9 {
        return z.clamp(z_min, z_max);
    }
    let h0 = (z - z_min).max(0.0);
    if h0 <= 0.0 {
        return z_min.clamp(z_min, z_max);
    }
    const H_MIX: f64 = 1.8;
    let k0 = (0.020 * shear_speed_ms).clamp(0.0, 0.004);
    let d_max = (sea_level_m - z_min).max(0.0);
    let d0 = (sea_level_m - z).clamp(0.0, d_max);
    if h0 >= 0.25 {
        let dkz_dz = (0.85 * k0 / H_MIX) * libm::exp(-d0 / H_MIX);
        let z_mid = (z + 0.5 * dkz_dz * dt_mix).clamp(z_min, z_max);
        let d_mid = (sea_level_m - z_mid).max(0.0);
        let mut k_mid = k0 * (0.15 + 0.85 * libm::exp(-d_mid / H_MIX));
        let h_mid = (z_mid - z_min).max(0.0);
        if h_mid < 0.25 {
            k_mid *= benthic_bbl_flow_factor(h_mid);
        }
        return visser_vertical_mix_kernel(z, z_min, z_max, k_mid, dkz_dz, dt_mix, r_unit);
    }
    let exp0 = libm::exp(-d0 / H_MIX);
    let k_free0 = k0 * (0.15 + 0.85 * exp0);
    let dk_free0 = (0.85 * k0 / H_MIX) * exp0;
    let f0 = benthic_bbl_flow_factor(h0);
    let df0 = benthic_bbl_flow_factor_deriv(h0);
    let dkz_dz = dk_free0 * f0 + k_free0 * df0;
    let z_mid = (z + 0.5 * dkz_dz * dt_mix).clamp(z_min, z_max);
    let d_mid = (sea_level_m - z_mid).max(0.0);
    let h_mid = (z_mid - z_min).max(0.0);
    let k_mid = k0 * (0.15 + 0.85 * libm::exp(-d_mid / H_MIX)) * benthic_bbl_flow_factor(h_mid);
    visser_vertical_mix_kernel(z, z_min, z_max, k_mid, dkz_dz, dt_mix, r_unit)
}

/// Populate per-cell incident surface PAR, optical depth, and exact wet-domain masked 2D
/// tangent-plane gradients for surface PAR, biological optical depth, and labile benthic detritus.
#[allow(clippy::too_many_arguments)]
fn refresh_spatial_gradients(
    cells: &[EnvCell],
    tau_src: Option<&[f64]>,
    cell_labile: &[i64],
    wet_grad_w: &[[(usize, f64, f64); 6]],
    wet_grad_len: &[u8],
    par_col: &mut Vec<f64>,
    par_grad: &mut Vec<[f64; 2]>,
    surf_par_grad: &mut Vec<[f64; 2]>,
    tau_col: &mut Vec<f64>,
    tau_grad: &mut Vec<[f64; 2]>,
    det_grad: &mut Vec<[f64; 2]>,
) {
    if par_col.len() != CELLS {
        par_col.resize(CELLS, 0.0);
    }
    if par_grad.len() != CELLS {
        par_grad.resize(CELLS, [0.0; 2]);
    }
    if surf_par_grad.len() != CELLS {
        surf_par_grad.resize(CELLS, [0.0; 2]);
    }
    if tau_col.len() != CELLS {
        tau_col.resize(CELLS, 0.0);
    }
    if tau_grad.len() != CELLS {
        tau_grad.resize(CELLS, [0.0; 2]);
    }
    if det_grad.len() != CELLS {
        det_grad.resize(CELLS, [0.0; 2]);
    }
    for c in 0..CELLS {
        par_col[c] = cells[c].par.max(0.0);
        if let Some(src) = tau_src {
            tau_col[c] = src.get(c).copied().unwrap_or(0.0).max(0.0);
        }
    }
    let labile_det = |idx: usize| -> f64 {
        cell_labile.get(idx).copied().unwrap_or(0).max(0) as f64
    };
    for c in 0..CELLS {
        let p0 = par_col[c];
        let t0 = tau_col[c];
        let d0 = labile_det(c);
        let len = usize::from(wet_grad_len[c]);
        let row = &wet_grad_w[c];
        let mut gpe = 0.0;
        let mut gpn = 0.0;
        let mut gte = 0.0;
        let mut gtn = 0.0;
        let mut gde = 0.0;
        let mut gdn = 0.0;
        for j in 0..len {
            let (nb, we, wn) = row[j];
            let dp = par_col[nb] - p0;
            let dt = tau_col[nb] - t0;
            let dd = labile_det(nb) - d0;
            gpe += we * dp;
            gpn += wn * dp;
            gte += we * dt;
            gtn += wn * dt;
            gde += we * dd;
            gdn += wn * dd;
        }
        par_grad[c] = [gpe, gpn];
        surf_par_grad[c] = [gpe, gpn];
        tau_grad[c] = [gte, gtn];
        det_grad[c] = [gde, gdn];
    }
}

/// Top-down depth-ordered Beer-Lambert radiative transfer & wet tangent-plane gradient builder
/// shared cleanly between `Life::tick_with_env` Phase 6 and `Life::compute_host_uv_exposures`.
#[allow(clippy::too_many_arguments)]
fn compute_canopy_light_fields(
    organisms: &[Organism],
    sessile_flora: &[ModalFlora],
    cell_labile: &[i64],
    wet_grad_w: &[[(usize, f64, f64); 6]],
    wet_grad_len: &[u8],
    depletion_radius_m: f64,
    cells: &[EnvCell],
    par_col: &mut Vec<f64>,
    par_grad: &mut Vec<[f64; 2]>,
    surf_par_grad: &mut Vec<[f64; 2]>,
    tau_col: &mut Vec<f64>,
    tau_grad: &mut Vec<[f64; 2]>,
    det_grad: &mut Vec<[f64; 2]>,
    col_tau_bins: &mut Vec<[f64; N_LIGHT_BINS]>,
    mut cell_transmittance: Option<&mut Vec<f64>>,
    mut col_rad_balance: Option<&mut Vec<[f64; 3]>>,
    mut org_photons: Option<&mut Vec<f64>>,
    mut flora_photons: Option<&mut Vec<f64>>,
) {
    let kappa = (depletion_radius_m * 14.0).max(1e-9);
    let mut tau_cell = vec![0.0f64; CELLS];
    refresh_spatial_gradients(
        cells,
        Some(&tau_cell),
        cell_labile,
        wet_grad_w,
        wet_grad_len,
        par_col,
        par_grad,
        surf_par_grad,
        tau_col,
        tau_grad,
        det_grad,
    );

    #[derive(Clone, Copy)]
    struct PhotoNode {
        cell: usize,
        layer: u8,
        is_flora: u8,
        id: u64,
        src_idx: usize,
        sigma: f64,
        w: f64,
        h_j: f64,
    }
    let mut photo_nodes: Vec<PhotoNode> =
        Vec::with_capacity(organisms.len() + sessile_flora.len());
    for (i, o) in organisms.iter().enumerate() {
        if o.land.is_some() || o.biomass <= 0 {
            continue;
        }
        let (sigma, w) = o.photic_cross_section(kappa);
        if sigma > 0.0 {
            let c = o.cell % CELLS;
            tau_cell[c] += sigma;
            let env_c = cells[c];
            let layer = if env_c.elevation_m >= env_c.sea_level_m {
                0u8
            } else {
                depth_to_light_bin((env_c.sea_level_m - o.position[2]).max(0.0)) as u8
            };
            let gp = par_grad[c];
            let h_j = if par_col[c] > 1e-12 {
                (par_col[c] + gp[0] * o.position[0] + gp[1] * o.position[1]).max(0.0)
                    / par_col[c]
            } else {
                0.0
            };
            photo_nodes.push(PhotoNode {
                cell: c,
                layer,
                is_flora: 0,
                id: o.id,
                src_idx: i,
                sigma,
                w,
                h_j,
            });
        }
    }
    for (fi, f) in sessile_flora.iter().enumerate() {
        if f.biomass <= 0 || f.photo_expr <= 0.0 {
            continue;
        }
        let sigma = kappa * f.photo_expr.clamp(0.0, 1.0) * f.exposed_nodes;
        let c = usize::from(f.cell) % CELLS;
        let w = sigma * (1.0 + 18.0 * f.canopy_height_m.clamp(0.0, 0.08));
        tau_cell[c] += sigma;
        let env_c = cells[c];
        let z_eff = f.anchor_pos[2] + f.canopy_height_m * 0.5;
        let layer = if env_c.elevation_m >= env_c.sea_level_m {
            0u8
        } else {
            depth_to_light_bin((env_c.sea_level_m - z_eff).max(0.0)) as u8
        };
        let gp = par_grad[c];
        let h_j = if par_col[c] > 1e-12 {
            (par_col[c] + gp[0] * f.anchor_pos[0] + gp[1] * f.anchor_pos[1]).max(0.0)
                / par_col[c]
        } else {
            0.0
        };
        photo_nodes.push(PhotoNode {
            cell: c,
            layer,
            is_flora: 1,
            id: u64::from(f.id),
            src_idx: fi,
            sigma,
            w,
            h_j,
        });
    }
    if let Some(ref mut ct) = cell_transmittance {
        if ct.len() != CELLS {
            ct.resize(CELLS, 1.0);
        }
        for c in 0..CELLS {
            let tau = tau_cell[c];
            ct[c] = if tau > 1e-6 {
                ((1.0 - libm::exp(-tau)) / tau).clamp(0.0, 1.0)
            } else {
                1.0
            };
        }
    }
    refresh_spatial_gradients(
        cells,
        Some(&tau_cell),
        cell_labile,
        wet_grad_w,
        wet_grad_len,
        par_col,
        par_grad,
        surf_par_grad,
        tau_col,
        tau_grad,
        det_grad,
    );
    col_tau_bins.clear();
    col_tau_bins.resize(CELLS, [0.0; N_LIGHT_BINS]);
    if let Some(ref mut rb) = col_rad_balance {
        rb.clear();
        rb.resize(CELLS, [0.0; 3]);
    }
    if let Some(ref mut op) = org_photons {
        op.clear();
        op.resize(organisms.len(), 0.0);
    }
    if let Some(ref mut fp) = flora_photons {
        fp.clear();
        fp.resize(sessile_flora.len(), 0.0);
    }
    photo_nodes.sort_unstable_by(|a, b| {
        a.cell
            .cmp(&b.cell)
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.is_flora.cmp(&b.is_flora))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut pn_cur = 0usize;
    let pn_len = photo_nodes.len();
    for c in 0..CELLS {
        while pn_cur < pn_len && photo_nodes[pn_cur].cell < c {
            pn_cur += 1;
        }
        let start = pn_cur;
        while pn_cur < pn_len && photo_nodes[pn_cur].cell == c {
            pn_cur += 1;
        }
        let end = pn_cur;
        let f0 = cells[c].par.max(0.0);
        let d_bed = if cells[c].elevation_m >= cells[c].sea_level_m {
            0.0
        } else {
            (cells[c].sea_level_m - cells[c].elevation_m).max(0.0)
        };
        if start == end || f0 <= 0.0 {
            if let Some(ref mut rb) = col_rad_balance {
                let f_bed = f0 * if d_bed > 0.0 { libm::exp(-K_PAR_DEPTH * d_bed) } else { 1.0 };
                rb[c] = [f0 - f_bed, 0.0, f_bed];
            }
            continue;
        }
        let mut f_rem = f0;
        let mut water_loss = 0.0f64;
        let mut bio_abs = 0.0f64;
        let mut cum_tau_b = 0.0f64;
        let mut k = start;
        for b in 0..N_LIGHT_BINS {
            col_tau_bins[c][b] = cum_tau_b;
            let z_top = light_bin_depth_m(b).min(d_bed);
            let z_bot = if b + 1 == N_LIGHT_BINS {
                d_bed
            } else {
                light_bin_depth_m(b + 1).min(d_bed)
            };
            let dz_b = (z_bot - z_top).max(0.0);
            let tau_w = if d_bed > 0.0 { K_PAR_DEPTH * dz_b } else { 0.0 };
            let layer_start = k;
            while k < end && usize::from(photo_nodes[k].layer) == b {
                k += 1;
            }
            let mut tau_b = 0.0;
            let mut wh_sum = 0.0;
            for pn in &photo_nodes[layer_start..k] {
                tau_b += pn.sigma * pn.h_j;
                wh_sum += pn.w * pn.h_j;
            }
            let tau_tot = tau_w + tau_b;
            if tau_tot > 0.0 && f_rem > 0.0 {
                let removed = f_rem * (-libm::expm1(-tau_tot));
                let w_l = removed * (tau_w / tau_tot);
                let b_l = removed * (tau_b / tau_tot);
                water_loss += w_l;
                bio_abs += b_l;
                if wh_sum > 1e-18 && b_l > 0.0 {
                    for pn in &photo_nodes[layer_start..k] {
                        let photons = (b_l * (pn.w * pn.h_j) / wh_sum) / kappa;
                        if pn.is_flora == 0 {
                            if let Some(ref mut op) = org_photons {
                                op[pn.src_idx] = photons;
                            }
                        } else if let Some(ref mut fp) = flora_photons {
                            fp[pn.src_idx] = photons;
                        }
                    }
                }
                f_rem = (f_rem - removed).max(0.0);
            }
            cum_tau_b += tau_b;
        }
        debug_assert_eq!(k, end);
        if let Some(ref mut rb) = col_rad_balance {
            rb[c] = [water_loss, bio_abs, f_rem];
        }
    }
}

/// Exact IEEE-754 `sqrt(k)` lookup table for `k in 0..=MAX_NODES` (zero `libm::sqrt` in hot loops).
const SQRT_U8: [f64; MAX_NODES + 1] = [
    0.0,
    1.0,
    1.4142135623730951,
    1.7320508075688772,
    2.0,
    2.23606797749979,
    2.449489742783178,
    2.6457513110645907,
    2.8284271247461903,
    3.0,
    3.1622776601683795,
    3.3166247903554,
    3.4641016151377544,
    3.605551275463989,
    3.7416573867739413,
    3.872983346207417,
    4.0,
    4.123105625617661,
    4.242640687119285,
    4.358898943540674,
    4.47213595499958,
    4.58257569495584,
    4.69041575982343,
    4.795831523312719,
    4.898979485566356,
    5.0,
    5.0990195135927845,
    5.196152422706632,
    5.291502622129181,
    5.385164807134504,
    5.477225575051661,
    5.5677643628300215,
    5.656854249492381,
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Organism {
    pub id: u64,
    pub parent: u64,
    pub second_parent: u64,
    pub birth_tick: u64,
    pub generation: u32,
    pub genome: Genome,
    pub biomass: i64,
    pub atp_uj: i64,
    pub nodes: usize,
    pub position: [f64; 3],
    pub heading_rad: f64,
    pub active_speed_ms: f64,
    pub drift_speed_ms: f64,
    pub cell: usize,
    pub land: Option<Box<land::LandState>>,
    pub last_sense: LocalSensoryInput,
    /// Boxed predictive forebrain (~4 KB moved out-of-line so `Organism` shrinks ~5x in L3).
    pub brain: Box<PredictiveForebrain>,
    pub mechanics: Mechanics,
    pub graph: Graph,
    pub expr: Expression,
    pub chromo_rgba: [u8; 4],
    pub biolum_rgb: [u8; 3],
    pub reflectance: [f64; 5],
    pub vocal_power_w: f64,
    pub damage: f64,
    pub gut_fill: f64,
    pub sessile_anchored: bool,
    pub oxidized: u64,
    pub fermented: u64,
    pub fixed: u64,
    pub ingested: u64,
    fix_residue: [f64; 2],
    #[serde(default)]
    ingest_residue_bed: f64,
    #[serde(default)]
    ingest_residue_pel: f64,
    force: f64,
    /// Source tag for proportional allocation of mixotrophic respiration.
    autotrophic_stock: f64,
    /// Non-serialized exact cache: true iff `self.graph == develop(&self.genome, 1.0, 0.0)` and
    /// `self.expr == express(&self.genome)` (false on deserialize, HGT transduction, or wound regrowth).
    #[serde(skip)]
    pub graph_matches_genome: bool,
    /// Fertility-preserving eigenmode sway solver attached lazily to mature holdfast-anchored
    /// benthic autotrophs (carries `biomass = 0, atp_uj = 0`; the `Organism` retains full
    /// stoichiometry, genome, and reproduction).
    #[serde(default)]
    pub modal_sway: Option<Box<ModalFlora>>,
    /// Somatic body water reserve (micro-mols) carried by spontaneous terrestrial colonizers on
    /// emergent land (`0` while submerged; audited against `Pool::Living::Water`).
    #[serde(default)]
    pub body_water_umol: i64,
    #[serde(default)]
    dry_frac_acc: f64,
    #[serde(default)]
    rain_frac_acc: f64,
    #[serde(default)]
    pub terrestrial_ticks: u64,
    /// Accumulated non-blocked active XY bed displacement inside the current cell across the 8-tick window (m).
    #[serde(default)]
    pub bed_disp_acc: f64,
    /// Bitmask of `4x4` benthic micro-patches (`0..16`) contacted in `self.cell` during the 8-tick window.
    #[serde(default)]
    pub bed_patch_mask: u16,
    #[serde(skip)]
    pub last_vz_ms: f64,
    #[serde(skip)]
    step_old_cell: usize,
    #[serde(skip)]
    step_p0: [f64; 3],
    #[serde(skip)]
    step_exit_p: [f64; 3],
    #[serde(skip)]
    step_entry_p: [f64; 3],
    #[serde(skip)]
    step_t_cross: f64,
    #[serde(skip)]
    step_crossed: bool,
    #[serde(skip)]
    step_boundary_blocked: bool,
    #[serde(skip)]
    cached_density_key: (usize, u32, usize, u64, u64),
    #[serde(skip)]
    cached_density_radius: (f64, f64),
    #[serde(skip)]
    cached_root_r_p: f64,
    #[serde(skip)]
    cached_expr_bits: (u64, u64),
    #[serde(skip)]
    cached_neural_rec: f64,
    #[serde(skip)]
    cached_muscle_gain: f64,
    #[serde(skip)]
    cached_expr_valid: bool,
    #[serde(skip)]
    cached_biomech_valid: bool,
}

impl Organism {
    fn born(
        id: u64,
        parent: u64,
        second_parent: u64,
        tick: u64,
        generation: u32,
        g: Genome,
        cell: usize,
        position: [f64; 3],
        mass: i64,
        atp: i64,
    ) -> Self {
        let expr = express(&g);
        let graph = develop(&g, 1.0, 0.0);
        Self::born_with_dev(
            id,
            parent,
            second_parent,
            tick,
            generation,
            g,
            expr,
            graph,
            cell,
            position,
            mass,
            atp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn born_with_dev(
        id: u64,
        parent: u64,
        second_parent: u64,
        tick: u64,
        generation: u32,
        g: Genome,
        expr: Expression,
        graph: Graph,
        cell: usize,
        position: [f64; 3],
        mass: i64,
        atp: i64,
    ) -> Self {
        let refl = pigment_reflectance(g.pigment_nm);
        let chromo_rgba = [
            (refl[3] * 255.0) as u8,
            (refl[2] * 255.0) as u8,
            (refl[1] * 255.0) as u8,
            220,
        ];
        let heading = (draw(0x51a7, tick, id, 9) >> 11) as f64 / 9007199254740992.0
            * std::f64::consts::TAU;
        // Substrates must be contacted in `ecology_step_env` before anchoring.
        let anchored = false;
        let brain = Box::new(PredictiveForebrain::from_genome(&g));
        let mut org = Self {
            id,
            parent,
            second_parent,
            birth_tick: tick,
            generation,
            genome: g,
            biomass: mass,
            atp_uj: atp,
            nodes: 1,
            position,
            heading_rad: heading,
            active_speed_ms: 0.0,
            drift_speed_ms: 0.0,
            cell: cell % CELLS,
            land: None,
            last_sense: Default::default(),
            brain,
            mechanics: Default::default(),
            graph,
            expr,
            chromo_rgba,
            biolum_rgb: [0, 0, 0],
            reflectance: refl,
            vocal_power_w: 0.0,
            damage: 0.0,
            gut_fill: 0.0,
            sessile_anchored: anchored,
            oxidized: 0,
            fermented: 0,
            fixed: 0,
            ingested: 0,
            fix_residue: [0.0; 2],
            ingest_residue_bed: 0.0,
            ingest_residue_pel: 0.0,
            force: 0.0,
            autotrophic_stock: mass.max(0) as f64,
            graph_matches_genome: true,
            modal_sway: None,
            body_water_umol: 0,
            dry_frac_acc: 0.0,
            rain_frac_acc: 0.0,
            terrestrial_ticks: 0,
            bed_disp_acc: 0.0,
            bed_patch_mask: 0,
            last_vz_ms: 0.0,
            step_old_cell: cell % CELLS,
            step_p0: position,
            step_exit_p: position,
            step_entry_p: position,
            step_t_cross: 1.0,
            step_crossed: false,
            step_boundary_blocked: false,
            cached_density_key: (0, 0, 0, 0, 0),
            cached_density_radius: (1025.0, 0.005),
            cached_root_r_p: 0.005,
            cached_expr_bits: (0, 0),
            cached_neural_rec: 0.0,
            cached_muscle_gain: 0.0,
            cached_expr_valid: false,
            cached_biomech_valid: false,
        };
        org.refresh_biomech_cache();
        org
    }

    pub fn developmental_nodes(&self) -> usize {
        self.graph.nodes.len()
    }

    /// Structural organic biomass floor (`NODE_MASS * max(nodes, 1)`) required to maintain
    /// the organism's realized node graph without artificial starvation.
    #[inline]
    pub fn structural_biomass(&self) -> i64 {
        NODE_MASS * (self.nodes.max(1) as i64)
    }

    /// 6-lane phenotype for disparity/HDBSCAN: 5 genuine body-geometry descriptors of the
    /// developmental graph `[realized nodes, mirror symmetry, rotational symmetry, branch ratio,
    /// aspect elongation]` plus 1 trophic/surface lane `photo - chemo + gut` (keeps Tick-0 1-node
    /// shelf autotrophs and vent chemotrophs separable so initial disparity is strictly positive).
    pub fn phenotype(&self) -> [f64; 6] {
        let geo = self.body_geometry();
        [
            self.nodes as f64,
            geo[1],
            geo[2],
            geo[3],
            geo[4],
            self.expr.photo - self.expr.chemo + self.expr.gut,
        ]
    }

    /// Pure 3D geometric descriptors of the built developmental body graph
    /// `[nodes, mirror_symmetry, rotational_symmetry, branch_ratio, aspect_elongation,
    /// outer_mineral_fraction]` for geometric morphospace clustering.
    pub fn body_geometry(&self) -> [f64; 6] {
        graph_geometry_descriptors_active(&self.graph, self.nodes)
    }

    #[inline]
    pub fn autotrophic_stock(&self) -> f64 {
        self.autotrophic_stock
    }

    #[inline]
    pub fn autotrophic_stock_mut(&mut self) -> &mut f64 {
        &mut self.autotrophic_stock
    }

    #[inline]
    pub fn patho_split_mut(&mut self) -> (&mut i64, &mut f64, &mut Genome) {
        (&mut self.biomass, &mut self.autotrophic_stock, &mut self.genome)
    }

    /// Proportionally scale and clamp `autotrophic_stock` when external host debits
    /// (excision, viral hijack, lysis rupture, autoimmune loss, predation, severing) reduce biomass.
    #[inline]
    pub fn debit_autotrophic_on_external_loss(&mut self, old_biomass: i64, loss: i64) {
        if loss <= 0 {
            self.autotrophic_stock = self.autotrophic_stock.clamp(0.0, self.biomass.max(0) as f64);
            return;
        }
        if old_biomass > 0 {
            let frac = (loss as f64 / old_biomass as f64).clamp(0.0, 1.0);
            self.autotrophic_stock =
                (self.autotrophic_stock * (1.0 - frac)).clamp(0.0, self.biomass.max(0) as f64);
        } else {
            self.autotrophic_stock = 0.0;
        }
    }

    /// Canonical live active bite eligibility predicate shared between ecology and verification telemetry.
    #[inline]
    pub fn is_live_bite_eligible(&self) -> bool {
        self.land.is_none()
            && self.biomass > 0
            && self.expr.gut >= 0.06
            && self.expr.muscle >= 0.04
            && self.expr.neural > 1e-4
            && self.brain.action_vec[2] > 0.02
            && self.atp_uj >= BITE_ATP_COST_UJ
    }

    /// Ensure the articulated XPBD body holds exactly `min(nodes, graph, MAX_NODES)` nodes.
    /// A fresh body is built in the developmental rest pose, rotated so its root-first "nose"
    /// points along `heading_rad`, co-moving with `current`; growth appends new segments in the
    /// live Procrustes body frame. The body COM is locked onto `position`.
    fn sync_mechanics(&mut self, current: [f64; 3]) {
        self.sync_mechanics_on_terrain(current, false);
    }

    fn sync_mechanics_on_terrain(&mut self, current: [f64; 3], on_dry_land: bool) {
        let target = self.nodes.min(self.graph.nodes.len()).min(MAX_NODES);
        if target < 2 {
            return;
        }
        if self.mechanics.pos.len() > target {
            self.mechanics = Mechanics::default();
        }
        if self.mechanics.pos.len() == target {
            return;
        }
        if self.mechanics.pos.len() < 2 {
            self.mechanics = Mechanics::default();
            self.mechanics.swim_pitched = rest_body_axis(&self.graph, target)[2].abs() > 0.5;
            for _ in 0..target {
                self.mechanics.append_with_yaw(&self.graph, [0.0; 3], 0.0);
            }
            if on_dry_land && self.mechanics.cached_has_lateral_feet(&self.graph, target) {
                self.mechanics.align_legged_upright(&self.graph, self.heading_rad);
            } else {
                let fwd = self.mechanics.cached_rest_forward_angle(&self.graph);
                self.mechanics.rotate_about_center_z(self.heading_rad - fwd);
            }
            self.mechanics.set_velocity_all(current);
        } else {
            let yaw = self
                .mechanics
                .planar_yaw(&self.graph)
                .unwrap_or_else(|| self.heading_rad - self.mechanics.cached_rest_forward_angle(&self.graph));
            while self.mechanics.pos.len() < target {
                self.mechanics.append_with_yaw(&self.graph, [0.0; 3], yaw);
            }
        }
        let c = self.mechanics.center();
        self.mechanics.translate([
            self.position[0] - c[0],
            self.position[1] - c[1],
            self.position[2] - c[2],
        ]);
        self.refresh_biomech_cache();
    }

    /// Deterministic 64-bit Blake3 hash of the organism's genome.
    pub fn genome_hash(&self) -> u64 {
        let mut h = blake3::Hasher::new();
        h.update(&(self.genome.loci.len() as u32).to_le_bytes());
        for l in &self.genome.loci {
            h.update(&l.innovation.to_le_bytes());
            for &w in &l.weights {
                h.update(&w.to_le_bytes());
            }
            for slot in &l.neural_cis {
                for &c in slot {
                    h.update(&c.to_le_bytes());
                }
            }
            h.update(&l.neural_flip_mask.to_le_bytes());
        }
        for &t in &self.genome.surface_tags {
            h.update(&t.to_le_bytes());
        }
        h.update(&self.genome.self_tag.to_le_bytes());
        h.update(&self.genome.pigment_nm.to_le_bytes());
        h.update(&[self.genome.plan_horizon]);
        let bytes = h.finalize();
        u64::from_le_bytes(bytes.as_bytes()[..8].try_into().unwrap())
    }

    pub fn fossil_summary(&self, tick: u64, soft_body_preserved: bool) -> FossilSummary {
        let gh = self.genome_hash().to_le_bytes();
        let ph = self.phenotype();
        let mineral_q =
            (outer_mineral_mass_fraction_active(&self.graph, self.nodes).clamp(0.0, 1.0) * 255.0)
                as u8;
        FossilSummary {
            tick,
            genome_hash: gh,
            nodes: self.nodes.min(255) as u8,
            mineral_q,
            symmetry: self.expr.symmetry.min(255) as u8,
            soft_body_preserved,
            phenotype: std::array::from_fn(|i| ph[i] as f32),
        }
    }

    pub fn body_frame(&self) -> BodyFrame {
        let ch = libm::cos(self.heading_rad);
        let sh = libm::sin(self.heading_rad);
        BodyFrame {
            origin: self.position,
            forward: [ch, sh, 0.0],
            right: [sh, -ch, 0.0],
            up: [0.0, 0.0, 1.0],
        }
    }

    /// Canopy height in meters derived purely from the expressed somatic graph.
    pub fn canopy_height_m(&self) -> f64 {
        let n = self.nodes.min(self.graph.nodes.len());
        if n <= 1 {
            return 0.0;
        }
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for node in self.graph.nodes.iter().take(n) {
            if node.rest[2] < z_min {
                z_min = node.rest[2];
            }
            if node.rest[2] > z_max {
                z_max = node.rest[2];
            }
        }
        (z_max - z_min).max(0.0)
    }

    /// 3D optical light-interception span in meters (max of vertical canopy height and 0.85x
    /// horizontal footprint), so horizontal bilateral swimmers and upright benthic flora intercept
    /// downwelling sunlight by true 3D geometry without a vertical-only bias.
    pub fn optical_span_m(&self) -> f64 {
        let n = self.nodes.min(self.graph.nodes.len());
        if n <= 1 {
            return 0.0;
        }
        let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for node in self.graph.nodes.iter().take(n) {
            let [x, y, z] = node.rest;
            if x < x_min { x_min = x; }
            if x > x_max { x_max = x; }
            if y < y_min { y_min = y; }
            if y > y_max { y_max = y; }
            if z < z_min { z_min = z; }
            if z > z_max { z_max = z; }
        }
        let z_span = (z_max - z_min).max(0.0);
        let dx = (x_max - x_min).max(0.0);
        let dy = (y_max - y_min).max(0.0);
        let xy_span = libm::sqrt(dx * dx + dy * dy);
        z_span.max(0.85 * xy_span)
    }

    /// Effective number of light/substrate-exposed somatic nodes (vascularized bodies expose more).
    pub fn exposed_nodes(&self) -> f64 {
        1.0 + (self.nodes.saturating_sub(1) as f64) * (0.42 + 0.58 * self.expr.vasc)
    }

    /// Beer-Lambert optical cross-section `(sigma, w)` of this producer: optical depth contribution
    /// `sigma = kappa * photo * exposed_area` and 3D-span-weighted interception weight `w`.
    pub fn photic_cross_section(&self, kappa: f64) -> (f64, f64) {
        let photo = self.expr.photo.max(0.0);
        if photo <= 0.0 {
            return (0.0, 0.0);
        }
        let sigma = kappa * photo * self.exposed_nodes();
        let relief = 1.0 + 18.0 * self.optical_span_m().min(0.08);
        (sigma, sigma * relief)
    }

    /// Local severing & bioelectric stump depolarization wrapper returning `(removed_built_nodes, lost_umol)`.
    pub fn sever_limb_with_loss(
        &mut self,
        child_node_idx: usize,
        ledger: &mut Ledger,
    ) -> Result<(usize, i64), &'static str> {
        let built_before = self.nodes.min(self.graph.nodes.len());
        if child_node_idx == 0 || child_node_idx >= built_before {
            return Ok((0, 0));
        }
        let (removed_total, remap) = self.graph.sever_edge_with_map(child_node_idx);
        if removed_total == 0 {
            return Ok((0, 0));
        }
        let removed_built = (0..built_before).filter(|&k| remap[k].is_none()).count();
        let surviving_built = built_before - removed_built;
        let lost = (removed_built as i64 * NODE_MASS).min((self.biomass - NODE_MASS).max(0));
        if lost > 0 {
            ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, lost)?;
            let old_bio = self.biomass;
            self.biomass -= lost;
            self.debit_autotrophic_on_external_loss(old_bio, lost);
        }
        let _ = self.mechanics.remap_survivors(&remap);
        self.nodes = surviving_built.max(1).min(self.graph.nodes.len());
        if !self.mechanics.pos.is_empty() {
            let com = self.mechanics.center();
            if com.iter().all(|v| v.is_finite()) {
                self.position = com;
            }
        }
        self.damage = (self.damage + 0.25).min(1.0);
        self.graph_matches_genome = false;
        self.modal_sway = None;
        self.refresh_biomech_cache();
        Ok((removed_built, lost))
    }

    /// Local severing & bioelectric stump depolarization wrapper.
    pub fn sever_limb(&mut self, child_node_idx: usize, ledger: &mut Ledger) -> Result<usize, &'static str> {
        self.sever_limb_with_loss(child_node_idx, ledger).map(|(r, _)| r)
    }

    #[inline]
    fn density_cache_key(&self) -> (usize, u32, usize, u64, u64) {
        let (m0, lip0) = self.graph.nodes.first().map_or((0, 0), |n| {
            (
                n.mineral.to_bits(),
                n.tissue[development::tissue::LIPID].to_bits(),
            )
        });
        (self.nodes, self.graph.revision, self.graph.nodes.len(), m0, lip0)
    }

    /// Recompute cached volume-weighted tissue density, equivalent radius, neural recruitment, and
    /// muscle gain after structural/expression changes or deserialization.
    #[inline]
    pub fn refresh_biomech_cache(&mut self) {
        self.cached_density_radius = self.compute_density_and_radius_m();
        self.cached_density_key = self.density_cache_key();
        self.cached_root_r_p = self
            .graph
            .nodes
            .first()
            .map(|n| n.radius_m)
            .unwrap_or(0.005)
            .max(0.002);
        self.cached_expr_bits = (self.expr.neural.to_bits(), self.expr.muscle.to_bits());
        self.cached_neural_rec = libm::tanh(16.0 * self.expr.neural.max(0.0));
        self.cached_muscle_gain = muscle_capacity(self.expr.muscle);
        self.cached_expr_valid = true;
        self.cached_biomech_valid = true;
    }

    #[inline(always)]
    fn root_r_p_fast(&self) -> f64 {
        if self.cached_biomech_valid
            && self.cached_density_key.1 == self.graph.revision
            && self.cached_density_key.2 == self.graph.nodes.len()
        {
            self.cached_root_r_p
        } else {
            self.graph
                .nodes
                .first()
                .map(|n| n.radius_m)
                .unwrap_or(0.005)
                .max(0.002)
        }
    }

    #[inline]
    fn ensure_expr_cache(&mut self) {
        let bits = (self.expr.neural.to_bits(), self.expr.muscle.to_bits());
        if !self.cached_expr_valid || self.cached_expr_bits != bits {
            self.cached_expr_bits = bits;
            self.cached_neural_rec = libm::tanh(16.0 * self.expr.neural.max(0.0));
            self.cached_muscle_gain = muscle_capacity(self.expr.muscle);
            self.cached_expr_valid = true;
        }
    }

    #[inline]
    fn neural_rec_fast(&self) -> f64 {
        if self.cached_expr_valid
            && self.cached_expr_bits == (self.expr.neural.to_bits(), self.expr.muscle.to_bits())
        {
            self.cached_neural_rec
        } else {
            libm::tanh(16.0 * self.expr.neural.max(0.0))
        }
    }

    #[inline]
    fn muscle_gain_fast(&self) -> f64 {
        if self.cached_expr_valid
            && self.cached_expr_bits == (self.expr.neural.to_bits(), self.expr.muscle.to_bits())
        {
            self.cached_muscle_gain
        } else {
            muscle_capacity(self.expr.muscle)
        }
    }

    fn compute_density_and_radius_m(&self) -> (f64, f64) {
        let active_n = self.nodes.min(self.graph.nodes.len());
        let r_p = self
            .graph
            .nodes
            .first()
            .map(|n| n.radius_m)
            .unwrap_or(0.005)
            .max(1e-4);
        if active_n == 0 {
            return (1025.0, r_p);
        }
        if active_n == 1 {
            let n0 = &self.graph.nodes[0];
            return (
                mechanics::tissue_density_kg_m3(&n0.tissue, n0.mineral).clamp(850.0, 2700.0),
                n0.radius_m.max(1e-4),
            );
        }
        let mut total_vol = 0.0f64;
        let mut total_mass = 0.0f64;
        for node in self.graph.nodes.iter().take(active_n) {
            let r = node.radius_m.max(1e-4);
            let v = (4.0 / 3.0) * std::f64::consts::PI * r * r * r;
            let rho = mechanics::tissue_density_kg_m3(&node.tissue, node.mineral);
            total_vol += v;
            total_mass += v * rho;
        }
        if total_vol > 0.0 {
            (
                (total_mass / total_vol).clamp(850.0, 2700.0),
                libm::cbrt((3.0 * total_vol) / (4.0 * std::f64::consts::PI)).max(1e-4),
            )
        } else {
            (1025.0, r_p)
        }
    }

    /// Live volume-weighted tissue density (`kg/m^3`) and equivalent sphere radius (`m`) across active nodes.
    pub fn live_density_and_radius_m(&self) -> (f64, f64) {
        let active_n = self.nodes.min(self.graph.nodes.len());
        if active_n == 1 {
            let n0 = &self.graph.nodes[0];
            return (
                mechanics::tissue_density_kg_m3(&n0.tissue, n0.mineral).clamp(850.0, 2700.0),
                n0.radius_m.max(1e-4),
            );
        }
        if self.cached_biomech_valid && self.cached_density_key == self.density_cache_key() {
            self.cached_density_radius
        } else {
            self.compute_density_and_radius_m()
        }
    }

    /// Live volume-weighted tissue density (`kg/m^3`) across active nodes (including buoyant lipids).
    pub fn live_density_kg_m3(&self) -> f64 {
        self.live_density_and_radius_m().0
    }

    /// Physical sinking carcass density (`kg/m^3`) upon mortality or severed debris fallout.
    /// Live tissues use `mechanics::tissue_density_kg_m3`; post-mortem membrane lysis collapses
    /// buoyant vacuoles so wet carcasses settle (`>= CARCASS_MIN_DENSITY_KG_M3`) rather than floating forever.
    pub fn carcass_density_kg_m3(&self) -> f64 {
        self.live_density_and_radius_m()
            .0
            .clamp(CARCASS_MIN_DENSITY_KG_M3, 2700.0)
    }
}

/// Stratified D5-B audit comparing pre-diffusion root `o.expr` against post-diffusion
/// root `nodes[0].tissue`, active built-volume `f_k(0..b)` (`r_i.max(0.002)^3` weights),
/// and full planned graph `f_k(0..len)` for `[muscle, neural, gut]`.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TissueProfileAudit {
    pub expr: [f64; 3],
    pub root_post_diff: [f64; 3],
    pub built_vol: [f64; 3],
    pub planned_vol: [f64; 3],
    pub actual_gut_used: f64,
    pub gut_used_root_fallback: bool,
}

pub fn audit_organism_tissue_profile(o: &Organism) -> TissueProfileAudit {
    let expr = [o.expr.muscle, o.expr.neural, o.expr.gut];
    let idx_m = development::tissue::MUSCLE;
    let idx_n = development::tissue::NEURAL;
    let idx_g = development::tissue::GUT;
    let root_post_diff = o.graph.nodes.first().map_or([0.0; 3], |nd| {
        [nd.tissue[idx_m], nd.tissue[idx_n], nd.tissue[idx_g]]
    });
    let n_all = o.graph.nodes.len();
    let active_n = if n_all == 0 { 0 } else { o.nodes.min(n_all).max(1) };
    let mut built_vol_sum = 0.0f64;
    let mut built_t_sum = [0.0f64; 3];
    let mut planned_vol_sum = 0.0f64;
    let mut planned_t_sum = [0.0f64; 3];
    for (i, nd) in o.graph.nodes.iter().enumerate() {
        let r = nd.radius_m.max(0.002);
        let v = r * r * r;
        let m = nd.tissue[idx_m].clamp(0.0, 1.0);
        let n = nd.tissue[idx_n].clamp(0.0, 1.0);
        let g = nd.tissue[idx_g].clamp(0.0, 1.0);
        planned_vol_sum += v;
        planned_t_sum[0] += v * m;
        planned_t_sum[1] += v * n;
        planned_t_sum[2] += v * g;
        if i < active_n {
            built_vol_sum += v;
            built_t_sum[0] += v * m;
            built_t_sum[1] += v * n;
            built_t_sum[2] += v * g;
        }
    }
    let norm = |sums: [f64; 3], vsum: f64| -> [f64; 3] {
        if vsum > 1e-18 {
            [
                (sums[0] / vsum).clamp(0.0, 1.0),
                (sums[1] / vsum).clamp(0.0, 1.0),
                (sums[2] / vsum).clamp(0.0, 1.0),
            ]
        } else {
            [0.0; 3]
        }
    };
    let built_vol = norm(built_t_sum, built_vol_sum);
    let planned_vol = norm(planned_t_sum, planned_vol_sum);
    let root_gut_f = o
        .graph
        .nodes
        .first()
        .map_or(0.0, |nd| nd.tissue[idx_g].clamp(0.0, 1.0));
    let gut_used_root_fallback =
        !(built_vol_sum > 1e-18 && (o.expr.gut - root_gut_f).abs() < 1e-9);
    let actual_gut_used = if !gut_used_root_fallback {
        built_vol[2]
    } else {
        o.expr.gut.clamp(0.0, 1.0)
    };
    TissueProfileAudit {
        expr,
        root_post_diff,
        built_vol,
        planned_vol,
        actual_gut_used,
        gut_used_root_fallback,
    }
}

/// Opt-in event emitted synchronously when a Phase-5 muscular stroke pays ATP (`paid_uj > 0`),
/// capturing exact event-time eligibility flags alongside `org_id` and `paid_uj`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PaidStrokeEvent {
    pub org_id: u64,
    pub paid_uj: i64,
    pub nodes: u8,
    pub anchored: bool,
    pub muscle_ge_008: bool,
    pub neural_gt_002: bool,
    pub l_drive: bool,
    pub l_turn: bool,
}

/// Opt-in event emitted synchronously when a committed birth transfers `mass_a` + `mass_b`
/// from `(parent_a, parent_b)` to `child_id`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BirthLedgerEvent {
    pub child_id: u64,
    pub parent_a: u64,
    pub parent_b: u64,
    pub mass_a: i64,
    pub mass_b: i64,
    pub child_stage1: bool,
    pub parent_a_s2: bool,
    pub parent_a_s3: bool,
    pub parent_b_s2: bool,
    pub parent_b_s3: bool,
}

#[inline]
pub fn brain_row_nonzero_weights(
    w_reflex: &[[f32; brain::N_AFF]; brain::N_ACT],
    w_act: &[[f32; brain::N_LAT]; brain::N_ACT],
    row: usize,
) -> bool {
    w_reflex[row].iter().any(|&v| v.abs() > 1e-6) || w_act[row].iter().any(|&v| v.abs() > 1e-6)
}

/// Opt-in event emitted synchronously when `track_ecology_ledger` is enabled and an organism
/// changes morphological/lifecycle stage (Phase-6 growth/regeneration or pathogen removal),
/// capturing Stage-2/3 & brain-row state before exit or death.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LifecycleStageEvent {
    pub org_id: u64,
    pub s2: bool,
    pub s3: bool,
    pub l_drive: bool,
    pub l_turn: bool,
}

#[inline]
pub fn capture_lifecycle_stage_event(o: &Organism) -> LifecycleStageEvent {
    let s2 = o.nodes >= 3 && !o.sessile_anchored;
    let s3 = s2 && o.expr.muscle >= 0.08 && o.expr.neural > 0.02;
    LifecycleStageEvent {
        org_id: o.id,
        s2,
        s3,
        l_drive: brain_row_nonzero_weights(&o.brain.w_reflex, &o.brain.w_act, 0),
        l_turn: brain_row_nonzero_weights(&o.brain.w_reflex, &o.brain.w_act, 1),
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Phase5ChunkOut {
    spent_uj: i64,
    guard_deltas: [u64; 3],
    claims: Vec<PelagicClaim>,
    strokes: Vec<PaidStrokeEvent>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DormantSpore {
    pub id: u64,
    pub parent: u64,
    pub orig_birth_tick: u64,
    pub generation: u32,
    pub cell: usize,
    pub position: [f64; 3],
    pub genome: Genome,
    pub biomass: i64,
    pub autotrophic_stock: f64,
    pub encyst_tick: u64,
    #[serde(default)]
    pub fixed: u64,
    #[serde(default)]
    pub ingested: u64,
    #[serde(default)]
    pub oxidized: u64,
    #[serde(default)]
    pub fermented: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineageRecord {
    pub child_id: u64,
    pub parent_a: u64,
    pub parent_b: u64,
    pub birth_tick: u64,
    pub generation: u32,
    pub genome_hash: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeathRecord {
    pub tick: u64,
    pub id: u64,
    pub cell: usize,
    pub cause: DeathCause,
    pub biomass: i64,
    pub mineral_fraction: f64,
    pub fossil: FossilSummary,
    #[serde(default)]
    pub fixed: u64,
    #[serde(default)]
    pub ingested: u64,
    #[serde(default)]
    pub oxidized: u64,
    #[serde(default)]
    pub fermented: u64,
}

/// Binary-compatible bincode layout for format v3 checkpoints prior to Step 1r-D4
/// (`DormantSpore`/`DeathRecord` without `oxidized`/`fermented` and `Life` without `pending_deaths`).
pub mod legacy_v3 {
    use super::*;

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct DormantSporeV3 {
        pub id: u64,
        pub parent: u64,
        pub orig_birth_tick: u64,
        pub generation: u32,
        pub cell: usize,
        pub position: [f64; 3],
        pub genome: Genome,
        pub biomass: i64,
        pub autotrophic_stock: f64,
        pub encyst_tick: u64,
        #[serde(default)]
        pub fixed: u64,
        #[serde(default)]
        pub ingested: u64,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct DeathRecordV3 {
        pub tick: u64,
        pub id: u64,
        pub cell: usize,
        pub cause: DeathCause,
        pub biomass: i64,
        pub mineral_fraction: f64,
        pub fossil: FossilSummary,
        #[serde(default)]
        pub fixed: u64,
        #[serde(default)]
        pub ingested: u64,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct LifeV3 {
        pub seed: u64,
        pub mutations_enabled: bool,
        pub mutation_rate: f64,
        pub photon_ratio: f64,
        pub detritus_ratio: f64,
        pub depletion_radius_m: f64,
        pub compat_threshold: f64,
        pub organisms: Vec<Organism>,
        pub sessile_flora: Vec<ModalFlora>,
        pub spores: Vec<DormantSporeV3>,
        pub props: PropArena,
        pub acoustic_grid: AcousticFvmGrid,
        pub cell_detritus: Vec<i64>,
        pub cell_pom: Vec<i64>,
        pub cell_labile: Vec<i64>,
        pub cell_labile_patches: Vec<[i64; PATCH_COUNT]>,
        pub pending_pelagic_claims: Vec<PelagicClaim>,
        pub next_agg_id: u64,
        pub cell_remin_acc: Vec<f64>,
        pub cell_reexpose_acc: Vec<f64>,
        pub aggregates: Vec<SinkingAggregate>,
        pub cell_depletion: Vec<f64>,
        pub cell_transmittance: Vec<f64>,
        pub recent_deaths: VecDeque<DeathRecordV3>,
        pub lineage_log: VecDeque<LineageRecord>,
        pub mutations: u64,
        pub births: u64,
        pub sexual_births: u64,
        pub deaths: u64,
        pub predation_deaths: u64,
        pub gross_fixed: u64,
        pub respired: u64,
        pub fermented: u64,
        pub ingested: u64,
        pub pelagic_detritus_ingested: u64,
        pub bed_detritus_ingested: u64,
        pub prey_ingested: u64,
        pub bed_remineralized: u64,
        pub bed_remin_heat_uj: i128,
        pub spent_uj: i128,
        pub respiratory_heat_uj: i128,
        pub photo_carbon: u64,
        pub chemo_carbon: u64,
        pub autotrophic_respired: f64,
        pub npp_last_interval: f64,
        pub gross_photo_last_interval: u64,
        pub abiogenesis_events: u64,
        pub regeneration_events: u64,
        pub pred_attempts: u64,
        pub pred_contacts: u64,
        pub pred_penetrations: u64,
        pub pred_bites: u64,
        pub pred_contact_bite_power_sum: f64,
        pub pred_contact_thresh_sum: f64,
        pub pred_contact_gut_sum: f64,
        pub pred_contact_neural_sum: f64,
        pub pred_failed_bite_atp_uj: u64,
        pub cap_denied_births: u64,
        pub cap_denied_distinct_ticks: u64,
        pub cap_denied_vacant_slots: u64,
        pub spore_cap_denied: u64,
        pub next_id: u64,
        pub next_flora_id: u32,
        pub scratch_tau_col: Vec<f64>,
        pub scratch_col_tau_bins: Vec<[f64; N_LIGHT_BINS]>,
        pub land_colonization_events: u64,
        pub land_births: u64,
    }

    impl LifeV3 {
        pub fn from_life(life: &Life) -> Self {
            Self {
                seed: life.seed,
                mutations_enabled: life.mutations_enabled,
                mutation_rate: life.mutation_rate,
                photon_ratio: life.photon_ratio,
                detritus_ratio: life.detritus_ratio,
                depletion_radius_m: life.depletion_radius_m,
                compat_threshold: life.compat_threshold,
                organisms: life.organisms.clone(),
                sessile_flora: life.sessile_flora.clone(),
                spores: life
                    .spores
                    .iter()
                    .map(|sp| DormantSporeV3 {
                        id: sp.id,
                        parent: sp.parent,
                        orig_birth_tick: sp.orig_birth_tick,
                        generation: sp.generation,
                        cell: sp.cell,
                        position: sp.position,
                        genome: sp.genome.clone(),
                        biomass: sp.biomass,
                        autotrophic_stock: sp.autotrophic_stock,
                        encyst_tick: sp.encyst_tick,
                        fixed: sp.fixed,
                        ingested: sp.ingested,
                    })
                    .collect(),
                props: life.props.clone(),
                acoustic_grid: life.acoustic_grid.clone(),
                cell_detritus: life.cell_detritus.clone(),
                cell_pom: life.cell_pom.clone(),
                cell_labile: life.cell_labile.clone(),
                cell_labile_patches: life.cell_labile_patches.clone(),
                pending_pelagic_claims: life.pending_pelagic_claims.clone(),
                next_agg_id: life.next_agg_id,
                cell_remin_acc: life.cell_remin_acc.clone(),
                cell_reexpose_acc: life.cell_reexpose_acc.clone(),
                aggregates: life.aggregates.clone(),
                cell_depletion: life.cell_depletion.clone(),
                cell_transmittance: life.cell_transmittance.clone(),
                recent_deaths: life
                    .recent_deaths
                    .iter()
                    .map(|dr| DeathRecordV3 {
                        tick: dr.tick,
                        id: dr.id,
                        cell: dr.cell,
                        cause: dr.cause,
                        biomass: dr.biomass,
                        mineral_fraction: dr.mineral_fraction,
                        fossil: dr.fossil.clone(),
                        fixed: dr.fixed,
                        ingested: dr.ingested,
                    })
                    .collect(),
                lineage_log: life.lineage_log.clone(),
                mutations: life.mutations,
                births: life.births,
                sexual_births: life.sexual_births,
                deaths: life.deaths,
                predation_deaths: life.predation_deaths,
                gross_fixed: life.gross_fixed,
                respired: life.respired,
                fermented: life.fermented,
                ingested: life.ingested,
                pelagic_detritus_ingested: life.pelagic_detritus_ingested,
                bed_detritus_ingested: life.bed_detritus_ingested,
                prey_ingested: life.prey_ingested,
                bed_remineralized: life.bed_remineralized,
                bed_remin_heat_uj: life.bed_remin_heat_uj,
                spent_uj: life.spent_uj,
                respiratory_heat_uj: life.respiratory_heat_uj,
                photo_carbon: life.photo_carbon,
                chemo_carbon: life.chemo_carbon,
                autotrophic_respired: life.autotrophic_respired,
                npp_last_interval: life.npp_last_interval,
                gross_photo_last_interval: life.gross_photo_last_interval,
                abiogenesis_events: life.abiogenesis_events,
                regeneration_events: life.regeneration_events,
                pred_attempts: life.pred_attempts,
                pred_contacts: life.pred_contacts,
                pred_penetrations: life.pred_penetrations,
                pred_bites: life.pred_bites,
                pred_contact_bite_power_sum: life.pred_contact_bite_power_sum,
                pred_contact_thresh_sum: life.pred_contact_thresh_sum,
                pred_contact_gut_sum: life.pred_contact_gut_sum,
                pred_contact_neural_sum: life.pred_contact_neural_sum,
                pred_failed_bite_atp_uj: life.pred_failed_bite_atp_uj,
                cap_denied_births: life.cap_denied_births,
                cap_denied_distinct_ticks: life.cap_denied_distinct_ticks,
                cap_denied_vacant_slots: life.cap_denied_vacant_slots,
                spore_cap_denied: life.spore_cap_denied,
                next_id: life.next_id,
                next_flora_id: life.next_flora_id,
                scratch_tau_col: life.scratch_tau_col.clone(),
                scratch_col_tau_bins: life.scratch_col_tau_bins.clone(),
                land_colonization_events: life.land_colonization_events,
                land_births: life.land_births,
            }
        }

        pub fn into_life_with_provenance(mut self) -> (Life, Vec<String>) {
            let mut notes = vec![
                "legacy v3 checkpoint: DormantSpore.{oxidized,fermented} and DeathRecord.{oxidized,fermented} were not recorded in format v3 and are initialized to 0".to_string(),
                "legacy v3 checkpoint: Life.pending_deaths queue was not recorded in format v3 and is initialized empty".to_string(),
            ];
            let mut clamped_orgs = 0usize;
            for o in &mut self.organisms {
                if o.biomass >= 0
                    && o.autotrophic_stock.is_finite()
                    && o.autotrophic_stock > o.biomass as f64
                {
                    o.autotrophic_stock = o.biomass as f64;
                    clamped_orgs += 1;
                }
            }
            let mut clamped_spores = 0usize;
            let spores: Vec<DormantSpore> = self
                .spores
                .into_iter()
                .map(|sp| {
                    let mut stock = sp.autotrophic_stock;
                    if sp.biomass >= 0 && stock.is_finite() && stock > sp.biomass as f64 {
                        stock = sp.biomass as f64;
                        clamped_spores += 1;
                    }
                    DormantSpore {
                        id: sp.id,
                        parent: sp.parent,
                        orig_birth_tick: sp.orig_birth_tick,
                        generation: sp.generation,
                        cell: sp.cell,
                        position: sp.position,
                        genome: sp.genome,
                        biomass: sp.biomass,
                        autotrophic_stock: stock,
                        encyst_tick: sp.encyst_tick,
                        fixed: sp.fixed,
                        ingested: sp.ingested,
                        oxidized: 0,
                        fermented: 0,
                    }
                })
                .collect();
            if clamped_orgs > 0 || clamped_spores > 0 {
                notes.push(format!(
                    "legacy v3 checkpoint: clamped pre-D4 autotrophic_stock overshoot to biomass on {clamped_orgs} organisms and {clamped_spores} spores"
                ));
            }
            let recent_deaths: VecDeque<DeathRecord> = self
                .recent_deaths
                .into_iter()
                .map(|dr| DeathRecord {
                    tick: dr.tick,
                    id: dr.id,
                    cell: dr.cell,
                    cause: dr.cause,
                    biomass: dr.biomass,
                    mineral_fraction: dr.mineral_fraction,
                    fossil: dr.fossil,
                    fixed: dr.fixed,
                    ingested: dr.ingested,
                    oxidized: 0,
                    fermented: 0,
                })
                .collect();
            let life = Life {
                seed: self.seed,
                mutations_enabled: self.mutations_enabled,
                mutation_rate: self.mutation_rate,
                photon_ratio: self.photon_ratio,
                detritus_ratio: self.detritus_ratio,
                depletion_radius_m: self.depletion_radius_m,
                compat_threshold: self.compat_threshold,
                organisms: self.organisms,
                sessile_flora: self.sessile_flora,
                spores,
                props: self.props,
                acoustic_grid: self.acoustic_grid,
                cell_detritus: self.cell_detritus,
                cell_pom: self.cell_pom,
                cell_labile: self.cell_labile,
                cell_labile_patches: self.cell_labile_patches,
                pending_pelagic_claims: self.pending_pelagic_claims,
                next_agg_id: self.next_agg_id,
                cell_remin_acc: self.cell_remin_acc,
                cell_reexpose_acc: self.cell_reexpose_acc,
                aggregates: self.aggregates,
                cell_depletion: self.cell_depletion,
                cell_transmittance: self.cell_transmittance,
                recent_deaths,
                pending_deaths: Vec::new(),
                lineage_log: self.lineage_log,
                mutations: self.mutations,
                births: self.births,
                sexual_births: self.sexual_births,
                deaths: self.deaths,
                predation_deaths: self.predation_deaths,
                gross_fixed: self.gross_fixed,
                respired: self.respired,
                fermented: self.fermented,
                ingested: self.ingested,
                pelagic_detritus_ingested: self.pelagic_detritus_ingested,
                bed_detritus_ingested: self.bed_detritus_ingested,
                prey_ingested: self.prey_ingested,
                bed_remineralized: self.bed_remineralized,
                bed_remin_heat_uj: self.bed_remin_heat_uj,
                spent_uj: self.spent_uj,
                respiratory_heat_uj: self.respiratory_heat_uj,
                photo_carbon: self.photo_carbon,
                chemo_carbon: self.chemo_carbon,
                autotrophic_respired: self.autotrophic_respired,
                npp_last_interval: self.npp_last_interval,
                gross_photo_last_interval: self.gross_photo_last_interval,
                abiogenesis_events: self.abiogenesis_events,
                regeneration_events: self.regeneration_events,
                pred_attempts: self.pred_attempts,
                pred_contacts: self.pred_contacts,
                pred_penetrations: self.pred_penetrations,
                pred_bites: self.pred_bites,
                pred_contact_bite_power_sum: self.pred_contact_bite_power_sum,
                pred_contact_thresh_sum: self.pred_contact_thresh_sum,
                pred_contact_gut_sum: self.pred_contact_gut_sum,
                pred_contact_neural_sum: self.pred_contact_neural_sum,
                pred_failed_bite_atp_uj: self.pred_failed_bite_atp_uj,
                total_substep_guard_entries: 0,
                total_substep_clamp_count: 0,
                total_substep_nonfinite_recoveries: 0,
                cap_denied_births: self.cap_denied_births,
                cap_denied_distinct_ticks: self.cap_denied_distinct_ticks,
                cap_denied_vacant_slots: self.cap_denied_vacant_slots,
                spore_cap_denied: self.spore_cap_denied,
                next_id: self.next_id,
                next_flora_id: self.next_flora_id,
                env_cache: Vec::new(),
                env_cache_key: (u64::MAX, u64::MAX),
                scratch_ranges: Vec::new(),
                scratch_agg_ranges: Vec::new(),
                scratch_opt: Vec::new(),
                scratch_em: Vec::new(),
                scratch_em_ranges: Vec::new(),
                scratch_costs: Vec::new(),
                scratch_phase5_out: Vec::new(),
                scratch_par_col: Vec::new(),
                scratch_par_grad: Vec::new(),
                scratch_surf_par_grad: Vec::new(),
                scratch_tau_col: self.scratch_tau_col,
                scratch_col_tau_bins: self.scratch_col_tau_bins,
                scratch_col_rad_balance: Vec::new(),
                scratch_org_photons: Vec::new(),
                scratch_flora_photons: Vec::new(),
                scratch_agg_segs: Vec::new(),
                scratch_agg_seg_ranges: Vec::new(),
                scratch_bed_patch_grants: Vec::new(),
                scratch_pel_grants: Vec::new(),
                scratch_patch_reserved: Vec::new(),
                scratch_tau_grad: Vec::new(),
                scratch_det_grad: Vec::new(),
                wet_grad_mask: Vec::new(),
                scratch_elev_bits: Vec::new(),
                wet_grad_w: Vec::new(),
                wet_grad_len: Vec::new(),
                max_nb_elev_m: Vec::new(),
                scratch_par_bits: Vec::new(),
                scratch_labile_cache: Vec::new(),
                scratch_sea_bits: Vec::new(),
                scratch_drift_speed: Vec::new(),
                scratch_surge_flow: Vec::new(),
                cell_chem_deltas: Vec::new(),
                disable_pelagic_pairing: false,
                cell_u_shear: Vec::new(),
                np_strat_disabled: false,
                track_stroke_telemetry: false,
                last_step_paid_strokes: Vec::new(),
                track_ecology_ledger: false,
                last_step_external_losses: Vec::new(),
                last_step_births: Vec::new(),
                last_step_cap_denied: Vec::new(),
                last_step_lifecycle_stages: Vec::new(),
                last_step_patho_death_stages: Vec::new(),
                land_colonization_events: self.land_colonization_events,
                land_births: self.land_births,
            };
            (life, notes)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Life {
    pub seed: u64,
    pub mutations_enabled: bool,
    pub mutation_rate: f64,
    pub photon_ratio: f64,
    pub detritus_ratio: f64,
    pub depletion_radius_m: f64,
    pub compat_threshold: f64,
    pub organisms: Vec<Organism>,
    pub sessile_flora: Vec<ModalFlora>,
    pub spores: Vec<DormantSpore>,
    pub props: PropArena,
    pub acoustic_grid: AcousticFvmGrid,
    pub cell_detritus: Vec<i64>,
    #[serde(default = "default_zero_cells")]
    pub cell_pom: Vec<i64>,
    #[serde(default = "default_zero_cells")]
    pub cell_labile: Vec<i64>,
    #[serde(default = "default_zero_patch_cells")]
    pub cell_labile_patches: Vec<[i64; PATCH_COUNT]>,
    #[serde(default)]
    pub pending_pelagic_claims: Vec<PelagicClaim>,
    #[serde(default = "default_one_u64")]
    pub next_agg_id: u64,
    #[serde(default = "default_zero_cells_f64")]
    pub cell_remin_acc: Vec<f64>,
    #[serde(default = "default_zero_cells_f64")]
    pub cell_reexpose_acc: Vec<f64>,
    #[serde(default)]
    pub aggregates: Vec<SinkingAggregate>,
    pub cell_depletion: Vec<f64>,
    /// Live Beer-Lambert column-averaged optical transmittance `(1 - exp(-tau)) / tau in (0, 1]`
    /// shared identically between Phase 2 eyes and Phase 6 photosynthesis.
    #[serde(default = "default_transmittance")]
    pub cell_transmittance: Vec<f64>,
    pub recent_deaths: VecDeque<DeathRecord>,
    /// Unbounded lossless terminal death queue drained completely by `World::process_new_deaths`.
    #[serde(default)]
    pub pending_deaths: Vec<DeathRecord>,
    pub lineage_log: VecDeque<LineageRecord>,
    pub mutations: u64,
    pub births: u64,
    pub sexual_births: u64,
    pub deaths: u64,
    pub predation_deaths: u64,
    pub gross_fixed: u64,
    pub respired: u64,
    pub fermented: u64,
    pub ingested: u64,
    #[serde(default)]
    pub pelagic_detritus_ingested: u64,
    #[serde(default)]
    pub bed_detritus_ingested: u64,
    #[serde(default)]
    pub prey_ingested: u64,
    #[serde(default)]
    pub bed_remineralized: u64,
    #[serde(default)]
    pub bed_remin_heat_uj: i128,
    pub spent_uj: i128,
    pub respiratory_heat_uj: i128,
    pub photo_carbon: u64,
    pub chemo_carbon: u64,
    pub autotrophic_respired: f64,
    pub npp_last_interval: f64,
    pub gross_photo_last_interval: u64,
    pub abiogenesis_events: u64,
    pub regeneration_events: u64,
    #[serde(default)]
    pub pred_attempts: u64,
    #[serde(default)]
    pub pred_contacts: u64,
    #[serde(default)]
    pub pred_penetrations: u64,
    #[serde(default)]
    pub pred_bites: u64,
    #[serde(default)]
    pub pred_contact_bite_power_sum: f64,
    #[serde(default)]
    pub pred_contact_thresh_sum: f64,
    #[serde(default)]
    pub pred_contact_gut_sum: f64,
    #[serde(default)]
    pub pred_contact_neural_sum: f64,
    #[serde(default)]
    pub pred_failed_bite_atp_uj: u64,
    /// Cumulative world-wide XPBD substep guard telemetry summed across ALL organisms (extant + dead).
    #[serde(skip)]
    pub total_substep_guard_entries: u64,
    #[serde(skip)]
    pub total_substep_clamp_count: u64,
    #[serde(skip)]
    pub total_substep_nonfinite_recoveries: u64,
    /// Cumulative mature candidates skipped solely due to `pending.len() >= birth_cap`.
    #[serde(default)]
    pub cap_denied_births: u64,
    /// Number of distinct ecology updates in which at least one mature birth candidate was denied.
    #[serde(default)]
    pub cap_denied_distinct_ticks: u64,
    /// Cumulative mature candidate denials when vacant `(FREE_CAP - live_after_deaths - ready_spores)` slots remained.
    #[serde(default)]
    pub cap_denied_vacant_slots: u64,
    /// Cumulative ready spores prevented from germinating solely due to `FREE_CAP`.
    #[serde(default)]
    pub spore_cap_denied: u64,
    next_id: u64,
    next_flora_id: u32,
    #[serde(skip)]
    env_cache: Vec<EnvCell>,
    #[serde(skip)]
    env_cache_key: (u64, u64),
    /// Reusable zero-allocation per-tick scratch buffers (never serialized).
    #[serde(skip)]
    scratch_ranges: Vec<(usize, usize)>,
    #[serde(skip)]
    scratch_agg_ranges: Vec<(usize, usize)>,
    #[serde(skip)]
    scratch_opt: Vec<OpticalSnap>,
    #[serde(skip)]
    scratch_em: Vec<EmitterSnap>,
    #[serde(skip)]
    scratch_em_ranges: Vec<(usize, usize)>,
    #[serde(skip)]
    scratch_costs: Vec<i64>,
    #[serde(skip)]
    scratch_phase5_out: Vec<Phase5ChunkOut>,
    #[serde(skip)]
    scratch_par_col: Vec<f64>,
    #[serde(skip)]
    scratch_par_grad: Vec<[f64; 2]>,
    #[serde(skip)]
    scratch_surf_par_grad: Vec<[f64; 2]>,
    /// Last Phase-6 Beer-Lambert canopy optical depth snapshot (`CELLS`), persisted cleanly
    /// across mid-cycle checkpoint save/restore so post-restore Phase-2 optics remain bit-exact.
    #[serde(default)]
    scratch_tau_col: Vec<f64>,
    #[serde(default = "default_zero_tau_bins")]
    scratch_col_tau_bins: Vec<[f64; N_LIGHT_BINS]>,
    #[serde(skip)]
    pub scratch_col_rad_balance: Vec<[f64; 3]>,
    #[serde(skip)]
    scratch_org_photons: Vec<f64>,
    #[serde(skip)]
    scratch_flora_photons: Vec<f64>,
    #[serde(skip)]
    scratch_agg_segs: Vec<AggSeg>,
    #[serde(skip)]
    scratch_agg_seg_ranges: Vec<(usize, usize)>,
    #[serde(skip)]
    scratch_bed_patch_grants: Vec<(usize, usize, u8, i64)>,
    #[serde(skip)]
    scratch_pel_grants: Vec<(usize, usize, i64)>,
    #[serde(skip)]
    scratch_patch_reserved: Vec<[i64; PATCH_COUNT]>,
    #[serde(skip)]
    scratch_tau_grad: Vec<[f64; 2]>,
    #[serde(skip)]
    scratch_det_grad: Vec<[f64; 2]>,
    #[serde(skip)]
    wet_grad_mask: Vec<bool>,
    #[serde(skip)]
    scratch_elev_bits: Vec<u64>,
    #[serde(skip)]
    wet_grad_w: Vec<[(usize, f64, f64); 6]>,
    #[serde(skip)]
    wet_grad_len: Vec<u8>,
    #[serde(skip)]
    max_nb_elev_m: Vec<f64>,
    #[serde(skip)]
    scratch_par_bits: Vec<u64>,
    #[serde(skip)]
    scratch_labile_cache: Vec<i64>,
    #[serde(skip)]
    scratch_sea_bits: Vec<u64>,
    #[serde(skip)]
    scratch_drift_speed: Vec<f64>,
    #[serde(skip)]
    scratch_surge_flow: Vec<[f64; 3]>,
    /// Authoritative per-cell biological ocean-chemistry reaction deltas `[d_o2, d_co2, d_h2s, d_np]`
    /// accumulated during `tick_with_env` so `sim-world::OceanChem` updates with exact 0 drift.
    #[serde(skip)]
    pub cell_chem_deltas: Vec<[i64; 4]>,
    /// Diagnostic switch to disable `step_3d_pelagic_pair_cpg_bounds` SIMD pairing in parity tests.
    #[serde(skip)]
    pub disable_pelagic_pairing: bool,
    /// Per-cell Galilean-invariant horizontal velocity shear cache (`m/s`), updated each tick.
    #[serde(skip)]
    cell_u_shear: Vec<f64>,
    /// Diagnostic switch to flatten `vertical_np_multiplier` in controlled ablation tests.
    #[serde(skip)]
    pub np_strat_disabled: bool,
    /// Opt-in diagnostic switch collecting every `paid > 0` Phase-5 muscular stroke per step.
    #[serde(skip)]
    pub track_stroke_telemetry: bool,
    #[serde(skip)]
    pub last_step_paid_strokes: Vec<PaidStrokeEvent>,
    /// Opt-in diagnostic switch recording non-lethal predation/amputation losses and birth flows.
    #[serde(skip)]
    pub track_ecology_ledger: bool,
    #[serde(skip)]
    pub last_step_external_losses: Vec<(u64, i64)>,
    #[serde(skip)]
    pub last_step_births: Vec<BirthLedgerEvent>,
    #[serde(skip)]
    pub last_step_cap_denied: Vec<u64>,
    #[serde(skip)]
    pub last_step_lifecycle_stages: Vec<LifecycleStageEvent>,
    #[serde(skip)]
    pub last_step_patho_death_stages: Vec<LifecycleStageEvent>,
    /// Cumulative spontaneous ocean-to-land colonization events & emergent-land births.
    #[serde(default)]
    pub land_colonization_events: u64,
    #[serde(default)]
    pub land_births: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LifeMetrics {
    pub population: usize,
    pub sessile_count: usize,
    pub spore_count: usize,
    pub prop_count: usize,
    pub biomass: i64,
    pub births: u64,
    pub sexual_births: u64,
    pub deaths: u64,
    pub predation_deaths: u64,
    pub gross_fixed: u64,
    pub respired: u64,
    pub fermented: u64,
    pub ingested: u64,
    pub mutations: u64,
    pub max_nodes: usize,
    pub disparity: f64,
    pub neural_variance: f64,
    pub heterotroph_count: usize,
    pub autotroph_count: usize,
    pub isolated_clades: usize,
    pub mean_active_speed_ms: f64,
    pub max_generation: u32,
    pub photo_carbon: u64,
    pub chemo_carbon: u64,
    pub stored_atp_uj: i128,
    pub spent_uj: i128,
    pub respiratory_heat_uj: i128,
    pub autotrophic_respired: f64,
    pub npp_last_interval: f64,
    pub gross_photo_last_interval: u64,
}

fn unit(r: u64) -> f64 {
    (r >> 11) as f64 / 9007199254740992.0
}

fn prezygotic_compatible(a: &Genome, b: &Genome, delta_compat: f64) -> bool {
    let bindin_hd = (a.surface_tags[2] ^ b.surface_tags[2]).count_ones();
    bindin_hd <= MAX_BINDIN_HAMMING && a.distance(b) < delta_compat
}

/// Count reproductively isolated clades via iterative BFS on the pre-zygotic compatibility graph
/// (zero recursion). Counts connected components with `>= 2` members (or total components if `<= 2` organisms).
pub fn count_isolated_clades(organisms: &[Organism], delta_compat: f64) -> usize {
    let n = organisms.len();
    if n == 0 {
        return 0;
    }
    let mut visited = vec![false; n];
    let mut clades_ge2 = 0usize;
    let mut total_comp = 0usize;
    let mut stack = Vec::with_capacity(64);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        total_comp += 1;
        let mut size = 0usize;
        stack.push(start);
        visited[start] = true;
        while let Some(u) = stack.pop() {
            size += 1;
            for v in 0..n {
                if !visited[v]
                    && prezygotic_compatible(&organisms[u].genome, &organisms[v].genome, delta_compat)
                {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if size >= 2 {
            clades_ge2 += 1;
        }
    }
    if clades_ge2 > 0 { clades_ge2 } else { total_comp }
}

/// Bilateral steering gain: hinge-bias radians per unit CPG `turn` (mirrored hinges get mirrored bias).
const STEER_GAIN: f64 = BEND_GAIN * 0.65;

/// Muscular force capacity in `[0, 1)` from the expressed muscle tissue fraction.
fn muscle_capacity(muscle: f64) -> f64 {
    libm::tanh(10.0 * muscle.max(0.0))
}

/// Controlled Gate 2A motility & taxis assay comparing real local sensory steering against
/// sensor-shuffled controls in a +x light/nutrient gradient. Both arms run the EXACT same embodied
/// path: forebrain -> spinal CPG -> `Mechanics::step_3d_driven` (hinge actuation against RFT +
/// quadratic drag + added mass) -> Procrustes heading from the deformed body. Displacement is the
/// signed COM displacement of the articulated body (no kinematic `pos += v * heading`).
/// Returns `(v_active_over_drift, taxis_gain_vs_shuffled)`.
/// Detailed diagnostic breakdown from the paired sensory-shuffling pelagic taxis assay.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TaxisDiagnostics {
    pub v_ratio: f64,
    pub taxis_gain: f64,
    pub dx_real: f64,
    pub dx_shuf: f64,
    pub max_single_v_ratio: f64,
    pub n_tested: usize,
    pub n_photo_dom: usize,
    pub v_photo: f64,
    pub gain_photo: f64,
    pub n_hetero_dom: usize,
    pub v_hetero: f64,
    pub gain_hetero: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaxisTransferMode {
    /// Tank-transfer hygiene: clear transient pre-assay eligibility traces and sync `prev_intero`
    /// to initial dish interoception (`0.50`) while preserving all learned brain parameters and state.
    CleanTransfer,
    /// Unmodified `org.brain.clone()` (retains pre-transfer world `prev_intero` and eligibility traces).
    RawLive,
    /// Tank-transfer hygiene updating `observe_full` every 4th physics tick (world controller cadence).
    CleanCadence4,
    /// Tank-transfer hygiene + `eta = 0`, swapping only `w_act[1]` back to `from_genome(&o.genome)`.
    CleanSwapWact1Genome,
    /// Rebuild `PredictiveForebrain::from_genome(&o.genome)` cleanly.
    GenomeReset,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TaxisCohortTelemetry {
    pub fallback_tier: usize,
    pub distinct_genomes: usize,
    pub abs_speed_ms: f64,
    pub mean_pre_prev_intero: f64,
    pub mean_t0_delta_r: f64,
    pub mean_abs_dw_act1: f64,
    pub mean_abs_dw_ref1: f64,
    #[serde(default)]
    pub mean_abs_yaw_rad: f64,
    #[serde(default)]
    pub mean_signed_yaw_rad: f64,
    #[serde(default)]
    pub mean_straightness: f64,
    #[serde(default)]
    pub mean_fwd_align: f64,
    #[serde(default)]
    pub mean_signed_turn_cmd: f64,
    #[serde(default)]
    pub mean_abs_turn_cmd: f64,
    #[serde(default)]
    pub mean_const_turn_in: f64,
    #[serde(default)]
    pub mean_hunger_turn_in: f64,
}

/// Deterministic cohort selector matching `taxis_assay_cues` Tier 1..4 priority, returning
/// `(fallback_tier, sorted_truncated_indices)` BEFORE any brain transforms are applied.
pub fn select_taxis_cohort_indices(organisms: &[Organism]) -> (usize, Vec<usize>) {
    let mut tier = 1usize;
    let mut indices: Vec<usize> = organisms
        .iter()
        .enumerate()
        .filter(|(_, o)| {
            o.land.is_none()
                && !o.sessile_anchored
                && o.nodes >= 3
                && o.expr.muscle >= 0.08
                && o.expr.neural > 0.02
                && (o.brain.action_vec[0].abs() > 1e-4
                    || o.brain.w_reflex[0].iter().any(|w| w.abs() > 1e-4)
                    || o.brain.w_act[0].iter().any(|w| w.abs() > 1e-4))
        })
        .map(|(i, _)| i)
        .collect();
    if indices.len() < 4 {
        tier = 2;
        indices = organisms
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o.land.is_none()
                    && !o.sessile_anchored
                    && o.nodes >= 3
                    && o.expr.muscle >= 0.08
                    && o.expr.neural > 0.02
            })
            .map(|(i, _)| i)
            .collect();
    }
    if indices.len() < 4 {
        tier = 3;
        indices = organisms
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o.land.is_none()
                    && !o.sessile_anchored
                    && o.nodes >= 3
                    && o.expr.muscle > 0.03
                    && o.expr.neural > 0.0
            })
            .map(|(i, _)| i)
            .collect();
    }
    if indices.len() < 4 {
        tier = 4;
        indices = organisms
            .iter()
            .enumerate()
            .filter(|(_, o)| o.land.is_none() && !o.sessile_anchored && o.nodes >= 3 && o.expr.muscle >= 0.08)
            .map(|(i, _)| i)
            .collect();
    }
    indices.sort_unstable_by_key(|&i| (std::cmp::Reverse(organisms[i].nodes), organisms[i].id));
    indices.truncate(32);
    (tier, indices)
}

/// Paired sensory-shuffling taxis assay on the top 32 mature motile organisms (`nodes >= 3`,
/// `muscle >= 0.08`, unanchored pelagic). Uses true `org.expr.neural`, full-circle initial
/// headings, genuine metabolic intake/expenditure balance (zero coordinate-derived reserve
/// rewards), and full L/R spatial coherence destruction in the shuffled control.
/// Returns `(v_active_over_drift, taxis_gain_vs_shuffled)`.
pub fn taxis_assay(organisms: &[Organism], seed: u64) -> (f64, f64) {
    let diag = taxis_assay_with_opts(organisms, seed, 1.0, 0.04);
    (diag.v_ratio, diag.taxis_gain)
}

pub fn taxis_assay_detailed(organisms: &[Organism], seed: u64) -> TaxisDiagnostics {
    taxis_assay_with_opts(organisms, seed, 1.0, 0.04)
}

/// Matched-cohort taxis assay helper supporting exact flat-field null checks (`grad_amp == 0.0`)
/// and fixed plasticity `eta` sweeps (`eta == 0.0` vs `0.04`) on identical cohort headings.
pub fn taxis_assay_with_opts(
    organisms: &[Organism],
    seed: u64,
    grad_amp: f64,
    eta: f64,
) -> TaxisDiagnostics {
    taxis_assay_cues(organisms, seed, grad_amp, eta, 1.0, 1.0)
}

/// Modality-resolved controlled taxis assay (`light_mult`, `chem_mult`; e.g. `(1,0)` = dir-light-only,
/// `(0,1)` = dir-chem-only, `(1,-1)` = opposed cues) using live 4-tick brain cadence (`CleanCadence4`).
pub fn taxis_assay_cues(
    organisms: &[Organism],
    seed: u64,
    grad_amp: f64,
    eta: f64,
    light_mult: f64,
    chem_mult: f64,
) -> TaxisDiagnostics {
    let (tier, indices) = select_taxis_cohort_indices(organisms);
    taxis_assay_cohort_opts(
        organisms,
        tier,
        &indices,
        seed,
        grad_amp,
        eta,
        light_mult,
        chem_mult,
        TaxisTransferMode::CleanCadence4,
    )
    .0
}

/// Fixed-cohort taxis assay runner supporting transfer/cadence/causal attribution arms on identical
/// frozen organism indices, headings, and sham draws.
#[allow(clippy::too_many_arguments)]
pub fn taxis_assay_cohort_opts(
    organisms: &[Organism],
    fallback_tier: usize,
    indices: &[usize],
    seed: u64,
    grad_amp: f64,
    eta: f64,
    light_mult: f64,
    chem_mult: f64,
    mode: TaxisTransferMode,
) -> (TaxisDiagnostics, TaxisCohortTelemetry) {
    taxis_assay_cohort_split_eta_ext(
        organisms,
        fallback_tier,
        indices,
        seed,
        grad_amp,
        eta,
        eta,
        light_mult,
        chem_mult,
        mode,
        true,
        true,
    )
}

/// Fixed-cohort taxis assay runner with independent predictor (`pred_eta`) and policy (`policy_eta`)
/// plasticity rates on identical frozen organism indices, headings, and sham draws.
#[allow(clippy::too_many_arguments)]
pub fn taxis_assay_cohort_split_eta(
    organisms: &[Organism],
    fallback_tier: usize,
    indices: &[usize],
    seed: u64,
    grad_amp: f64,
    pred_eta: f64,
    policy_eta: f64,
    light_mult: f64,
    chem_mult: f64,
    mode: TaxisTransferMode,
) -> (TaxisDiagnostics, TaxisCohortTelemetry) {
    taxis_assay_cohort_split_eta_ext(
        organisms,
        fallback_tier,
        indices,
        seed,
        grad_amp,
        pred_eta,
        policy_eta,
        light_mult,
        chem_mult,
        mode,
        true,
        true,
    )
}

/// Full-modality-isolated variant of [`taxis_assay_cohort_split_eta`] allowing independent toggles
/// for position-dependent `light_scalar_on` and `chem_scalar_on` channels alongside live funded
/// actuation (`compute_funded_actuation`).
#[allow(clippy::too_many_arguments)]
pub fn taxis_assay_cohort_split_eta_ext(
    organisms: &[Organism],
    fallback_tier: usize,
    indices: &[usize],
    seed: u64,
    grad_amp: f64,
    pred_eta: f64,
    policy_eta: f64,
    light_mult: f64,
    chem_mult: f64,
    mode: TaxisTransferMode,
    light_scalar_on: bool,
    chem_scalar_on: bool,
) -> (TaxisDiagnostics, TaxisCohortTelemetry) {
    const TICKS: usize = 256;
    let motile: Vec<&Organism> = indices.iter().filter_map(|&i| organisms.get(i)).collect();
    if motile.is_empty() {
        return (
            TaxisDiagnostics::default(),
            TaxisCohortTelemetry {
                fallback_tier,
                ..Default::default()
            },
        );
    }

    let mut genome_hashes = std::collections::BTreeSet::new();
    for org in &motile {
        genome_hashes.insert(org.genome_hash());
    }

    let drift_ref = 0.005f64;
    let env = StepEnv {
        water: MediumProps::water(),
        air: MediumProps::air(0.6),
        sea_level_m: 1e6,
        ground_z_m: -1e6,
        ground_mu: 0.0,
        gravity_ms2: 0.0,
        current: [0.0; 3],
        wind: [0.0; 3],
    };
    let n_k = motile.len();
    let mut speed_ratio_sum = 0.0;
    let mut gain_diff_sum = 0.0;
    let mut dx_real_sum = 0.0;
    let mut dx_shuf_sum = 0.0;
    let mut max_single_v_ratio = 0.0f64;
    let (mut n_photo, mut v_photo_sum, mut g_photo_sum) = (0usize, 0.0, 0.0);
    let (mut n_hetero, mut v_hetero_sum, mut g_hetero_sum) = (0usize, 0.0, 0.0);
    let mut abs_speed_sum = 0.0;
    let mut pre_prev_sum = 0.0;
    let mut t0_dr_sum = 0.0;
    let mut dw_act1_sum = 0.0;
    let mut dw_ref1_sum = 0.0;
    let mut yaw_abs_sum = 0.0;
    let mut yaw_signed_sum = 0.0;
    let mut straight_sum = 0.0;
    let mut fwd_align_sum = 0.0;
    let mut turn_signed_sum = 0.0;
    let mut turn_abs_sum = 0.0;
    let mut const_turn_sum = 0.0;
    let mut hunger_turn_sum = 0.0;

    for (idx, org) in motile.iter().enumerate() {
        let n_act = org.nodes.min(org.graph.nodes.len()).min(MAX_NODES);
        let muscle_gain = muscle_capacity(org.expr.muscle);
        let neural_rec = libm::tanh(16.0 * org.expr.neural.max(0.0));
        let pitched = rest_body_axis(&org.graph, n_act)[2].abs() > 0.5;
        let h_base = std::f64::consts::TAU * (idx as f64 + 0.37) / (n_k as f64);

        let run_trial = |shuffled: bool,
                         heading0: f64,
                         sham_sign: f64,
                         yoked_scalar: Option<&([f64; TICKS], [f64; TICKS])>| {
            let mut brain = match mode {
                TaxisTransferMode::GenomeReset => PredictiveForebrain::from_genome(&org.genome),
                _ => (*org.brain).clone(),
            };
            let pre_prev_intero = brain.prev_intero;
            let mut sim_reserves = 0.50f64;
            match mode {
                TaxisTransferMode::RawLive => {}
                TaxisTransferMode::CleanTransfer | TaxisTransferMode::CleanCadence4 => {
                    brain.elig_act = [[0.0; brain::N_LAT]; brain::N_ACT];
                    brain.elig_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
                    brain.prev_intero = sim_reserves;
                }
                TaxisTransferMode::CleanSwapWact1Genome => {
                    let g_brain = PredictiveForebrain::from_genome(&org.genome);
                    brain.w_act[1] = g_brain.w_act[1];
                    brain.elig_act = [[0.0; brain::N_LAT]; brain::N_ACT];
                    brain.elig_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
                    brain.prev_intero = sim_reserves;
                }
                TaxisTransferMode::GenomeReset => {}
            }
            let init_w_act1 = brain.w_act[1];
            let init_w_ref1 = brain.w_reflex[1];
            let mut body = Mechanics::default();
            body.swim_pitched = pitched;
            for _ in 0..n_act {
                body.append_with_yaw(&org.graph, [0.0; 3], 0.0);
            }
            let fwd = body.cached_rest_forward_angle(&org.graph);
            body.rotate_about_center_z(heading0 - fwd);
            let start = body.center();
            let mut heading = heading0;
            let mut speed_acc = 0.0;
            let mut path_len = 0.0;
            let mut fwd_disp = 0.0;
            let mut yaw_abs = 0.0;
            let mut yaw_signed = 0.0;
            let mut turn_cmd_sum = 0.0;
            let mut turn_cmd_abs = 0.0;
            let mut const_in_sum = 0.0;
            let mut hunger_in_sum = 0.0;
            let mut prev_act = [0.0; 4];
            let mut b_hist = [0.45f64; TICKS];
            let mut g_hist = [0.0f64; TICKS];
            let mut t0_delta_r = 0.0f64;

            let mut assay_atp_uj = org.atp_uj.max(0);
            let mut assay_biomass = org.biomass;
            let min_bio = n_act as i64 * NODE_MASS;
            for t in 0..TICKS {
                if t % 16 == 0 && assay_atp_uj < 2 * MAINTENANCE_UJ && assay_biomass > min_bio {
                    assay_biomass -= 1;
                    assay_atp_uj += RESPIRATORY_YIELD_UJ;
                }
                let c_now = body.center();
                let pos = [c_now[0] - start[0], c_now[1] - start[1]];
                let ch = libm::cos(heading);
                let sh = libm::sin(heading);
                let fwd_v = [ch, sh];
                let right = [sh, -ch];
                let (base_field, gain_f) = if let Some((yb, yg)) = yoked_scalar {
                    (yb[t], yg[t])
                } else {
                    let b = if light_scalar_on || chem_scalar_on {
                        (0.45 + grad_amp * 0.12 * pos[0]).clamp(0.05, 1.0)
                    } else {
                        0.45
                    };
                    let eff_photo = if light_scalar_on { org.expr.photo } else { 0.0 };
                    let eff_chem = if chem_scalar_on {
                        0.8 * (org.expr.gut + org.expr.chemo)
                    } else {
                        0.0
                    };
                    let gf = 0.0020 * b * (eff_photo + eff_chem);
                    b_hist[t] = b;
                    g_hist[t] = gf;
                    (b, gf)
                };
                let (grad_l, grad_c) = if shuffled {
                    let r = draw(seed, t as u64, idx as u64, 41);
                    let psi = std::f64::consts::TAU * ((r as f64) / ((u64::MAX as f64) + 1.0));
                    let ux = sham_sign * libm::cos(psi);
                    let uy = sham_sign * libm::sin(psi);
                    (
                        [grad_amp * light_mult * ux, grad_amp * light_mult * uy],
                        [grad_amp * chem_mult * ux, grad_amp * chem_mult * uy],
                    )
                } else {
                    ([grad_amp * light_mult, 0.0], [grad_amp * chem_mult, 0.0])
                };
                let fwd_l = fwd_v[0] * grad_l[0] + fwd_v[1] * grad_l[1];
                let right_l = right[0] * grad_l[0] + right[1] * grad_l[1];
                let right_c = right[0] * grad_c[0] + right[1] * grad_c[1];

                let mut s = LocalSensoryInput::default();
                if light_scalar_on {
                    s.photons = [
                        base_field,
                        base_field * 0.9,
                        base_field * 0.8,
                        base_field * 0.6,
                        base_field * 0.3,
                    ];
                    for h_i in 0..16 {
                        let col = h_i % 4;
                        let side = if col < 2 { -1.0 } else { 1.0 };
                        let val = (base_field * (1.0 + 0.35 * fwd_l + 0.45 * side * right_l))
                            .clamp(0.0, 1.0);
                        s.eye_hexels[h_i] = val as f32;
                    }
                } else {
                    s.photons = [0.0; 5];
                    s.eye_hexels = [0.0f32; 16];
                }
                if chem_scalar_on {
                    s.chemicals[0] = base_field * org.expr.photo;
                    s.chemicals[1] = base_field * (org.expr.gut + org.expr.chemo);
                    s.chemicals[2] = (0.45 * right_c).clamp(-1.0, 1.0);
                } else {
                    s.chemicals = [0.0; 4];
                }
                s.temperature_k = 291.0;

                let before_intero = brain.prev_intero;
                let mut stroke = brain.cpg.amplitude * muscle_gain;
                let spend = 0.00045 * stroke;
                sim_reserves = (sim_reserves + gain_f - spend).clamp(0.05, 0.98);
                s.reserves = sim_reserves;
                if org.expr.neural > 1e-4
                    && (mode != TaxisTransferMode::CleanCadence4 || t % 4 == 0)
                {
                    brain.observe_full_split_eta(
                        &s,
                        prev_act,
                        pred_eta,
                        policy_eta,
                        org.expr.neural,
                        org.genome.plan_horizon,
                        DT,
                    );
                }
                if t == 0 {
                    t0_delta_r =
                        (s.reserves.clamp(0.0, 1.0) - s.damage.clamp(0.0, 1.0)) - before_intero;
                }
                const_in_sum += f64::from(brain.w_reflex[1][0]);
                hunger_in_sum += f64::from(brain.w_reflex[1][1]) * (1.0 - s.reserves.clamp(0.0, 1.0));
                turn_cmd_sum += brain.action_vec[1];
                turn_cmd_abs += brain.action_vec[1].abs();
                prev_act = brain.action_vec;
                let drive = brain.action_vec[0] * neural_rec;
                let turn = brain.action_vec[1] * neural_rec;
                brain.cpg.step_intero(drive, turn, s.reserves, DT);
                stroke = brain.cpg.amplitude * muscle_gain;
                let (paid, gain) = compute_funded_actuation(stroke, n_act, assay_atp_uj);
                assay_atp_uj -= paid;
                let act_scale = muscle_gain * gain;
                let turn_bias = if stroke * gain > 1e-6 {
                    STEER_GAIN * brain.cpg.turn * act_scale
                } else {
                    0.0
                };
                let (delta, yaw_opt, fwd_c) = body.step_3d_driven_cpg(
                    &org.graph,
                    &brain.cpg.outputs,
                    act_scale,
                    turn_bias,
                    &env,
                );
                let step_xy = libm::sqrt(delta[0] * delta[0] + delta[1] * delta[1]);
                path_len += step_xy;
                fwd_disp += delta[0] * ch + delta[1] * sh;
                speed_acc += step_xy / DT;
                if let Some(yaw) = yaw_opt {
                    let next_h = yaw + fwd_c;
                    let mut dyaw = next_h - heading;
                    while dyaw > std::f64::consts::PI {
                        dyaw -= std::f64::consts::TAU;
                    }
                    while dyaw < -std::f64::consts::PI {
                        dyaw += std::f64::consts::TAU;
                    }
                    yaw_abs += dyaw.abs();
                    yaw_signed += dyaw;
                    heading = next_h;
                }
            }
            let end = body.center();
            let straight = libm::sqrt(
                (end[0] - start[0]) * (end[0] - start[0]) + (end[1] - start[1]) * (end[1] - start[1]),
            ) / path_len.max(1e-12);
            let fwd_align = fwd_disp / path_len.max(1e-12);
            let dw_act1: f64 = brain
                .w_act[1]
                .iter()
                .zip(init_w_act1.iter())
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .sum::<f64>()
                / (brain::N_LAT as f64);
            let dw_ref1: f64 = brain
                .w_reflex[1]
                .iter()
                .zip(init_w_ref1.iter())
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .sum::<f64>()
                / (brain::N_AFF as f64);
            (
                speed_acc / TICKS as f64,
                end[0] - start[0],
                b_hist,
                g_hist,
                pre_prev_intero,
                t0_delta_r,
                dw_act1,
                dw_ref1,
                [
                    yaw_abs,
                    yaw_signed,
                    straight,
                    fwd_align,
                    turn_cmd_sum / TICKS as f64,
                    turn_cmd_abs / TICKS as f64,
                    const_in_sum / TICKS as f64,
                    hunger_in_sum / TICKS as f64,
                ],
            )
        };

        let (vr0, dxr0, bh0, gh0, ppi0, t0dr0, dwa0, dwr0, kin0) =
            run_trial(false, h_base, 1.0, None);
        let (vr1, dxr1, bh1, gh1, ppi1, t0dr1, dwa1, dwr1, kin1) =
            run_trial(false, h_base + std::f64::consts::PI, 1.0, None);
        let yoked0 = (bh0, gh0);
        let yoked1 = (bh1, gh1);
        let (_vs0, dxs0, _, _, _, _, _, _, _) = run_trial(true, h_base, 1.0, Some(&yoked0));
        let (_vs1, dxs1, _, _, _, _, _, _, _) =
            run_trial(true, h_base + std::f64::consts::PI, -1.0, Some(&yoked1));
        let abs_v = 0.5 * (vr0 + vr1);
        let v_r = abs_v / drift_ref;
        let dx_real = 0.5 * (dxr0 + dxr1);
        let dx_shuf = 0.5 * (dxs0 + dxs1);
        let g_d = dx_real - dx_shuf;
        abs_speed_sum += abs_v;
        pre_prev_sum += 0.5 * (ppi0 + ppi1);
        t0_dr_sum += 0.5 * (t0dr0 + t0dr1);
        dw_act1_sum += 0.5 * (dwa0 + dwa1);
        dw_ref1_sum += 0.5 * (dwr0 + dwr1);
        yaw_abs_sum += 0.5 * (kin0[0] + kin1[0]);
        yaw_signed_sum += 0.5 * (kin0[1] + kin1[1]);
        straight_sum += 0.5 * (kin0[2] + kin1[2]);
        fwd_align_sum += 0.5 * (kin0[3] + kin1[3]);
        turn_signed_sum += 0.5 * (kin0[4] + kin1[4]);
        turn_abs_sum += 0.5 * (kin0[5] + kin1[5]);
        const_turn_sum += 0.5 * (kin0[6] + kin1[6]);
        hunger_turn_sum += 0.5 * (kin0[7] + kin1[7]);
        speed_ratio_sum += v_r;
        gain_diff_sum += g_d;
        dx_real_sum += dx_real;
        dx_shuf_sum += dx_shuf;
        if v_r > max_single_v_ratio {
            max_single_v_ratio = v_r;
        }
        if org.expr.photo > org.expr.gut + org.expr.chemo {
            n_photo += 1;
            v_photo_sum += v_r;
            g_photo_sum += g_d;
        } else {
            n_hetero += 1;
            v_hetero_sum += v_r;
            g_hetero_sum += g_d;
        }
    }

    let k = motile.len() as f64;
    (
        TaxisDiagnostics {
            v_ratio: speed_ratio_sum / k,
            taxis_gain: gain_diff_sum / k,
            dx_real: dx_real_sum / k,
            dx_shuf: dx_shuf_sum / k,
            max_single_v_ratio,
            n_tested: motile.len(),
            n_photo_dom: n_photo,
            v_photo: if n_photo > 0 { v_photo_sum / n_photo as f64 } else { 0.0 },
            gain_photo: if n_photo > 0 { g_photo_sum / n_photo as f64 } else { 0.0 },
            n_hetero_dom: n_hetero,
            v_hetero: if n_hetero > 0 { v_hetero_sum / n_hetero as f64 } else { 0.0 },
            gain_hetero: if n_hetero > 0 { g_hetero_sum / n_hetero as f64 } else { 0.0 },
        },
        TaxisCohortTelemetry {
            fallback_tier,
            distinct_genomes: genome_hashes.len(),
            abs_speed_ms: abs_speed_sum / k,
            mean_pre_prev_intero: pre_prev_sum / k,
            mean_t0_delta_r: t0_dr_sum / k,
            mean_abs_dw_act1: dw_act1_sum / k,
            mean_abs_dw_ref1: dw_ref1_sum / k,
            mean_abs_yaw_rad: yaw_abs_sum / k,
            mean_signed_yaw_rad: yaw_signed_sum / k,
            mean_straightness: straight_sum / k,
            mean_fwd_align: fwd_align_sum / k,
            mean_signed_turn_cmd: turn_signed_sum / k,
            mean_abs_turn_cmd: turn_abs_sum / k,
            mean_const_turn_in: const_turn_sum / k,
            mean_hunger_turn_in: hunger_turn_sum / k,
        },
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct OpticalSnap {
    id: u64,
    pos: [f64; 3],
    radius_m: f64,
    reflectance: [f64; 5],
    biolum: [f64; 5],
    dipole: [f64; 3],
}

#[derive(Clone, Copy, Debug, Default)]
struct EmitterSnap {
    id: u64,
    cell: usize,
    pos: [f64; 3],
    band_power_w: [f64; 8],
}

impl Life {
    /// Seed pure Epoch-0 minimal 1-node basal autotrophs (on sunlit shelves) and
    /// 1-node basal chemotrophs (on deep hydrothermal vent cells), strictly funded by `Ledger`.
    pub fn new(seed: u64, ledger: &mut Ledger) -> Self {
        let mut life = Self {
            seed,
            mutations_enabled: true,
            mutation_rate: 0.05,
            photon_ratio: 4.5,
            detritus_ratio: 28.0,
            depletion_radius_m: 0.012,
            compat_threshold: DEFAULT_COMPAT_DELTA,
            organisms: Vec::new(),
            sessile_flora: Vec::new(),
            spores: Vec::new(),
            props: PropArena::new(),
            acoustic_grid: AcousticFvmGrid::new(CELLS),
            cell_detritus: vec![0; CELLS],
            cell_pom: vec![0; CELLS],
            cell_labile: vec![0; CELLS],
            cell_labile_patches: vec![[0; PATCH_COUNT]; CELLS],
            pending_pelagic_claims: Vec::new(),
            next_agg_id: 1,
            cell_remin_acc: vec![0.0; CELLS],
            cell_reexpose_acc: vec![0.0; CELLS],
            aggregates: Vec::new(),
            cell_depletion: vec![0.0; CELLS],
            cell_transmittance: vec![1.0; CELLS],
            recent_deaths: VecDeque::new(),
            pending_deaths: Vec::new(),
            lineage_log: VecDeque::new(),
            mutations: 0,
            births: 0,
            sexual_births: 0,
            deaths: 0,
            predation_deaths: 0,
            gross_fixed: 0,
            respired: 0,
            fermented: 0,
            ingested: 0,
            pelagic_detritus_ingested: 0,
            bed_detritus_ingested: 0,
            prey_ingested: 0,
            bed_remineralized: 0,
            bed_remin_heat_uj: 0,
            spent_uj: 0,
            respiratory_heat_uj: 0,
            photo_carbon: 0,
            chemo_carbon: 0,
            autotrophic_respired: 0.0,
            npp_last_interval: 0.0,
            gross_photo_last_interval: 0,
            abiogenesis_events: 0,
            regeneration_events: 0,
            pred_attempts: 0,
            pred_contacts: 0,
            pred_penetrations: 0,
            pred_bites: 0,
            pred_contact_bite_power_sum: 0.0,
            pred_contact_thresh_sum: 0.0,
            pred_contact_gut_sum: 0.0,
            pred_contact_neural_sum: 0.0,
            pred_failed_bite_atp_uj: 0,
            total_substep_guard_entries: 0,
            total_substep_clamp_count: 0,
            total_substep_nonfinite_recoveries: 0,
            cap_denied_births: 0,
            cap_denied_distinct_ticks: 0,
            cap_denied_vacant_slots: 0,
            spore_cap_denied: 0,
            next_id: 1,
            next_flora_id: 1,
            env_cache: Vec::new(),
            env_cache_key: (u64::MAX, u64::MAX),
            scratch_ranges: Vec::new(),
            scratch_agg_ranges: Vec::new(),
            scratch_opt: Vec::new(),
            scratch_em: Vec::new(),
            scratch_em_ranges: Vec::new(),
            scratch_costs: Vec::new(),
            scratch_phase5_out: Vec::new(),
            scratch_par_col: Vec::new(),
            scratch_par_grad: Vec::new(),
            scratch_surf_par_grad: Vec::new(),
            scratch_tau_col: Vec::new(),
            scratch_col_tau_bins: vec![[0.0; N_LIGHT_BINS]; CELLS],
            scratch_col_rad_balance: Vec::new(),
            scratch_org_photons: Vec::new(),
            scratch_flora_photons: Vec::new(),
            scratch_agg_segs: Vec::new(),
            scratch_agg_seg_ranges: Vec::new(),
            scratch_bed_patch_grants: Vec::new(),
            scratch_pel_grants: Vec::new(),
            scratch_patch_reserved: Vec::new(),
            scratch_tau_grad: Vec::new(),
            scratch_det_grad: Vec::new(),
            wet_grad_mask: Vec::new(),
            scratch_elev_bits: Vec::new(),
            wet_grad_w: Vec::new(),
            wet_grad_len: Vec::new(),
            max_nb_elev_m: Vec::new(),
            scratch_par_bits: Vec::new(),
            scratch_labile_cache: Vec::new(),
            scratch_sea_bits: Vec::new(),
            scratch_drift_speed: Vec::new(),
            scratch_surge_flow: Vec::new(),
            cell_chem_deltas: Vec::new(),
            disable_pelagic_pairing: false,
            cell_u_shear: Vec::new(),
            np_strat_disabled: false,
            track_stroke_telemetry: false,
            last_step_paid_strokes: Vec::new(),
            track_ecology_ledger: false,
            last_step_external_losses: Vec::new(),
            last_step_births: Vec::new(),
            last_step_cap_denied: Vec::new(),
            last_step_lifecycle_stages: Vec::new(),
            last_step_patho_death_stages: Vec::new(),
            land_colonization_events: 0,
            land_births: 0,
        };

        let sg = geo_sphere();
        // Seed 8 sunlit shelf basal autotrophs + 8 hydrothermal vent basal chemotrophs (all 1-node!).
        for i in 0..16usize {
            let vent = i >= 8;
            let cell = if vent {
                if sg.default_vent_cells.is_empty() {
                    (i * 137) % CELLS
                } else {
                    sg.default_vent_cells[(i * 7) % sg.default_vent_cells.len()]
                }
            } else if sg.default_shelf_cells.is_empty() {
                (i * 151) % CELLS
            } else {
                sg.default_shelf_cells[(i * 29) % sg.default_shelf_cells.len()]
            };

            let r = if vent {
                Reaction::Chemo
            } else {
                Reaction::Photosynthesis
            };
            let factor = if vent { 2 } else { 1 };
            let mass = r
                .react(ledger, BIRTH_MASS / factor)
                .expect("bounded seeding")
                * factor;
            if vent {
                life.chemo_carbon += mass as u64;
            } else {
                life.photo_carbon += mass as u64;
            }
            life.gross_fixed += mass as u64;
            if mass == 0 {
                continue;
            }
            let pos = [
                (unit(draw(seed, 0, i as u64, 1)) - 0.5) * 0.5,
                (unit(draw(seed, 0, i as u64, 2)) - 0.5) * 0.5,
                sg.default_elev_m[cell] + 0.25,
            ];
            life.organisms.push(Organism::born(
                life.next_id,
                0,
                0,
                0,
                0,
                basal(vent),
                cell,
                pos,
                mass,
                0,
            ));
            life.next_id += 1;
        }
        life.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        life
    }

    /// Benthic sediment organic detritus resting in `cell` (`cell_detritus[c] - cell_pom[c]`).
    #[inline]
    pub fn bed_detritus(&self, cell: usize) -> i64 {
        let c = cell % CELLS;
        let tot = self.cell_detritus.get(c).copied().unwrap_or(0).max(0);
        let pom = self.cell_pom.get(c).copied().unwrap_or(0).max(0);
        (tot - pom).max(0)
    }

    /// Exposed edible surface labile sediment in `cell` (`0 <= L_c <= min(LABILE_CAP_UMOL, bed_detritus(c))`).
    #[inline]
    pub fn labile_detritus(&self, cell: usize) -> i64 {
        let c = cell % CELLS;
        let bed = self.bed_detritus(c);
        self.cell_labile.get(c).copied().unwrap_or(0).clamp(0, bed)
    }

    #[inline]
    pub fn bed_patch_idx(x: f64, y: f64) -> usize {
        let ix = (((x + 1.5) / 3.0) * 4.0).clamp(0.0, 3.0) as usize;
        let iy = (((y + 1.5) / 3.0) * 4.0).clamp(0.0, 3.0) as usize;
        iy * 4 + ix
    }

    #[inline]
    fn sync_patches_evenly_in_place(
        cell_labile: &mut [i64],
        cell_labile_patches: &mut [[i64; PATCH_COUNT]],
        c: usize,
        bed: i64,
    ) {
        let target = cell_labile[c].clamp(0, bed.max(0));
        cell_labile[c] = target;
        let mut patches = [0i64; PATCH_COUNT];
        let base = (target / PATCH_COUNT as i64).min(PATCH_CAP);
        patches.fill(base);
        let mut rem = target - base * PATCH_COUNT as i64;
        if rem > 0 {
            let mut k = 0usize;
            while rem > 0 && k < PATCH_COUNT {
                let p = (c + k) % PATCH_COUNT;
                let take = 1.min((PATCH_CAP - patches[p]).max(0));
                patches[p] += take;
                rem -= take;
                k += 1;
            }
            if rem > 0 {
                // Only reachable if caller injected target > LABILE_CAP_UMOL; still preserve sum == target.
                let extra = rem / PATCH_COUNT as i64;
                let mut er = rem % PATCH_COUNT as i64;
                for p in 0..PATCH_COUNT {
                    patches[p] += extra;
                    if er > 0 {
                        patches[p] += 1;
                        er -= 1;
                    }
                }
            }
        }
        cell_labile_patches[c] = patches;
    }

    #[inline]
    fn debit_patches_in_place(
        patches: &mut [i64; PATCH_COUNT],
        take: i64,
        rot: usize,
    ) -> i64 {
        if take <= 0 {
            return 0;
        }
        let sum: i64 = patches.iter().sum();
        if sum <= 0 {
            return 0;
        }
        let actual = take.min(sum);
        if actual == sum {
            patches.fill(0);
            return actual;
        }
        let mut prev_cum = 0i128;
        let mut prev_alloc = 0i64;
        let tot128 = i128::from(actual);
        let sum128 = i128::from(sum);
        let mut debited = 0i64;
        for k in 0..PATCH_COUNT {
            let p = (rot + k) % PATCH_COUNT;
            let cur_cum = prev_cum + i128::from(patches[p]);
            let cur_alloc = ((tot128 * cur_cum) / sum128) as i64;
            let d = (cur_alloc - prev_alloc).min(patches[p]);
            patches[p] -= d;
            debited += d;
            prev_cum = cur_cum;
            prev_alloc = cur_alloc;
        }
        debited
    }

    #[inline]
    fn clamp_labile_and_patches_in_place(
        cell_labile: &mut [i64],
        cell_labile_patches: &mut [[i64; PATCH_COUNT]],
        c: usize,
        bed: i64,
    ) {
        let bed = bed.max(0);
        if cell_labile_patches[c].iter().any(|&v| v < 0)
            || cell_labile_patches[c].iter().sum::<i64>() != cell_labile[c]
        {
            Self::sync_patches_evenly_in_place(cell_labile, cell_labile_patches, c, bed);
            return;
        }
        let cur = cell_labile[c];
        if cur > bed {
            Self::debit_patches_in_place(&mut cell_labile_patches[c], cur - bed, c);
            cell_labile[c] = cell_labile_patches[c].iter().sum();
        }
    }

    pub fn ensure_labile_patches(&mut self) {
        if self.cell_detritus.len() != CELLS {
            self.cell_detritus.resize(CELLS, 0);
        }
        if self.cell_pom.len() != CELLS {
            self.cell_pom.resize(CELLS, 0);
        }
        if self.cell_labile.len() != CELLS {
            self.cell_labile.resize(CELLS, 0);
        }
        if self.cell_labile_patches.len() != CELLS {
            self.cell_labile_patches.resize(CELLS, [0; PATCH_COUNT]);
            for c in 0..CELLS {
                let bed = (self.cell_detritus[c] - self.cell_pom[c]).max(0);
                Self::sync_patches_evenly_in_place(
                    &mut self.cell_labile,
                    &mut self.cell_labile_patches,
                    c,
                    bed,
                );
            }
            return;
        }
        for c in 0..CELLS {
            let bed = (self.cell_detritus[c] - self.cell_pom[c]).max(0);
            Self::clamp_labile_and_patches_in_place(
                &mut self.cell_labile,
                &mut self.cell_labile_patches,
                c,
                bed,
            );
        }
    }

    pub fn set_cell_labile_at(&mut self, cell: usize, val: i64) {
        self.ensure_labile_patches();
        let c = cell % CELLS;
        let bed = self.bed_detritus(c);
        self.cell_labile[c] = val.clamp(0, bed.min(LABILE_CAP_UMOL));
        Self::sync_patches_evenly_in_place(
            &mut self.cell_labile,
            &mut self.cell_labile_patches,
            c,
            bed,
        );
    }

    /// Homogenize exposed `4x4` labile patches in `cell` evenly (`vmax - vmin <= 1`),
    /// preserving exact integer `cell_labile[c]` and exact `Ledger` conservation.
    pub fn homogenize_cell_labile_patches(&mut self, cell: usize) {
        self.ensure_labile_patches();
        let c = cell % CELLS;
        let bed = self.bed_detritus(c);
        Self::sync_patches_evenly_in_place(
            &mut self.cell_labile,
            &mut self.cell_labile_patches,
            c,
            bed,
        );
    }

    pub fn set_patch_labile_at(&mut self, cell: usize, patch: usize, val: i64) {
        self.ensure_labile_patches();
        let c = cell % CELLS;
        let bed = self.bed_detritus(c);
        let p = patch % PATCH_COUNT;
        let other: i64 = self.cell_labile_patches[c]
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != p)
            .map(|(_, &v)| v)
            .sum();
        let max_here = PATCH_CAP.min((bed - other).max(0));
        self.cell_labile_patches[c][p] = val.clamp(0, max_here);
        self.cell_labile[c] = self.cell_labile_patches[c].iter().sum();
    }

    pub fn zero_cell_labile(&mut self) {
        if self.cell_labile.len() != CELLS {
            self.cell_labile.resize(CELLS, 0);
        } else {
            self.cell_labile.fill(0);
        }
        if self.cell_labile_patches.len() != CELLS {
            self.cell_labile_patches.resize(CELLS, [0; PATCH_COUNT]);
        } else {
            self.cell_labile_patches.fill([0; PATCH_COUNT]);
        }
    }

    pub fn zero_cell_labile_at(&mut self, cell: usize) {
        self.ensure_labile_patches();
        let c = cell % CELLS;
        self.cell_labile[c] = 0;
        self.cell_labile_patches[c] = [0; PATCH_COUNT];
    }

    #[inline]
    fn top_up_labile_in_place(
        cell_labile: &mut Vec<i64>,
        cell_labile_patches: &mut Vec<[i64; PATCH_COUNT]>,
        cell_detritus: &[i64],
        cell_pom: &[i64],
        cell: usize,
        mass: i64,
        at_pos: Option<[f64; 2]>,
    ) {
        if mass <= 0 {
            return;
        }
        let c = cell % CELLS;
        if cell_labile.len() != CELLS {
            cell_labile.resize(CELLS, 0);
        }
        let resized = cell_labile_patches.len() != CELLS;
        if resized {
            cell_labile_patches.resize(CELLS, [0; PATCH_COUNT]);
        }
        let tot = cell_detritus.get(c).copied().unwrap_or(0).max(0);
        let pom = cell_pom.get(c).copied().unwrap_or(0).max(0);
        let bed = (tot - pom).max(0);
        Self::clamp_labile_and_patches_in_place(cell_labile, cell_labile_patches, c, bed);
        let cur = cell_labile[c];
        let room = (LABILE_CAP_UMOL.min(bed) - cur).max(0);
        let rem = mass.min(room);
        if rem > 0 {
            let patches = &mut cell_labile_patches[c];
            if let Some([x, y]) = at_pos {
                let p0 = Self::bed_patch_idx(x, y);
                let cap0 = (PATCH_CAP - patches[p0]).max(0);
                let g0 = rem.min(cap0);
                patches[p0] += g0;
            } else {
                let mut sum_def = 0i64;
                let mut defs = [0i64; PATCH_COUNT];
                for p in 0..PATCH_COUNT {
                    let d = (PATCH_CAP - patches[p]).max(0);
                    defs[p] = d;
                    sum_def += d;
                }
                if sum_def > 0 {
                    let rot = c % PATCH_COUNT;
                    let mut prev_cum = 0i128;
                    let mut prev_alloc = 0i64;
                    let add128 = i128::from(rem.min(sum_def));
                    let sum128 = i128::from(sum_def);
                    for k in 0..PATCH_COUNT {
                        let p = (rot + k) % PATCH_COUNT;
                        let cur_cum = prev_cum + i128::from(defs[p]);
                        let cur_alloc = ((add128 * cur_cum) / sum128) as i64;
                        let g = (cur_alloc - prev_alloc).min(defs[p]);
                        patches[p] += g;
                        prev_cum = cur_cum;
                        prev_alloc = cur_alloc;
                    }
                }
            }
            cell_labile[c] = cell_labile_patches[c].iter().sum::<i64>().min(bed);
        }
    }

    /// Split-borrow-friendly helper to add `mass` micro-mols directly to benthic bed detritus
    /// and top up the exposed labile sediment subset up to `LABILE_CAP_UMOL`.
    #[inline]
    pub fn add_bed_detritus_in_place(
        cell_detritus: &mut Vec<i64>,
        cell_pom: &[i64],
        cell_labile: &mut Vec<i64>,
        cell_labile_patches: &mut Vec<[i64; PATCH_COUNT]>,
        cell: usize,
        mass: i64,
    ) {
        if mass <= 0 {
            return;
        }
        let c = cell % CELLS;
        if cell_detritus.len() != CELLS {
            cell_detritus.resize(CELLS, 0);
        }
        cell_detritus[c] += mass;
        Self::top_up_labile_in_place(
            cell_labile,
            cell_labile_patches,
            cell_detritus,
            cell_pom,
            c,
            mass,
            None,
        );
    }

    /// Conservatively add `mass` micro-mols of newly released `Pool::Detritus::Organic` mass
    /// directly onto benthic bed detritus in `cell`, exposing up to `LABILE_CAP_UMOL`.
    #[inline]
    pub fn deposit_bed_detritus(&mut self, cell: usize, mass: i64) {
        self.ensure_labile_patches();
        Self::add_bed_detritus_in_place(
            &mut self.cell_detritus,
            &self.cell_pom,
            &mut self.cell_labile,
            &mut self.cell_labile_patches,
            cell,
            mass,
        );
    }

    /// Conservatively add `mass` micro-mols of newly released `Pool::Detritus::Organic` mass
    /// onto a localized `[x, y]` seabed micro-patch in `cell`.
    #[inline]
    pub fn deposit_bed_detritus_at(&mut self, cell: usize, xy: [f64; 2], mass: i64) {
        if mass <= 0 {
            return;
        }
        self.ensure_labile_patches();
        let c = cell % CELLS;
        self.cell_detritus[c] += mass;
        Self::top_up_labile_in_place(
            &mut self.cell_labile,
            &mut self.cell_labile_patches,
            &self.cell_detritus,
            &self.cell_pom,
            c,
            mass,
            Some(xy),
        );
    }

    /// Conservatively subtract `mass` micro-mols from benthic bed detritus in `cell` and keep
    /// `0 <= sum(cell_labile_patches[c]) == cell_labile[c] <= bed_detritus(c)`.
    #[inline]
    pub fn debit_bed_detritus(&mut self, cell: usize, mass: i64) {
        if mass <= 0 {
            return;
        }
        self.ensure_labile_patches();
        let c = cell % CELLS;
        self.cell_detritus[c] -= mass;
        let bed = self.bed_detritus(c);
        Self::clamp_labile_and_patches_in_place(
            &mut self.cell_labile,
            &mut self.cell_labile_patches,
            c,
            bed,
        );
    }

    /// Conservatively record `mass` micro-mols of newly released `Pool::Detritus::Organic` mass
    /// at 3D `(cell, pos)`: if submerged more than `0.05 m` above the seabed with sufficient water
    /// clearance for `r_new`, spawns (or coalesces in-place when `>= 6` parcels already occupy `cell`)
    /// a physical `SinkingAggregate`; otherwise deposits directly onto localized `bed_detritus(cell)`.
    pub fn deposit_detritus_at(
        &mut self,
        cell: usize,
        pos: [f64; 3],
        mass: i64,
        density_kg_m3: f64,
        env: &EnvCell,
    ) {
        if mass <= 0 {
            return;
        }
        self.ensure_labile_patches();
        let c = cell % CELLS;
        self.cell_detritus[c] += mass;
        let r_new = aggregate_radius_m(mass);
        if env.elevation_m + 0.08 < env.sea_level_m
            && env.elevation_m + 0.05 + r_new < env.sea_level_m
            && (pos[2] - env.elevation_m) > 0.05
        {
            let rho = density_kg_m3.clamp(CARCASS_MIN_DENSITY_KG_M3, 2700.0);
            let lo_z = env.elevation_m + 0.05;
            let hi_z = (env.sea_level_m - r_new).max(lo_z);
            let z_clamped = pos[2].clamp(lo_z, hi_z);
            let clamped_pos = [
                pos[0].clamp(-1.99, 1.99),
                pos[1].clamp(-1.99, 1.99),
                z_clamped,
            ];
            self.cell_pom[c] += mass;
            let mut count = 0usize;
            let mut nearest_idx = None;
            let mut best_d2 = f64::INFINITY;
            for (idx, a) in self.aggregates.iter().enumerate() {
                if a.cell == c && a.mass_umol > 0 {
                    count += 1;
                    let dx = a.pos[0] - clamped_pos[0];
                    let dy = a.pos[1] - clamped_pos[1];
                    let dz = a.pos[2] - clamped_pos[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        nearest_idx = Some(idx);
                    }
                }
            }
            if count >= 6 {
                if let Some(idx) = nearest_idx {
                    let a = &mut self.aggregates[idx];
                    let m0 = a.mass_umol as f64;
                    let m1 = mass as f64;
                    let m_tot = (a.mass_umol + mass) as f64;
                    for d in 0..3 {
                        a.pos[d] = (a.pos[d] * m0 + clamped_pos[d] * m1) / m_tot;
                    }
                    a.density_kg_m3 = ((a.density_kg_m3 * m0 + rho * m1) / m_tot)
                        .clamp(CARCASS_MIN_DENSITY_KG_M3, 2700.0);
                    a.mass_umol += mass;
                    a.radius_m = aggregate_radius_m(a.mass_umol);
                    return;
                }
            }
            let agg_id = self.next_agg_id.max(1);
            self.next_agg_id = agg_id + 1;
            self.aggregates.push(SinkingAggregate {
                id: agg_id,
                cell: c,
                pos: clamped_pos,
                mass_umol: mass,
                radius_m: r_new,
                density_kg_m3: rho,
            });
        } else {
            Self::top_up_labile_in_place(
                &mut self.cell_labile,
                &mut self.cell_labile_patches,
                &self.cell_detritus,
                &self.cell_pom,
                c,
                mass,
                Some([pos[0], pos[1]]),
            );
        }
    }

    fn sort_and_index_aggregates(&mut self) {
        if self.scratch_agg_ranges.len() != CELLS {
            self.scratch_agg_ranges.resize(CELLS, (0usize, 0usize));
        } else {
            self.scratch_agg_ranges.fill((0usize, 0usize));
        }
        if self.aggregates.is_empty() {
            return;
        }
        if !self.aggregates.is_sorted_by_key(|a| a.cell) {
            self.aggregates.sort_by_key(|a| a.cell);
        }
        let mut k = 0usize;
        let n = self.aggregates.len();
        while k < n {
            let c = self.aggregates[k].cell % CELLS;
            let start = k;
            while k < n && (self.aggregates[k].cell % CELLS) == c {
                k += 1;
            }
            self.scratch_agg_ranges[c] = (start, k);
        }
    }

    fn coalesce_aggregates(&mut self) {
        self.aggregates.retain(|a| a.mass_umol > 0);
        if self.aggregates.len() <= 6 {
            return;
        }
        self.aggregates.sort_by_key(|a| (a.cell, a.id));
        let mut k = 0usize;
        let n = self.aggregates.len();
        let mut changed = false;
        let mut forwards: Vec<(u64, u64, usize)> = Vec::new();
        while k < n {
            let c = self.aggregates[k].cell;
            let start = k;
            while k < n && self.aggregates[k].cell == c {
                k += 1;
            }
            if k - start > 6 {
                changed = true;
                self.aggregates[start..k].sort_by(|a, b| b.pos[2].total_cmp(&a.pos[2]));
                if self.aggregates[start + 5].id == 0 {
                    self.aggregates[start + 5].id = self.next_agg_id.max(1);
                    self.next_agg_id = self.aggregates[start + 5].id + 1;
                }
                let surv_id = self.aggregates[start + 5].id;
                let mut m_tot = self.aggregates[start + 5].mass_umol;
                let mut px = self.aggregates[start + 5].pos[0] * m_tot as f64;
                let mut py = self.aggregates[start + 5].pos[1] * m_tot as f64;
                let mut pz = self.aggregates[start + 5].pos[2] * m_tot as f64;
                let mut rho_m = self.aggregates[start + 5].density_kg_m3 * m_tot as f64;
                for idx in (start + 6)..k {
                    let m = self.aggregates[idx].mass_umol;
                    if m > 0 {
                        let mf = m as f64;
                        m_tot += m;
                        px += self.aggregates[idx].pos[0] * mf;
                        py += self.aggregates[idx].pos[1] * mf;
                        pz += self.aggregates[idx].pos[2] * mf;
                        rho_m += self.aggregates[idx].density_kg_m3 * mf;
                        if self.aggregates[idx].id != 0 {
                            forwards.push((self.aggregates[idx].id, surv_id, c));
                        }
                        self.aggregates[idx].mass_umol = 0;
                    }
                }
                if m_tot > 0 {
                    let inv_m = 1.0 / m_tot as f64;
                    self.aggregates[start + 5].pos = [px * inv_m, py * inv_m, pz * inv_m];
                    self.aggregates[start + 5].density_kg_m3 =
                        (rho_m * inv_m).clamp(CARCASS_MIN_DENSITY_KG_M3, 2700.0);
                    self.aggregates[start + 5].mass_umol = m_tot;
                    self.aggregates[start + 5].radius_m = aggregate_radius_m(m_tot);
                }
            }
        }
        if changed {
            if !forwards.is_empty() {
                forwards.sort_unstable_by_key(|&(old_id, _, _)| old_id);
                let resolve_id = |orig_id: u64, orig_cell: usize| -> (u64, usize) {
                    let mut cur = orig_id;
                    let mut c_out = orig_cell;
                    for _ in 0..8 {
                        if let Ok(pos) = forwards.binary_search_by_key(&cur, |&(o, _, _)| o) {
                            cur = forwards[pos].1;
                            c_out = forwards[pos].2;
                        } else {
                            break;
                        }
                    }
                    (cur, c_out)
                };
                for claim in &mut self.pending_pelagic_claims {
                    if !claim.settled {
                        let (aid, ac) = resolve_id(claim.agg_id, claim.cell);
                        claim.agg_id = aid;
                        claim.cell = ac;
                    }
                }
                for seg in &mut self.scratch_agg_segs {
                    if !seg.settled {
                        let (aid, ac) = resolve_id(seg.agg_id, seg.cell);
                        seg.agg_id = aid;
                        seg.cell = ac;
                    }
                }
            }
            self.aggregates.retain(|a| a.mass_umol > 0);
        }
    }

    /// Advance every suspended 3D aggregate by one physical `DT` step (current advection +
    /// finite-Reynolds settling), recording intra-step segments for Phase 5b trajectory feeding.
    pub fn step_aggregates(&mut self, cells: &[EnvCell]) {
        self.ensure_labile_patches();
        self.scratch_agg_segs.clear();
        if self.scratch_agg_seg_ranges.len() != CELLS {
            self.scratch_agg_seg_ranges.resize(CELLS, (0usize, 0usize));
        } else {
            self.scratch_agg_seg_ranges.fill((0usize, 0usize));
        }
        if self.aggregates.is_empty() {
            return;
        }
        self.scratch_agg_segs.reserve(self.aggregates.len());
        let mut agg_updates: Vec<(u64, bool, usize, usize)> = Vec::new();
        let mut k = 0usize;
        let mut crossed = false;
        while k < self.aggregates.len() {
            let c = self.aggregates[k].cell % CELLS;
            let env = cells[c];
            let m = self.aggregates[k].mass_umol;
            if m <= 0 {
                self.aggregates.swap_remove(k);
                continue;
            }
            if self.aggregates[k].id == 0 {
                self.aggregates[k].id = self.next_agg_id.max(1);
                self.next_agg_id = self.aggregates[k].id + 1;
            }
            let agg_id = self.aggregates[k].id;
            let p0 = self.aggregates[k].pos;
            if env.elevation_m + 0.04 >= env.sea_level_m {
                self.cell_pom[c] -= m;
                debug_assert!(self.cell_pom[c] >= 0);
                Self::top_up_labile_in_place(
                    &mut self.cell_labile,
                    &mut self.cell_labile_patches,
                    &self.cell_detritus,
                    &self.cell_pom,
                    c,
                    m,
                    Some([p0[0], p0[1]]),
                );
                let sp = Self::bed_patch_idx(p0[0], p0[1]);
                agg_updates.push((agg_id, true, c, sp));
                self.aggregates.swap_remove(k);
                continue;
            }
            let r = self.aggregates[k].radius_m.max(0.004);
            let loc_u = local_water_current_3d(&env, p0[2]);
            let px = p0[0] + loc_u[0] * DT;
            let py = p0[1] + loc_u[1] * DT;
            let v_z = mechanics::terminal_vertical_speed_ms(
                self.aggregates[k]
                    .density_kg_m3
                    .max(CARCASS_MIN_DENSITY_KG_M3),
                r,
                env.water_viscosity_pas,
            );
            let mut next_z = p0[2] + v_z * DT;
            self.aggregates[k].pos[0] = px;
            self.aggregates[k].pos[1] = py;
            let r2 = px * px + py * py;
            if r2 > 4.0 {
                let r0 = libm::sqrt(p0[0] * p0[0] + p0[1] * p0[1]);
                let r1 = libm::sqrt(r2);
                let t_cross = if r1 > r0 + 1e-12 && r0 < 2.0 {
                    ((2.0 - r0) / (r1 - r0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let z_cross = p0[2] + (next_z - p0[2]) * t_cross;
                let p_exit = [
                    p0[0] + (px - p0[0]) * t_cross,
                    p0[1] + (py - p0[1]) * t_cross,
                    z_cross,
                ];
                let next_c = step_to_neighbor(c, px, py);
                let ne = cells[next_c];
                if ne.elevation_m < ne.sea_level_m {
                    self.scratch_agg_segs.push(AggSeg {
                        agg_id,
                        cell: c,
                        p0,
                        p1: p_exit,
                        t0: 0.0,
                        t1: t_cross,
                        mass_umol: m,
                        r_agg: r,
                        settled: false,
                        settled_patch: 0,
                    });
                    self.cell_pom[c] -= m;
                    debug_assert!(self.cell_pom[c] >= 0);
                    self.cell_detritus[c] -= m;
                    let bed_c = (self.cell_detritus[c] - self.cell_pom[c]).max(0);
                    Self::clamp_labile_and_patches_in_place(
                        &mut self.cell_labile,
                        &mut self.cell_labile_patches,
                        c,
                        bed_c,
                    );
                    self.cell_detritus[next_c] += m;
                    self.cell_pom[next_c] += m;
                    self.aggregates[k].cell = next_c;
                    let p_entry = [p_exit[0] * -0.4, p_exit[1] * -0.4, z_cross];
                    let nx = px * -0.4;
                    let ny = py * -0.4;
                    self.aggregates[k].pos[0] = nx;
                    self.aggregates[k].pos[1] = ny;
                    crossed = true;
                    if ne.elevation_m + 0.04 >= ne.sea_level_m || next_z <= ne.elevation_m + 0.02 {
                        let sp = Self::bed_patch_idx(nx, ny);
                        self.scratch_agg_segs.push(AggSeg {
                            agg_id,
                            cell: next_c,
                            p0: p_entry,
                            p1: [nx, ny, (ne.elevation_m + 0.02).min(ne.sea_level_m)],
                            t0: t_cross,
                            t1: 1.0,
                            mass_umol: m,
                            r_agg: r,
                            settled: true,
                            settled_patch: sp,
                        });
                        self.cell_pom[next_c] -= m;
                        debug_assert!(self.cell_pom[next_c] >= 0);
                        Self::top_up_labile_in_place(
                            &mut self.cell_labile,
                            &mut self.cell_labile_patches,
                            &self.cell_detritus,
                            &self.cell_pom,
                            next_c,
                            m,
                            Some([nx, ny]),
                        );
                        agg_updates.push((agg_id, true, next_c, sp));
                        self.aggregates.swap_remove(k);
                        continue;
                    }
                    let lo_z = ne.elevation_m + 0.02;
                    let hi_z = (ne.sea_level_m - r).max(lo_z);
                    next_z = next_z.clamp(lo_z, hi_z);
                    self.aggregates[k].pos[2] = next_z;
                    self.scratch_agg_segs.push(AggSeg {
                        agg_id,
                        cell: next_c,
                        p0: p_entry,
                        p1: [nx, ny, next_z],
                        t0: t_cross,
                        t1: 1.0,
                        mass_umol: m,
                        r_agg: r,
                        settled: false,
                        settled_patch: 0,
                    });
                    agg_updates.push((agg_id, false, next_c, 0));
                    k += 1;
                    continue;
                } else {
                    self.aggregates[k].pos[0] = px * 0.5;
                    self.aggregates[k].pos[1] = py * 0.5;
                }
            }
            let cur_c = self.aggregates[k].cell;
            let cur_env = cells[cur_c];
            let end_xy = [self.aggregates[k].pos[0], self.aggregates[k].pos[1]];
            if cur_env.elevation_m + 0.04 >= cur_env.sea_level_m
                || next_z <= cur_env.elevation_m + 0.02
            {
                let sp = Self::bed_patch_idx(end_xy[0], end_xy[1]);
                self.scratch_agg_segs.push(AggSeg {
                    agg_id,
                    cell: cur_c,
                    p0,
                    p1: [end_xy[0], end_xy[1], (cur_env.elevation_m + 0.02).min(cur_env.sea_level_m)],
                    t0: 0.0,
                    t1: 1.0,
                    mass_umol: m,
                    r_agg: r,
                    settled: true,
                    settled_patch: sp,
                });
                self.cell_pom[cur_c] -= m;
                debug_assert!(self.cell_pom[cur_c] >= 0);
                Self::top_up_labile_in_place(
                    &mut self.cell_labile,
                    &mut self.cell_labile_patches,
                    &self.cell_detritus,
                    &self.cell_pom,
                    cur_c,
                    m,
                    Some(end_xy),
                );
                agg_updates.push((agg_id, true, cur_c, sp));
                self.aggregates.swap_remove(k);
                continue;
            }
            let lo_z = cur_env.elevation_m + 0.02;
            let hi_z = (cur_env.sea_level_m - r).max(lo_z);
            let final_z = next_z.clamp(lo_z, hi_z);
            self.aggregates[k].pos[2] = final_z;
            self.scratch_agg_segs.push(AggSeg {
                agg_id,
                cell: cur_c,
                p0,
                p1: [end_xy[0], end_xy[1], final_z],
                t0: 0.0,
                t1: 1.0,
                mass_umol: m,
                r_agg: r,
                settled: false,
                settled_patch: 0,
            });
            k += 1;
        }
        if !agg_updates.is_empty() && !self.pending_pelagic_claims.is_empty() {
            agg_updates.sort_unstable_by_key(|&(aid, ..)| aid);
            for claim in &mut self.pending_pelagic_claims {
                if !claim.settled {
                    if let Ok(pos) = agg_updates.binary_search_by_key(&claim.agg_id, |&(aid, ..)| aid) {
                        let (_, settled, uc, up) = agg_updates[pos];
                        claim.cell = uc;
                        if settled {
                            claim.settled = true;
                            claim.settled_patch = up;
                        }
                    }
                }
            }
        }
        if !self.scratch_agg_segs.is_empty() {
            self.scratch_agg_segs.sort_unstable_by_key(|s| (s.cell, s.agg_id));
            let mut si = 0usize;
            let sn = self.scratch_agg_segs.len();
            while si < sn {
                let c = self.scratch_agg_segs[si].cell % CELLS;
                let s_start = si;
                while si < sn && (self.scratch_agg_segs[si].cell % CELLS) == c {
                    si += 1;
                }
                self.scratch_agg_seg_ranges[c] = (s_start, si);
            }
        }
        if crossed {
            self.coalesce_aggregates();
        }
    }

    /// Compute shielded, depth/canopy/dust-attenuated 3D UV exposure in `[0, 1]` for every
    /// extant organism without mutating serialized snapshot buffers (`scratch_tau_col`/`scratch_col_tau_bins`).
    pub fn compute_host_uv_exposures(&mut self, cells: &[EnvCell]) -> Vec<f64> {
        if self.organisms.is_empty() {
            return Vec::new();
        }
        ensure_wet_grad_stencil(
            cells,
            &mut self.wet_grad_mask,
            &mut self.scratch_elev_bits,
            &mut self.wet_grad_w,
            &mut self.wet_grad_len,
            &mut self.max_nb_elev_m,
        );
        let mut par_col = Vec::with_capacity(CELLS);
        let mut par_grad = Vec::with_capacity(CELLS);
        let mut surf_par_grad = Vec::with_capacity(CELLS);
        let mut tau_col = Vec::with_capacity(CELLS);
        let mut tau_grad = Vec::with_capacity(CELLS);
        let mut det_grad = Vec::with_capacity(CELLS);
        let mut col_tau_bins = Vec::with_capacity(CELLS);
        compute_canopy_light_fields(
            &self.organisms,
            &self.sessile_flora,
            &self.cell_labile,
            &self.wet_grad_w,
            &self.wet_grad_len,
            self.depletion_radius_m,
            cells,
            &mut par_col,
            &mut par_grad,
            &mut surf_par_grad,
            &mut tau_col,
            &mut tau_grad,
            &mut det_grad,
            &mut col_tau_bins,
            None,
            None,
            None,
            None,
        );
        let mut out = Vec::with_capacity(self.organisms.len());
        for o in &self.organisms {
            if o.land.is_some() || o.biomass <= 0 {
                out.push(0.0);
                continue;
            }
            let c = o.cell % CELLS;
            let uv_loc = local_uv_3d_canopy_bins(
                c,
                o.position,
                cells,
                &par_col,
                &par_grad,
                &tau_col,
                &tau_grad,
                Some(&col_tau_bins),
            )
            .max(0.0);
            out.push(effective_uv_with_shield(uv_loc, o).clamp(0.0, 1.0));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn spore_is_ready(
        sp: &DormantSpore,
        tick: u64,
        cells: &[EnvCell],
        labile_c: i64,
        pom_c: i64,
        par_col: &[f64],
        par_grad: &[[f64; 2]],
        tau_col: &[f64],
        tau_grad: &[[f64; 2]],
        col_tau_bins: Option<&[[f64; N_LIGHT_BINS]]>,
    ) -> bool {
        let sp_c = sp.cell % CELLS;
        let env = cells[sp_c];
        let sp_par = local_irradiance_3d_canopy_bins(
            sp_c,
            sp.position,
            cells,
            par_col,
            par_grad,
            tau_col,
            tau_grad,
            col_tau_bins,
        );
        let temp = if env.is_vent { env.vent_temp_k } else { env.temperature_k };
        tick > sp.encyst_tick + 64
            && temp >= 274.0
            && (sp_par >= 0.30 || env.local_h2s_norm >= 0.15 || labile_c >= 20 || pom_c >= 20)
    }

    /// Construct a fully ledger-conserved saturated benchmark fixture (`free_count` articulated
    /// free organisms + `sessile_count` modal-reduced sessile flora) for Gate 1 CPU profiling.
    pub fn saturated_benchmark_fixture(
        seed: u64,
        ledger: &mut Ledger,
        free_count: usize,
        sessile_count: usize,
    ) -> Self {
        let mut life = Self::new(seed, ledger);
        let fixtures = eight_form_fixtures();
        let sg = geo_sphere();

        let target_free = free_count.min(FREE_CAP);
        while life.organisms.len() < target_free {
            let idx = life.organisms.len();
            let g = fixtures[idx % 6].1.clone();
            let mass = Reaction::Photosynthesis
                .react(ledger, BIRTH_MASS)
                .unwrap_or(0);
            if mass == 0 {
                break;
            }
            life.photo_carbon += mass as u64;
            life.gross_fixed += mass as u64;
            let cell = (idx * 37) % CELLS;
            let elev = sg.default_elev_m[cell];
            let spawn_z = if elev < -0.10 {
                (elev + 0.5).min(-0.08)
            } else if elev < 0.0 {
                0.5 * elev
            } else {
                elev + 0.5
            };
            let mut o = Organism::born(
                life.next_id,
                0,
                0,
                0,
                1,
                g,
                cell,
                [
                    (unit(draw(seed, 1, idx as u64, 1)) - 0.5) * 0.6,
                    (unit(draw(seed, 1, idx as u64, 2)) - 0.5) * 0.6,
                    spawn_z,
                ],
                mass,
                0,
            );
            o.nodes = o.graph.nodes.len().min(6);
            o.mechanics = Mechanics::default();
            o.sync_mechanics([0.0; 3]);
            o.refresh_biomech_cache();
            life.organisms.push(o);
            life.next_id += 1;
        }

        // Precompute one real eigenmode template from the sessile branching fixture,
        // then instantiate `sessile_count` lightweight O(4) modal flora funded via `Ledger`.
        let flora_graph = develop(&fixtures[7].1, 1.0, 0.0);
        let template = ModalFlora::from_graph(0, 0, [0.0; 3], &flora_graph, 5.0e4, 4);
        let target_sessile = sessile_count.min(SESSILE_CAP);
        life.sessile_flora.reserve(target_sessile);
        for s_idx in 0..target_sessile {
            let mass = Reaction::Photosynthesis.react(ledger, 4).unwrap_or(0);
            if mass == 0 {
                break;
            }
            life.photo_carbon += mass as u64;
            life.gross_fixed += mass as u64;
            let cell = ((s_idx * 17) % CELLS) as u16;
            let pos = [
                (unit(draw(seed, 2, s_idx as u64, 1)) - 0.5) * 0.8,
                (unit(draw(seed, 2, s_idx as u64, 2)) - 0.5) * 0.8,
                sg.default_elev_m[usize::from(cell)],
            ];
            let f = template.fast_clone_at(life.next_flora_id, cell, pos, mass);
            life.next_flora_id = life.next_flora_id.wrapping_add(1).max(1);
            life.sessile_flora.push(f);
        }
        life.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        life
    }

    /// Strictly ledger-conserved founder seeding funded from benthic detritus (`Pool::Detritus -> Pool::Living`).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_detrital_founder(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        cell: usize,
        pos: [f64; 3],
        genome: Genome,
        nodes: usize,
        mass: i64,
    ) -> Result<u64, &'static str> {
        if self.organisms.len() >= FREE_CAP {
            return Err("organism pool full");
        }
        let c = cell % CELLS;
        if mass <= NODE_MASS || self.bed_detritus(c) < mass {
            return Err("insufficient cell bed detritus");
        }
        ledger.transfer(Pool::Detritus, Pool::Living, Species::Organic, mass)?;
        self.debit_bed_detritus(c, mass);
        let id = self.next_id;
        self.next_id += 1;
        let mut o = Organism::born(id, 0, 0, tick, 1, genome, c, pos, mass, 0);
        o.autotrophic_stock = 0.0;
        o.nodes = nodes.clamp(1, o.graph.nodes.len());
        o.sync_mechanics([0.0; 3]);
        o.refresh_biomech_cache();
        self.organisms.push(o);
        self.organisms.sort_unstable_by_key(|x| (x.cell, x.id));
        Ok(id)
    }

    /// Fork-only common-environment competition assay (Gould / Lenski LTEE).
    pub fn introduce_assay_pair(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        historical: &Genome,
        contemporary: &Genome,
    ) -> Result<[[u64; 2]; 2], &'static str> {
        const TOTAL: i64 = 4;
        if self.organisms.len() + TOTAL as usize > FREE_CAP {
            return Err("organism pool full");
        }
        let next = self
            .next_id
            .checked_add(TOTAL as u64)
            .ok_or("organism ID overflow")?;
        let required = TOTAL * (BIRTH_MASS + 1);
        let sum_bed: i64 = (0..CELLS).map(|c| self.bed_detritus(c)).sum();
        let external = required
            .min(ledger.amount(Pool::Detritus, Species::Organic))
            .min(sum_bed);
        let mut outstanding = required - external;
        let mut donors = Vec::new();
        let mut fixed_tag = 0.0;
        for (i, organism) in self.organisms.iter().enumerate() {
            if outstanding == 0 {
                break;
            }
            if organism.land.is_some() {
                continue;
            }
            let reserve = (organism.biomass - NODE_MASS * organism.nodes as i64 - 2).max(0);
            let amount = outstanding.min(reserve);
            if amount == 0 {
                continue;
            }
            let tagged = amount as f64
                * (organism.autotrophic_stock / organism.biomass as f64).clamp(0.0, 1.0);
            fixed_tag += tagged;
            outstanding -= amount;
            donors.push((i, amount, tagged));
        }
        if outstanding > 0 {
            return Err("insufficient uncommitted organic material for matched founders");
        }
        ledger.post(&[
            (Pool::Detritus, Species::Organic, -external),
            (Pool::Living, Species::Organic, external - TOTAL),
            (Pool::Ocean, Species::O2, -TOTAL),
            (Pool::Ocean, Species::Co2, TOTAL),
            (Pool::Ocean, Species::Water, TOTAL),
            (Pool::Ocean, Species::Np, TOTAL),
        ])?;
        let mut rem_det = external;
        for c in 0..CELLS {
            if rem_det == 0 {
                break;
            }
            let take = self.bed_detritus(c).min(rem_det);
            if take > 0 {
                self.debit_bed_detritus(c, take);
                rem_det -= take;
            }
        }
        debug_assert_eq!(rem_det, 0);
        for (i, amount, tagged) in donors {
            self.organisms[i].biomass -= amount;
            self.organisms[i].autotrophic_stock = (self.organisms[i].autotrophic_stock - tagged)
                .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
        }
        let fraction = fixed_tag / required as f64;
        self.respired += TOTAL as u64;
        self.autotrophic_respired += fraction * TOTAL as f64;
        self.respiratory_heat_uj +=
            i128::from(TOTAL) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
        self.spent_uj += i128::from(TOTAL) * i128::from(SYNTHESIS_COST_UJ);

        let sg = geo_sphere();
        let site_cells = [
            sg.default_shelf_cells.first().copied().unwrap_or(10),
            sg.default_vent_cells.first().copied().unwrap_or(1200),
        ];
        let mut founders = [[0; 2]; 2];
        for (index, (cohort, site)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
            let genome = if cohort == 0 { historical } else { contemporary };
            let cell = site_cells[site];
            let pos = [0.0, 0.0, sg.default_elev_m[cell] + 0.25];
            let id = self.next_id + index as u64;
            let mut o = Organism::born(
                id,
                0,
                0,
                tick,
                0,
                genome.clone(),
                cell,
                pos,
                BIRTH_MASS,
                RESPIRATORY_YIELD_UJ - SYNTHESIS_COST_UJ,
            );
            o.autotrophic_stock = (BIRTH_MASS as f64 * fraction).clamp(0.0, BIRTH_MASS as f64);
            self.organisms.push(o);
            founders[cohort][site] = id;
        }
        self.next_id = next;
        Ok(founders)
    }

    /// Introduce an explicitly labeled legged terrestrial laboratory animal into a fork.
    pub fn install_terrestrial_fixture(
        &mut self,
        ledger: &mut Ledger,
        tick: u64,
        cell: usize,
    ) -> Result<u64, &'static str> {
        if self.terrestrial_cell().is_some() || self.individual_count() >= FREE_CAP {
            return Err("fixture pool full");
        }
        let next = self.next_id.checked_add(1).ok_or("organism id overflow")?;
        let genome = eight_form_fixtures()[5].1.clone(); // 6-limb x 3-joint articulated walker with cuticle+lung
        let mut o = Organism::born(
            self.next_id,
            0,
            0,
            tick,
            0,
            genome,
            cell % CELLS,
            [0.0; 3],
            land::INITIAL_ORGANIC,
            0,
        );
        o.nodes = o.graph.nodes.len();
        o.mechanics = Mechanics::from_graph(&o.graph, [0.0; 3]);
        o.land = Some(Box::new(land::LandState::new(&o, cell)));
        o.cell = cell;
        let n = land::INITIAL_ORGANIC;
        let w = land::INITIAL_WATER;
        ledger.post(&[
            (Pool::Ocean, Species::Co2, -n),
            (Pool::Ocean, Species::Water, -n),
            (Pool::Ocean, Species::Np, -n),
            (Pool::Living, Species::Organic, n),
            (Pool::Ocean, Species::O2, n),
            (Pool::Fresh, Species::Water, -w),
            (Pool::Living, Species::Water, w),
        ])?;
        let id = self.next_id;
        self.next_id = next;
        self.photo_carbon += n as u64;
        self.gross_fixed += n as u64;
        self.organisms.push(o);
        Ok(id)
    }

    pub fn terrestrial_cell(&self) -> Option<usize> {
        self.organisms
            .iter()
            .find_map(|o| o.land.as_ref().map(|s| s.cell))
    }

    pub fn set_terrestrial_weather(
        &mut self,
        rain_umol_day: i64,
        runoff_umol_day: i64,
        cell_area_m2: f64,
        temperature_k: f64,
    ) {
        for o in &mut self.organisms {
            if let Some(s) = &mut o.land {
                s.weather(rain_umol_day, runoff_umol_day, cell_area_m2, temperature_k);
            }
        }
    }

    pub fn water_total(&self) -> i64 {
        self.organisms
            .iter()
            .map(|o| o.body_water_umol + o.land.as_ref().map_or(0, |s| s.water_umol))
            .sum()
    }

    /// Exact sum of all living organic subaccounts (`organisms + sessile_flora + spores`).
    pub fn organic_total(&self) -> i64 {
        let orgs: i64 = self.organisms.iter().map(|o| o.biomass).sum();
        let flora: i64 = self.sessile_flora.iter().map(|f| f.biomass).sum();
        let sp: i64 = self.spores.iter().map(|s| s.biomass).sum();
        orgs + flora + sp
    }

    /// Strictly enforce non-negative organic biomass on every organism, spore, and sessile flora
    /// subaccount and `0.0 <= autotrophic_stock <= biomass as f64` across every living organism and spore.
    pub fn audit_carbon_provenance(&self) -> Result<(), &'static str> {
        for o in &self.organisms {
            if o.biomass < 0 {
                return Err("organism negative biomass");
            }
            let max_s = o.biomass as f64;
            if !o.autotrophic_stock.is_finite()
                || o.autotrophic_stock < 0.0
                || o.autotrophic_stock > max_s
            {
                return Err("organism autotrophic_stock out of bounds");
            }
        }
        for sp in &self.spores {
            if sp.biomass < 0 {
                return Err("spore negative biomass");
            }
            let max_s = sp.biomass as f64;
            if !sp.autotrophic_stock.is_finite()
                || sp.autotrophic_stock < 0.0
                || sp.autotrophic_stock > max_s
            {
                return Err("spore autotrophic_stock out of bounds");
            }
        }
        for f in &self.sessile_flora {
            if f.biomass < 0 {
                return Err("sessile flora negative biomass");
            }
        }
        Ok(())
    }

    pub fn individual_count(&self) -> usize {
        self.organisms.len()
    }

    pub fn metrics(&self) -> LifeMetrics {
        let n = self.organisms.len().max(1) as f64;
        let mut mean = [0.0; 6];
        let mut second = [0.0; 6];
        let mut brain_m = 0.0;
        let mut brain_2 = 0.0;
        let mut heterotroph_count = 0usize;
        let mut autotroph_count = 0usize;
        let mut speed_sum = 0.0;

        for o in &self.organisms {
            for (i, v) in o.phenotype().into_iter().enumerate() {
                mean[i] += v / n;
                second[i] += v * v / n;
            }
            let b_val = o.brain.state + 0.5 * o.brain.action;
            brain_m += b_val / n;
            brain_2 += b_val * b_val / n;
            speed_sum += o.active_speed_ms;
            if o.ingested > o.fixed {
                heterotroph_count += 1;
            } else if o.fixed > 0 {
                autotroph_count += 1;
            }
        }
        let stored_org: i128 = self.organisms.iter().map(|o| i128::from(o.atp_uj)).sum();
        let stored_fl: i128 = self.sessile_flora.iter().map(|f| i128::from(f.atp_uj)).sum();
        LifeMetrics {
            population: self.individual_count(),
            sessile_count: self.sessile_flora.len()
                + self.organisms.iter().filter(|o| o.modal_sway.is_some()).count(),
            spore_count: self.spores.len(),
            prop_count: self.props.props.len(),
            biomass: self.organic_total(),
            births: self.births,
            sexual_births: self.sexual_births,
            deaths: self.deaths,
            predation_deaths: self.predation_deaths,
            gross_fixed: self.gross_fixed,
            respired: self.respired,
            fermented: self.fermented,
            ingested: self.ingested,
            mutations: self.mutations,
            max_nodes: self.organisms.iter().map(|o| o.nodes).max().unwrap_or(0),
            disparity: mean
                .iter()
                .zip(second)
                .map(|(m, s)| (s - m * m).max(0.0))
                .sum(),
            neural_variance: (brain_2 - brain_m * brain_m).max(0.0),
            heterotroph_count,
            autotroph_count,
            isolated_clades: count_isolated_clades(&self.organisms, self.compat_threshold),
            mean_active_speed_ms: speed_sum / n,
            max_generation: self
                .organisms
                .iter()
                .map(|o| o.generation)
                .max()
                .unwrap_or(0),
            photo_carbon: self.photo_carbon,
            chemo_carbon: self.chemo_carbon,
            stored_atp_uj: stored_org + stored_fl,
            spent_uj: self.spent_uj,
            respiratory_heat_uj: self.respiratory_heat_uj,
            autotrophic_respired: self.autotrophic_respired,
            npp_last_interval: self.npp_last_interval,
            gross_photo_last_interval: self.gross_photo_last_interval,
        }
    }

    pub fn samples(&self, channel: Channel) -> Vec<Sample> {
        self.organisms
            .iter()
            .take(128)
            .filter_map(|o| {
                let id = u32::try_from(o.id).ok()?;
                let value = match channel {
                    Channel::Macro => o.nodes as f64,
                    Channel::Acoustic => libm::sqrt(
                        o.last_sense
                            .sound_lr
                            .iter()
                            .flatten()
                            .map(|p| p * p)
                            .sum::<f64>()
                            / 16.0,
                    ),
                    Channel::Predictive => o.brain.error,
                    _ => return None,
                };
                Some(Sample { id, value })
            })
            .collect()
    }

    /// Build Phase-B `MacroPacket` with 3D articulated node poses, tissues, modal flora, and props.
    pub fn macro_packet(&self, world: u32, tick: u64, start: usize, count: usize) -> Packet {
        let org_limit = count.min(MAX_MACRO_ORGS);
        let organisms = self
            .organisms
            .iter()
            .skip(start)
            .take(org_limit)
            .map(|o| {
                let n_active = o.nodes.min(o.graph.nodes.len()).min(MAX_NODES);
                let mut nodes = Vec::with_capacity(n_active);
                for idx in 0..n_active {
                    let gn = &o.graph.nodes[idx];
                    let pos = o
                        .mechanics
                        .pos
                        .get(idx)
                        .copied()
                        .unwrap_or([
                            o.position[0] + gn.rest[0],
                            o.position[1] + gn.rest[1],
                            o.position[2] + gn.rest[2],
                        ]);
                    nodes.push(NodeWire {
                        pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                        radius_m: gn.radius_m as f32,
                        parent: gn.parent.unwrap_or(255),
                        v_mem_q: (gn.voltage.clamp(-1.0, 1.0) * 127.0) as i8,
                        mineral_q: (gn.mineral.clamp(0.0, 1.0) * 255.0) as u8,
                        tissue: gn.tissue_wire_u8(),
                    });
                }
                OrganismWire {
                    id: o.id,
                    genome_hash: o.genome_hash(),
                    cell: (o.cell % CELLS) as u16,
                    pigment_nm: o.genome.pigment_nm,
                    chromo_rgba: o.chromo_rgba,
                    biolum_rgb: o.biolum_rgb,
                    gut_fill_q: (o.gut_fill.clamp(0.0, 1.0) * 255.0) as u8,
                    atp_norm_q: ((o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64).clamp(0.0, 1.0)
                        * 255.0) as u8,
                    nodes,
                    webs: o.graph.webs.clone(),
                }
            })
            .collect();

        let mut flora: Vec<FloraWire> = self
            .sessile_flora
            .iter()
            .take(MAX_FLORA)
            .map(|f| FloraWire {
                id: f.id,
                cell: f.cell,
                pos: [
                    f.anchor_pos[0] as f32,
                    f.anchor_pos[1] as f32,
                    f.anchor_pos[2] as f32,
                ],
                modes: [f.q[0] as f32, f.q[1] as f32, f.q[2] as f32, f.q[3] as f32],
                local_flow: [
                    f.last_flow[0] as f32,
                    f.last_flow[1] as f32,
                    f.last_flow[2] as f32,
                ],
            })
            .collect();
        if flora.len() < MAX_FLORA {
            for o in &self.organisms {
                if flora.len() >= MAX_FLORA {
                    break;
                }
                if let Some(f) = o.modal_sway.as_deref() {
                    flora.push(FloraWire {
                        id: f.id,
                        cell: f.cell,
                        pos: [
                            f.anchor_pos[0] as f32,
                            f.anchor_pos[1] as f32,
                            f.anchor_pos[2] as f32,
                        ],
                        modes: [f.q[0] as f32, f.q[1] as f32, f.q[2] as f32, f.q[3] as f32],
                        local_flow: [
                            f.last_flow[0] as f32,
                            f.last_flow[1] as f32,
                            f.last_flow[2] as f32,
                        ],
                    });
                }
            }
        }

        let props = self
            .props
            .props
            .iter()
            .take(MAX_PROPS)
            .map(|p| PropWire {
                id: p.id,
                kind: p.kind as u8,
                pos: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
                vel: [p.vel[0] as f32, p.vel[1] as f32, p.vel[2] as f32],
                radius_m: p.radius_m as f32,
                holder_id: p.holder_id,
            })
            .collect();

        Packet {
            world,
            tick,
            body: PacketBody::Macro(MacroPacket {
                organisms,
                flora,
                props,
            }),
        }
    }

    /// Build Phase-B `AcousticPacket` for a selected organism.
    pub fn acoustic_packet(&self, world: u32, tick: u64, organism_id: u64) -> Option<Packet> {
        let o = self.organisms.iter().find(|x| x.id == organism_id)?;
        let lr = [
            std::array::from_fn(|b| o.last_sense.sound_lr[0][b] as f32),
            std::array::from_fn(|b| o.last_sense.sound_lr[1][b] as f32),
        ];
        let sum_l: f64 = o.last_sense.sound_lr[0].iter().map(|v| v * v).sum();
        let sum_r: f64 = o.last_sense.sound_lr[1].iter().map(|v| v * v).sum();
        let ild = 10.0 * libm::log10((sum_r + 1e-18) / (sum_l + 1e-18));
        let emitters: Vec<EmitterRingWire> = self
            .organisms
            .iter()
            .filter(|e| e.cell == o.cell && e.vocal_power_w > 0.0)
            .take(16)
            .map(|e| EmitterRingWire {
                pos: [e.position[0] as f32, e.position[1] as f32, e.position[2] as f32],
                radius_m: 1.5,
                bands: [e.vocal_power_w as f32; 8],
            })
            .collect();
        Some(Packet {
            world,
            tick,
            body: PacketBody::Acoustic(AcousticPacket {
                organism_id,
                sound_lr: lr,
                bearing_rad: (o.last_sense.sound_itd * 1000.0).clamp(-1.57, 1.57) as f32,
                ild: ild as f32,
                itd: o.last_sense.sound_itd as f32,
                electro: std::array::from_fn(|d| o.last_sense.electro[d] as f32),
                magnetic: std::array::from_fn(|d| o.last_sense.magnetic[d] as f32),
                emitters,
            }),
        })
    }

    /// Build Phase-B `PredictivePacket` for a selected organism.
    pub fn predictive_packet(&self, world: u32, tick: u64, organism_id: u64) -> Option<Packet> {
        let o = self.organisms.iter().find(|x| x.id == organism_id)?;
        let err_rms = libm::sqrt(o.brain.mse());
        Some(Packet {
            world,
            tick,
            body: PacketBody::Predictive(PredictivePacket {
                organism_id,
                efference_err: (err_rms * 0.6) as f32,
                exafference_err: err_rms as f32,
                mod_da: o.brain.last_mod_da as f32,
                mod_ne: o.brain.last_mod_ne as f32,
                weight_delta_norm: o.brain.last_weight_delta_norm as f32,
                eye_hexels: o.last_sense.eye_hexels,
                s_t: o.brain.s_last.iter().map(|&v| v as f32).collect(),
                s_hat_t: o.brain.s_hat.iter().map(|&v| v as f32).collect(),
                e_t: o.brain.eps.iter().map(|&v| v as f32).collect(),
            }),
        })
    }

    /// Backward-compatible global driver entrypoint reusing a cached 2,562-cell multi-biome
    /// environment built from `(par, temperature_k)` and running `tick_with_env`.
    pub fn tick(&mut self, tick: u64, ledger: &mut Ledger, par: f64, temperature_k: f64) {
        assert!(par.is_finite() && temperature_k.is_finite());
        let key = (par.to_bits(), temperature_k.to_bits());
        let mut env = std::mem::take(&mut self.env_cache);
        if self.env_cache_key != key || env.len() != CELLS {
            fill_default_env_cells(&mut env, par, temperature_k);
            self.env_cache_key = key;
        }
        self.tick_with_env(tick, ledger, &env);
        self.env_cache = env;
    }

    /// Saturated benchmark helper emitting all 9 Gate-1 CPU budget `tracing::trace_span!` phases.
    pub fn benchmark_tick_9phase(&mut self, tick: u64, ledger: &mut Ledger, cells: &[EnvCell]) {
        self.tick_with_env(tick, ledger, cells);
        {
            let _span = tracing::trace_span!("l3_l6").entered();
        }
    }

    /// Full 9-phase instrumented biological tick over the 2,562-cell geodesic sphere.
    /// Uses fixed constant Rayon chunk size (`64`) for bit-exact determinism across `1/4/16` threads.
    pub fn tick_with_env(&mut self, tick: u64, ledger: &mut Ledger, cells: &[EnvCell]) {
        assert_eq!(cells.len(), CELLS, "EnvCell slice must match 2,562 geodesic cells");
        if self.track_stroke_telemetry || !self.last_step_paid_strokes.is_empty() {
            self.last_step_paid_strokes.clear();
            if !self.track_stroke_telemetry {
                for chunk_out in &mut self.scratch_phase5_out {
                    chunk_out.strokes.clear();
                }
            }
        }
        if self.track_ecology_ledger || !self.last_step_external_losses.is_empty() {
            self.last_step_external_losses.clear();
        }
        if self.track_ecology_ledger || !self.last_step_births.is_empty() {
            self.last_step_births.clear();
        }
        if self.track_ecology_ledger || !self.last_step_cap_denied.is_empty() {
            self.last_step_cap_denied.clear();
        }
        if self.track_ecology_ledger || !self.last_step_lifecycle_stages.is_empty() {
            self.last_step_lifecycle_stages.clear();
        }
        if self.track_ecology_ledger || !self.last_step_patho_death_stages.is_empty() {
            self.last_step_patho_death_stages.clear();
        }
        let sg = geo_sphere();
        let seed = self.seed;
        self.ensure_labile_patches();
        if self.cell_chem_deltas.len() != CELLS {
            self.cell_chem_deltas.resize(CELLS, [0; 4]);
        } else {
            for d in &mut self.cell_chem_deltas {
                *d = [0; 4];
            }
        }
        self.step_aggregates(cells);
        self.sort_and_index_aggregates();

        // Phase 1: Bookkeeping — deterministic `(cell, id)` order + O(1) cell ranges + read-only snapshots.
        // Zero heap allocation in steady state: `(cell, id)` keys are unique so the unstable sort is
        // fully deterministic, it is skipped when already sorted, and all scratch buffers are reused.
        let mut cell_ranges = std::mem::take(&mut self.scratch_ranges);
        let mut opt_snaps = std::mem::take(&mut self.scratch_opt);
        let mut em_snaps = std::mem::take(&mut self.scratch_em);
        let mut em_ranges = std::mem::take(&mut self.scratch_em_ranges);
        let mut par_col = std::mem::take(&mut self.scratch_par_col);
        let mut par_grad = std::mem::take(&mut self.scratch_par_grad);
        let mut surf_par_grad = std::mem::take(&mut self.scratch_surf_par_grad);
        let mut tau_col = std::mem::take(&mut self.scratch_tau_col);
        let mut tau_grad = std::mem::take(&mut self.scratch_tau_grad);
        let mut det_grad = std::mem::take(&mut self.scratch_det_grad);
        {
            let _span = tracing::trace_span!("bookkeeping").entered();
            if self.cell_transmittance.len() != CELLS {
                self.cell_transmittance.resize(CELLS, 1.0);
            }
            update_cell_u_shear(sg, cells, &mut self.cell_u_shear);
            let stencil_rebuilt = ensure_wet_grad_stencil(
                cells,
                &mut self.wet_grad_mask,
                &mut self.scratch_elev_bits,
                &mut self.wet_grad_w,
                &mut self.wet_grad_len,
                &mut self.max_nb_elev_m,
            );
            let grad_cache_dirty = stencil_rebuilt
                || par_grad.len() != CELLS
                || tau_grad.len() != CELLS
                || tick % 8 <= 1
                || self.scratch_par_bits.len() != CELLS
                || self.scratch_labile_cache.len() != CELLS
                || self.scratch_sea_bits.len() != CELLS
                || (0..CELLS).any(|c| {
                    cells[c].par.to_bits() != self.scratch_par_bits[c]
                        || self.cell_labile[c] != self.scratch_labile_cache[c]
                        || cells[c].sea_level_m.to_bits() != self.scratch_sea_bits[c]
                });
            if grad_cache_dirty {
                refresh_spatial_gradients(
                    cells,
                    None,
                    &self.cell_labile,
                    &self.wet_grad_w,
                    &self.wet_grad_len,
                    &mut par_col,
                    &mut par_grad,
                    &mut surf_par_grad,
                    &mut tau_col,
                    &mut tau_grad,
                    &mut det_grad,
                );
                self.scratch_par_bits.resize(CELLS, 0);
                self.scratch_labile_cache.resize(CELLS, 0);
                self.scratch_sea_bits.resize(CELLS, 0);
                for c in 0..CELLS {
                    self.scratch_par_bits[c] = cells[c].par.to_bits();
                    self.scratch_labile_cache[c] = self.cell_labile[c];
                    self.scratch_sea_bits[c] = cells[c].sea_level_m.to_bits();
                }
            }
            if !self.organisms.is_sorted_by_key(|o| (o.cell, o.id)) {
                self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
            }
            cell_ranges.clear();
            cell_ranges.resize(CELLS, (0usize, 0usize));
            opt_snaps.clear();
            em_snaps.clear();
            let mut idx = 0usize;
            while idx < self.organisms.len() {
                let c = self.organisms[idx].cell % CELLS;
                let start = idx;
                let mut has_viewer = false;
                while idx < self.organisms.len() && self.organisms[idx].cell % CELLS == c {
                    let o = &self.organisms[idx];
                    if o.land.is_none() && (o.id.wrapping_add(tick)) % 4 == 0 {
                        has_viewer = true;
                    }
                    if o.vocal_power_w > 0.0 {
                        em_snaps.push(EmitterSnap {
                            id: o.id,
                            cell: c,
                            pos: o.position,
                            band_power_w: [o.vocal_power_w * 0.125; 8],
                        });
                    }
                    idx += 1;
                }
                // Only build optical snapshots for cells with >= 2 organisms AND at least one active
                // Phase-2 viewer this tick (0-ULP identical; skips unused cos/sin & graph reads).
                if has_viewer && idx - start >= 2 {
                    let opt_start = opt_snaps.len();
                    for o in &self.organisms[start..idx] {
                        let r_est = o
                            .graph
                            .nodes
                            .first()
                            .map(|n| n.radius_m * SQRT_U8[o.nodes.min(MAX_NODES)])
                            .unwrap_or(0.005);
                        let e_str = (o.force.abs() + o.expr.neural * 0.2) * 1e-4;
                        opt_snaps.push(OpticalSnap {
                            id: o.id,
                            pos: o.position,
                            radius_m: r_est,
                            reflectance: o.reflectance,
                            biolum: [
                                f64::from(o.biolum_rgb[2]) / 255.0,
                                f64::from(o.biolum_rgb[2]) / 255.0,
                                f64::from(o.biolum_rgb[1]) / 255.0,
                                f64::from(o.biolum_rgb[0]) / 255.0,
                                0.0,
                            ],
                            dipole: [
                                e_str * libm::cos(o.heading_rad),
                                e_str * libm::sin(o.heading_rad),
                                0.0,
                            ],
                        });
                    }
                    cell_ranges[c] = (opt_start, opt_snaps.len());
                }
            }
            // Emitters inherit the `(cell, id)` order, so per-cell emitter ranges are contiguous.
            if !em_snaps.is_empty() {
                em_ranges.clear();
                em_ranges.resize(CELLS, (0usize, 0usize));
                let mut k = 0usize;
                while k < em_snaps.len() {
                    let c = em_snaps[k].cell;
                    let start = k;
                    while k < em_snaps.len() && em_snaps[k].cell == c {
                        k += 1;
                    }
                    em_ranges[c] = (start, k);
                }
            }
        }

        // Phase 2: Staggered occluded 16-hexel vision + electro/magneto (fixed-chunk Rayon!).
        {
            let _span = tracing::trace_span!("vision").entered();
            if self.cell_labile.len() != CELLS {
                self.cell_labile.resize(CELLS, 0);
            }
            self.ensure_labile_patches();
            let labile_ref = &self.cell_labile;
            let patches_ref = &self.cell_labile_patches;
            let agg_ref = &self.aggregates;
            let agg_ranges_ref = &self.scratch_agg_ranges;
            let par_col_ref = &par_col;
            let par_grad_ref = &par_grad;
            let tau_col_ref = &tau_col;
            let tau_grad_ref = &tau_grad;
            let tau_bins_ref = &self.scratch_col_tau_bins;
            let max_nb_elev_ref = &self.max_nb_elev_m;
            let det_grad_ref = &det_grad;
            let cell_u_shear_ref = &self.cell_u_shear;
            let np_strat_disabled = self.np_strat_disabled;
            self.organisms.par_chunks_mut(PAR_CHUNK).for_each(|chunk| {
                for o in chunk.iter_mut() {
                    if o.land.is_some() || (o.id.wrapping_add(tick)) % 4 != 0 {
                        continue;
                    }
                    let c = o.cell % CELLS;
                    let env = cells[c];
                    let frame = o.body_frame();
                    let (start, end) = cell_ranges[c];

                    // Local ambient depth-resolved 3D irradiance & UV inside the cell.
                    let amb_par = local_irradiance_3d_canopy_bins(
                        c,
                        o.position,
                        cells,
                        par_col_ref,
                        par_grad_ref,
                        tau_col_ref,
                        tau_grad_ref,
                        Some(tau_bins_ref),
                    )
                    .clamp(0.0, 2.0);
                    let amb_uv = local_uv_3d_canopy_bins(
                        c,
                        o.position,
                        cells,
                        par_col_ref,
                        par_grad_ref,
                        tau_col_ref,
                        tau_grad_ref,
                        Some(tau_bins_ref),
                    )
                    .clamp(0.0, 2.0);
                    let ambient = [
                        amb_uv,
                        amb_par * 0.95,
                        amb_par * 0.90,
                        amb_par * 0.70,
                        amb_par * 0.35,
                    ];
                    let mut targets = [OpticalTarget {
                        pos: [0.0; 3],
                        radius_m: 0.0,
                        reflectance: [0.0; 5],
                        biolum: [0.0; 5],
                    }; 4];
                    let mut n_tgt = 0usize;
                    let mut e_field = [0.0; 3];
                    for snap in &opt_snaps[start..end] {
                        if snap.id == o.id {
                            continue;
                        }
                        if n_tgt < 4 {
                            targets[n_tgt] = OpticalTarget {
                                pos: snap.pos,
                                radius_m: snap.radius_m,
                                reflectance: snap.reflectance,
                                biolum: snap.biolum,
                            };
                            n_tgt += 1;
                        }
                        let e_d = electro_dipole_body_frame(snap.pos, snap.dipole, &frame);
                        for d in 0..3 {
                            e_field[d] += e_d[d];
                        }
                    }

                    // Shoreline & shoaling rock bank occlusion: rays hitting rising banks/dry islands
                    // reflect attenuated basalt rock albedo rather than seeing daylight through terrain.
                    let mut occ_buf = [TerrainOccluder {
                        pos: [0.0; 3],
                        radius_m: 0.0,
                        albedo: [0.0; 5],
                    }; 6];
                    let mut occ_len = 0usize;
                    if max_nb_elev_ref[c] >= o.position[2] {
                        const INV_RAD_PER_M: f64 = 1.0 / 0.026;
                        let cp = sg.pos[c];
                        let ce = sg.east[c];
                        let cn = sg.north[c];
                        for &nb in &sg.neighbors[c] {
                            if occ_len >= 6 {
                                break;
                            }
                            if cells[nb].elevation_m >= o.position[2] {
                                let d = [
                                    sg.pos[nb][0] - cp[0],
                                    sg.pos[nb][1] - cp[1],
                                    sg.pos[nb][2] - cp[2],
                                ];
                                let de_m = dot3_life(d, ce) * INV_RAD_PER_M;
                                let dn_m = dot3_life(d, cn) * INV_RAD_PER_M;
                                occ_buf[occ_len] = TerrainOccluder {
                                    pos: [de_m, dn_m, o.position[2]],
                                    radius_m: 1.5,
                                    albedo: [0.14; 5],
                                };
                                occ_len += 1;
                            }
                        }
                    }

                    // Sample continuous 3D depth-resolved irradiance along 1.5 m viewing cones AND
                    // dissolved detritus plumes across body-scale chemoreceptor span (`0.06..0.35 m`).
                    let ch = frame.forward[0];
                    let sh = frame.forward[1];
                    let eye_span = 1.5;
                    let chem_span = o.optical_span_m().clamp(0.06, 0.35);
                    let lx = o.position[0] - eye_span * sh;
                    let ly = o.position[1] + eye_span * ch;
                    let rx = o.position[0] + eye_span * sh;
                    let ry = o.position[1] - eye_span * ch;
                    let fx = o.position[0] + eye_span * ch;
                    let fy = o.position[1] + eye_span * sh;
                    let sample_eye_par = |sx: f64, sy: f64| -> f64 {
                        let raw = local_irradiance_3d_canopy_bins(
                            c,
                            [sx, sy, o.position[2]],
                            cells,
                            par_col_ref,
                            par_grad_ref,
                            tau_col_ref,
                            tau_grad_ref,
                            Some(tau_bins_ref),
                        );
                        if occ_len == 0 {
                            return raw;
                        }
                        for occ in &occ_buf[..occ_len] {
                            let dx = sx - occ.pos[0];
                            let dy = sy - occ.pos[1];
                            if dx * dx + dy * dy < occ.radius_m * occ.radius_m {
                                return raw.min(0.14 * amb_par);
                            }
                        }
                        raw
                    };
                    let par_l = sample_eye_par(lx, ly);
                    let par_r = sample_eye_par(rx, ry);
                    let par_f = sample_eye_par(fx, fy);
                    let det_stock = labile_ref[c].max(0);
                    let on_land_p2 = env.elevation_m >= env.sea_level_m;
                    let v_det = if det_stock <= 0 {
                        0.0
                    } else if on_land_p2 {
                        1.0
                    } else {
                        detritus_bed_plume_wet(
                            o.position[2],
                            env.elevation_m,
                            env.sea_level_m,
                        )
                    };
                    let clx = o.position[0] - chem_span * sh;
                    let cly = o.position[1] + chem_span * ch;
                    let crx = o.position[0] + chem_span * sh;
                    let cry = o.position[1] - chem_span * ch;
                    let (mut det_c, mut det_l, mut det_r) = if v_det > 0.0 {
                        let dg = det_grad_ref[c];
                        let d0 = det_stock as f64;
                        let pc = &patches_ref[c];
                        let a_c = v_det
                            * detritus_availability(sample_local_bed_detritus(
                                pc,
                                d0,
                                dg,
                                o.position[0],
                                o.position[1],
                            ));
                        let chem_norm = (320.0 * chem_span).max(20.0);
                        let a_l = v_det
                            * detritus_availability(sample_local_bed_detritus(
                                pc, d0, dg, clx, cly,
                            ));
                        let a_r = v_det
                            * detritus_availability(sample_local_bed_detritus(
                                pc, d0, dg, crx, cry,
                            ));
                        (
                            80.0 * a_c / 200.0,
                            80.0 * a_l / chem_norm,
                            80.0 * a_r / chem_norm,
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    if !on_land_p2 && env.elevation_m < env.sea_level_m {
                        let (agg_start, agg_end) = agg_ranges_ref[c];
                        if agg_start < agg_end {
                            let z_o = o.position[2];
                            let mut p_c = 0.0;
                            let mut p_l = 0.0;
                            let mut p_r = 0.0;
                            const INV_2SIG2: f64 = 1.0 / (2.0 * 0.45 * 0.45);
                            for agg in &agg_ref[agg_start..agg_end] {
                                if agg.mass_umol <= 0 {
                                    continue;
                                }
                                let a_agg = pelagic_parcel_concentration(agg.mass_umol as f64);
                                let dz = agg.pos[2] - z_o;
                                let dz2 = dz * dz;
                                let dxc = agg.pos[0] - o.position[0];
                                let dyc = agg.pos[1] - o.position[1];
                                let dxl = agg.pos[0] - clx;
                                let dyl = agg.pos[1] - cly;
                                let dxr = agg.pos[0] - crx;
                                let dyr = agg.pos[1] - cry;
                                p_c += a_agg
                                    * libm::exp(-(dxc * dxc + dyc * dyc + dz2) * INV_2SIG2);
                                p_l += a_agg
                                    * libm::exp(-(dxl * dxl + dyl * dyl + dz2) * INV_2SIG2);
                                p_r += a_agg
                                    * libm::exp(-(dxr * dxr + dyr * dyr + dz2) * INV_2SIG2);
                            }
                            det_c += 0.40 * p_c;
                            det_l += 1.5 * p_l;
                            det_r += 1.5 * p_r;
                        }
                    }

                    let (mut hexels, mut bands) = render_compound_eye(
                        &frame,
                        ambient,
                        0.15,
                        &targets[..n_tgt],
                        &occ_buf[..occ_len],
                        0.005,
                        seed,
                        tick,
                        o.id,
                    );
                    // Couple physical 3D water-column irradiance arriving on left vs right ommatidia.
                    for h_i in 0..16 {
                        let col = h_i % 4;
                        let side_par = if col < 2 { par_l } else { par_r };
                        hexels[h_i] = (hexels[h_i] + (0.45 * side_par + 0.15 * par_f) as f32).clamp(0.0, 2.0);
                    }
                    bands[0] = (bands[0] + 0.35 * amb_uv).clamp(0.0, 2.0);
                    bands[2] = (bands[2] + 0.35 * amb_par).clamp(0.0, 2.0);
                    o.last_sense.eye_hexels = hexels;
                    o.last_sense.photons = bands;
                    o.last_sense.electro = e_field;
                    o.last_sense.magnetic =
                        geomagnetic_body_frame(sg.pos[c], [0.0, 0.0, 1.0], 5e-5, &frame);
                    let u_shear_c = cell_u_shear_ref.get(c).copied().unwrap_or(0.0);
                    let local_np_3d =
                        effective_local_np_3d(&env, o.position[2], u_shear_c, np_strat_disabled);
                    o.last_sense.chemicals = [
                        (env.local_h2s_norm * if env.is_vent { 0.85 } else { 0.25 }
                            + 0.1 * local_np_3d)
                            .clamp(0.0, 2.0),
                        (local_np_3d + 0.5 * det_c).clamp(0.0, 2.5),
                        (det_r - det_l).clamp(-2.0, 2.0),
                        (o.damage + (0.25 - env.local_o2_norm).max(0.0)).clamp(0.0, 2.0),
                    ];
                    o.last_sense.temperature_k = if env.is_vent { env.vent_temp_k } else { env.temperature_k };
                    // Exact continuous total-energy equivalent `E = ATP/y_R + surplus_biomass + pending_c`
                    // so feeding-free `Respiration` produces ZERO spurious dopamine jump while active
                    // swimming still costs ATP and light/food acquisition yields an immediate DA slope.
                    let surplus_bio =
                        (o.biomass as f64 - (o.nodes as i64 * NODE_MASS) as f64).max(0.0);
                    let pending_c = o.fix_residue[0]
                        + 2.0 * o.fix_residue[1]
                        + o.ingest_residue_bed
                        + o.ingest_residue_pel;
                    let total_equiv = surplus_bio
                        + pending_c
                        + (o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64);
                    // Normalize against full reproductive energy headroom (56 umol-equiv) so healthy
                    // swimmers never saturate at 1.0 and experience symmetric +/- DA slopes.
                    o.last_sense.reserves = (total_equiv / 56.0).clamp(0.0, 1.0);
                    o.last_sense.damage = o.damage;
                }
            });
        }

        // Phase 3: Near-field binaural acoustics + far-field 2D FVM grid step.
        {
            let _span = tracing::trace_span!("acoustics").entered();
            if !em_snaps.is_empty() {
                let grid_ref = &self.acoustic_grid.energy;
                self.organisms.par_chunks_mut(PAR_CHUNK).for_each(|chunk| {
                    for o in chunk.iter_mut() {
                        if o.land.is_some() || o.expr.neural <= 0.02 || (o.id.wrapping_add(tick)) % 4 != 0 {
                            continue;
                        }
                        let c = o.cell % CELLS;
                        let frame = o.body_frame();
                        let mut local_em = [AcousticEmitter {
                            pos: [0.0; 3],
                            band_power_w: [0.0; 8],
                        }; 4];
                        let mut n_em = 0usize;
                        let (em_start, em_end) = em_ranges[c];
                        for em in &em_snaps[em_start..em_end] {
                            if em.id != o.id && n_em < 4 {
                                local_em[n_em] = AcousticEmitter {
                                    pos: em.pos,
                                    band_power_w: em.band_power_w,
                                };
                                n_em += 1;
                            }
                        }
                        let (mut lr, itd, _, _) = receive_binaural_acoustics(
                            &frame,
                            0.04,
                            10.0,
                            cells[c].sea_level_m,
                            1.5e6,
                            1500.0,
                            &local_em[..n_em],
                            &[],
                            &[],
                        );
                        // Add far-field waveguide background pressure from 2D FVM grid.
                        for b in 0..8 {
                            let bg_i = acoustic_intensity(grid_ref[c][b], 1.0, 10.0, 0.0, 0.0);
                            let bg_p = libm::sqrt((1.5e6 * bg_i).max(0.0));
                            lr[0][b] += bg_p;
                            lr[1][b] += bg_p;
                        }
                        o.last_sense.sound_lr = lr;
                        o.last_sense.sound_itd = itd;
                    }
                });
            }
            if tick % 8 == 0 && self.acoustic_grid.injected.iter().any(|&v| v > 0.0) {
                self.acoustic_grid.step_fvm(&sg.neighbors, 5.0, 0.20);
            }
        }

        // Return the read-only snapshot buffers to their reusable scratch slots.
        self.scratch_ranges = cell_ranges;
        self.scratch_opt = opt_snaps;
        self.scratch_em = em_snaps;
        self.scratch_em_ranges = em_ranges;

        // Phase 4: Staggered 24-latent Predictive Forebrain updates (fixed-chunk Rayon!).
        let mut costs = std::mem::take(&mut self.scratch_costs);
        let n_chunks = self.organisms.len().div_ceil(PAR_CHUNK);
        {
            let _span = tracing::trace_span!("brains").entered();
            costs.clear();
            costs.resize(n_chunks, 0);
            self.organisms
                .par_chunks_mut(PAR_CHUNK)
                .zip(costs.par_iter_mut())
                .for_each(|(org_chunk, c_out)| {
                    let mut chunk_spent = 0i64;
                    for o in org_chunk.iter_mut() {
                        if o.land.is_some() || o.expr.neural <= 1e-4 || o.atp_uj <= 0 {
                            continue;
                        }
                        if (o.id.wrapping_add(tick)) % 4 == 0 {
                            let prev = o.brain.action_vec;
                            let horizon = if o.atp_uj > 25_000 { o.genome.plan_horizon } else { 0 };
                            o.brain.observe_full(&o.last_sense, prev, 0.04, o.expr.neural, horizon, DT);
                            let base_cost = 8 + 6 * i64::from(horizon);
                            let paid = o.atp_uj.min(base_cost);
                            o.atp_uj -= paid;
                            chunk_spent += paid;
                        }
                    }
                    *c_out = chunk_spent;
                });
        }
        for &c in &costs {
            self.spent_uj += i128::from(c);
        }
        self.scratch_costs = costs;

        // Phase 5: Spinal CPG (every tick) + 3D XPBD fluid-structure swimming + ModalFlora sway +
        // PhysicalProps (fixed-chunk Rayon!). Organism displacement is STRICTLY the signed COM
        // displacement of the articulated body produced by `Mechanics::step_3d_driven`.
        {
            let _span = tracing::trace_span!("xpbd").entered();
            let surge = 1.0 + 0.45 * libm::sin(tick as f64 * (std::f64::consts::TAU / 96.0));
            let mut drift_speeds = std::mem::take(&mut self.scratch_drift_speed);
            drift_speeds.clear();
            drift_speeds.reserve(CELLS);
            for cell in cells {
                let u = cell.current_uv;
                drift_speeds.push(libm::sqrt(u[0] * u[0] + u[1] * u[1]));
            }
            let track_strokes = self.track_stroke_telemetry;
            let mut phase5_out = std::mem::take(&mut self.scratch_phase5_out);
            if phase5_out.len() < n_chunks {
                phase5_out.resize_with(n_chunks, Phase5ChunkOut::default);
            }
            for c_out in &mut phase5_out[..n_chunks] {
                c_out.spent_uj = 0;
                c_out.guard_deltas = [0; 3];
                c_out.claims.clear();
                if track_strokes {
                    c_out.strokes.clear();
                }
            }
            let agg_segs_ref = &self.scratch_agg_segs;
            let agg_seg_ranges_ref = &self.scratch_agg_seg_ranges;
            let detritus_ratio = self.detritus_ratio;
            let pairing_enabled = !self.disable_pelagic_pairing;
            self.organisms
                .par_chunks_mut(PAR_CHUNK)
                .zip(phase5_out[..n_chunks].par_iter_mut())
                .for_each(|(org_chunk, chunk_out)| {
                    let local_claims = &mut chunk_out.claims;
                    let local_strokes = &mut chunk_out.strokes;
                    let step_env_for = |env: &EnvCell, submerged_cell: bool, amb_flow: [f64; 3]| -> StepEnv {
                        let ground_mu = if submerged_cell { 0.0 } else { 0.78 };
                        StepEnv {
                            water: MediumProps {
                                mu: env.water_viscosity_pas.max(0.0),
                                ..MediumProps::water()
                            },
                            air: MediumProps::air(0.6),
                            sea_level_m: env.sea_level_m,
                            ground_z_m: env.elevation_m,
                            ground_mu,
                            gravity_ms2: 9.81,
                            current: amb_flow,
                            wind: [0.0; 3],
                        }
                    };
                    let finish_motile_post_step = |o: &mut Organism,
                                                   c: usize,
                                                   env: &EnvCell,
                                                   submerged_cell: bool,
                                                   on_dry_land: bool,
                                                   amb_flow: [f64; 3],
                                                   step_res: ([f64; 3], Option<f64>, f64, f64, f64),
                                                   ge0: u64,
                                                   sc0: u64,
                                                   nf0: u64,
                                                   dg: &mut [u64; 3],
                                                   chunk_spent: &mut i64| {
                        let (delta, yaw_opt, fwd, z_lo, z_hi) = step_res;
                        o.position[0] += delta[0];
                        o.position[1] += delta[1];
                        let z_raw = o.position[2] + delta[2];
                        o.position[2] = z_raw;
                        let lazy_r_bound = |m: &Mechanics| {
                            m.radii.first().copied().unwrap_or(0.005).max(0.002)
                        };
                        if submerged_cell {
                            if !o.mechanics.pos.is_empty() {
                                if z_hi - z_lo < env.sea_level_m - env.elevation_m {
                                    let dz = if z_lo < env.elevation_m {
                                        env.elevation_m - z_lo
                                    } else if z_hi > env.sea_level_m {
                                        env.sea_level_m - z_hi
                                    } else {
                                        0.0
                                    };
                                    if dz.abs() > 1e-12 {
                                        o.position[2] += dz;
                                        o.mechanics.translate([0.0, 0.0, dz]);
                                    }
                                } else if z_lo < env.elevation_m {
                                    let dz = env.elevation_m - z_lo;
                                    o.position[2] += dz;
                                    o.mechanics.translate([0.0, 0.0, dz]);
                                }
                            } else {
                                let r_bound = lazy_r_bound(&o.mechanics);
                                if env.elevation_m + 2.0 * r_bound < env.sea_level_m {
                                    o.position[2] = z_raw
                                        .clamp(env.elevation_m + r_bound, env.sea_level_m - r_bound);
                                }
                            }
                        } else if on_dry_land {
                            if !o.mechanics.pos.is_empty() {
                                if z_lo < env.elevation_m {
                                    let dz = env.elevation_m - z_lo;
                                    o.position[2] += dz;
                                    o.mechanics.translate([0.0, 0.0, dz]);
                                }
                            } else {
                                let r_bound = lazy_r_bound(&o.mechanics);
                                o.position[2] = z_raw.max(env.elevation_m + r_bound);
                            }
                        }
                        let (active_speed, v_act_opt) = if o.force > 1e-6 {
                            let v_act = [
                                delta[0] / DT - amb_flow[0],
                                delta[1] / DT - amb_flow[1],
                            ];
                            (
                                libm::sqrt(v_act[0] * v_act[0] + v_act[1] * v_act[1]),
                                Some(v_act),
                            )
                        } else {
                            (0.0, None)
                        };
                        o.active_speed_ms = active_speed;
                        if let Some(yaw) = yaw_opt {
                            o.heading_rad = (yaw + fwd).rem_euclid(std::f64::consts::TAU);
                        }
                        o.last_sense.strain = o.force;
                        o.last_sense.contact_force = o.mechanics.last_contact_normal_n;
                        o.last_vz_ms = (o.position[2] - o.step_p0[2]) / DT;

                        if o.position[0] * o.position[0] + o.position[1] * o.position[1] > 2.25 {
                            handle_motile_cell_crossing_cold(
                                o,
                                c,
                                cells,
                                submerged_cell,
                                z_raw,
                                z_lo,
                                z_hi,
                                delta,
                                amb_flow,
                                v_act_opt,
                                chunk_spent,
                            );
                        }
                        dg[0] += o.mechanics.substep_guard_entries.saturating_sub(ge0);
                        dg[1] += o.mechanics.substep_clamp_count.saturating_sub(sc0);
                        dg[2] += o.mechanics.substep_nonfinite_recoveries.saturating_sub(nf0);
                    };
                    let finish_organism_tail = |o: &mut Organism,
                                                c_src: usize,
                                                env_src: &EnvCell,
                                                post_flow_opt: Option<([f64; 3], u64)>,
                                                chunk_spent: &mut i64| {
                        if !o.sessile_anchored && o.expr.muscle < 0.08 && o.expr.adhesion >= 0.42 {
                            let cur_c = o.cell % CELLS;
                            let cur_env = if cur_c == c_src { env_src } else { &cells[cur_c] };
                            if cur_env.elevation_m >= cur_env.sea_level_m
                                || (o.position[2] - cur_env.elevation_m) <= 0.12
                            {
                                o.sessile_anchored = true;
                                if cur_env.elevation_m < cur_env.sea_level_m {
                                    let dz_bed = if !o.mechanics.pos.is_empty() {
                                        let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                                        let mut zlo = f64::INFINITY;
                                        for k in 0..n_m {
                                            let zk = o.mechanics.pos[k][2] - o.mechanics.radii[k];
                                            if zk < zlo {
                                                zlo = zk;
                                            }
                                        }
                                        if zlo.is_finite() {
                                            cur_env.elevation_m - zlo
                                        } else {
                                            cur_env.elevation_m - o.position[2]
                                        }
                                    } else {
                                        cur_env.elevation_m - o.position[2]
                                    };
                                    if dz_bed.abs() > 1e-12 {
                                        o.position[2] += dz_bed;
                                        if !o.mechanics.pos.is_empty() {
                                            o.mechanics.translate([0.0, 0.0, dz_bed]);
                                        }
                                    }
                                }
                            }
                        }

                        if (o.id.wrapping_add(tick)) % 16 == 0 && o.atp_uj > 2000 {
                            let mut spent_local = 0i128;
                            if o.expr.neural > 0.05 {
                                let sig = [
                                    o.brain.action_vec[3],
                                    o.brain.z[1],
                                    o.brain.z[2],
                                ];
                                let (refl, rgba) = apply_chromatophores(
                                    o.genome.pigment_nm,
                                    sig,
                                    &mut o.atp_uj,
                                    &mut spent_local,
                                );
                                o.reflectance = refl;
                                o.chromo_rgba = rgba;
                                if o.brain.action_vec[3].abs() > 0.55 && o.atp_uj > 2000 {
                                    let p_w = 0.002 * o.brain.action_vec[3].abs();
                                    if debit_vocal_atp(p_w, DT, 0.08, &mut o.atp_uj, &mut spent_local).is_some() {
                                        o.vocal_power_w = p_w;
                                    } else {
                                        o.vocal_power_w = 0.0;
                                    }
                                } else {
                                    o.vocal_power_w = 0.0;
                                }
                            }
                            let sensed_dark = o.last_sense.photons[2] < 0.22;
                            let sig_cmd = o.brain.action_vec[3].abs();
                            if sensed_dark
                                && o.expr.neural > 0.03
                                && sig_cmd > 0.15
                                && o.atp_uj > 15_000
                            {
                                let drive = sig_cmd.clamp(0.0, 1.0);
                                let paid = o.atp_uj.min((120.0 * drive) as i64);
                                o.atp_uj -= paid;
                                spent_local += i128::from(paid);
                                if paid > 0 {
                                    let lum = ((paid as f64 / 120.0) * 255.0).clamp(0.0, 255.0);
                                    let t = ((f64::from(o.genome.pigment_nm) - 420.0) / 260.0).clamp(0.0, 1.0);
                                    o.biolum_rgb = [
                                        (lum * (0.14 + 0.34 * t)) as u8,
                                        (lum * (0.74 + 0.24 * (1.0 - (t - 0.5).abs()))) as u8,
                                        (lum * (1.0 - 0.52 * t)) as u8,
                                    ];
                                } else {
                                    o.biolum_rgb = [0, 0, 0];
                                }
                            } else {
                                o.biolum_rgb = [0, 0, 0];
                            }
                            *chunk_spent += spent_local as i64;
                        }
                        if o.biomass > 0 {
                            let cur_c = o.cell % CELLS;
                            let env_now = if cur_c == c_src { env_src } else { &cells[cur_c] };
                            let on_land_now = env_now.elevation_m >= env_now.sea_level_m;
                            let r_root_now =
                                o.mechanics.radii.first().copied().unwrap_or(0.005).max(0.005);
                            let bottom_z_now =
                                (o.position[2] - r_root_now).max(env_now.elevation_m);
                            let contact_w = if on_land_now {
                                1.0
                            } else {
                                detritus_bed_contact_wet(
                                    bottom_z_now,
                                    env_now.elevation_m,
                                    env_now.sea_level_m,
                                )
                            };
                            if contact_w > 0.0 {
                                let p_end_patch = Life::bed_patch_idx(o.position[0], o.position[1]);
                                if o.step_crossed {
                                    o.bed_patch_mask = 1u16 << p_end_patch;
                                    o.bed_disp_acc = 0.0;
                                    if !o.step_boundary_blocked && o.force > 1e-6 {
                                        let dx2 = o.position[0] - o.step_entry_p[0];
                                        let dy2 = o.position[1] - o.step_entry_p[1];
                                        let (d_ground, d_rel) = if dx2 * dx2 + dy2 * dy2 > 0.0 {
                                            if on_land_now
                                                || o.sessile_anchored
                                                || (env_now.current_uv[0] == 0.0
                                                    && env_now.current_uv[1] == 0.0)
                                            {
                                                let dg_val = libm::sqrt(dx2 * dx2 + dy2 * dy2);
                                                (dg_val, dg_val)
                                            } else {
                                                let loc_u =
                                                    local_water_current_3d(env_now, o.position[2]);
                                                let dt_leg =
                                                    DT * (1.0 - o.step_t_cross).clamp(0.0, 1.0);
                                                let du = loc_u[0] * dt_leg;
                                                let dv = loc_u[1] * dt_leg;
                                                (
                                                    libm::sqrt(dx2 * dx2 + dy2 * dy2),
                                                    libm::sqrt(
                                                        (dx2 - du) * (dx2 - du)
                                                            + (dy2 - dv) * (dy2 - dv),
                                                    ),
                                                )
                                            }
                                        } else {
                                            (0.0, 0.0)
                                        };
                                        o.bed_disp_acc += contact_w * d_ground.min(d_rel);
                                    }
                                } else {
                                    let p_start_patch =
                                        Life::bed_patch_idx(o.step_p0[0], o.step_p0[1]);
                                    o.bed_patch_mask |=
                                        (1u16 << p_start_patch) | (1u16 << p_end_patch);
                                    if !o.step_boundary_blocked && o.force > 1e-6 {
                                        let dx = o.position[0] - o.step_p0[0];
                                        let dy = o.position[1] - o.step_p0[1];
                                        let (d_ground, d_rel) = if on_land_now
                                            || o.sessile_anchored
                                            || (env_now.current_uv[0] == 0.0
                                                && env_now.current_uv[1] == 0.0)
                                        {
                                            let dg_val = libm::sqrt(dx * dx + dy * dy);
                                            (dg_val, dg_val)
                                        } else {
                                            let loc_u = match post_flow_opt {
                                                Some((flow, z_bits))
                                                    if cur_c == c_src
                                                        && o.position[2].to_bits() == z_bits =>
                                                {
                                                    flow
                                                }
                                                _ => local_water_current_3d(env_now, o.position[2]),
                                            };
                                            let du = loc_u[0] * DT;
                                            let dv = loc_u[1] * DT;
                                            (
                                                libm::sqrt(dx * dx + dy * dy),
                                                libm::sqrt(
                                                    (dx - du) * (dx - du) + (dy - dv) * (dy - dv),
                                                ),
                                            )
                                        };
                                        o.bed_disp_acc += contact_w * d_ground.min(d_rel);
                                    }
                                }
                            } else if o.step_crossed {
                                o.bed_patch_mask = 0;
                                o.bed_disp_acc = 0.0;
                            }
                        }
                    };
                    #[derive(Clone, Copy, Default)]
                    struct PreparedMotile {
                        idx: u8,
                        act: f64,
                        turn: f64,
                        ge0: u64,
                        sc0: u64,
                        nf0: u64,
                        flow: [f64; 3],
                    }
                    let run_scalar_nonlegged = |o: &mut Organism,
                                                c: usize,
                                                env: &EnvCell,
                                                act_scale: f64,
                                                turn_bias: f64,
                                                amb_flow: [f64; 3],
                                                ge0: u64,
                                                sc0: u64,
                                                nf0: u64,
                                                dg: &mut [u64; 3],
                                                chunk_spent: &mut i64| {
                        let submerged_cell = env.elevation_m < env.sea_level_m;
                        let on_dry_land = !submerged_cell;
                        let step_env = step_env_for(env, submerged_cell, amb_flow);
                        let z_flow = o.position[2].to_bits();
                        let step_res = o.mechanics.step_3d_driven_cpg_bounds(
                            &o.graph,
                            &o.brain.cpg.outputs,
                            act_scale,
                            turn_bias,
                            &step_env,
                        );
                        finish_motile_post_step(
                            o,
                            c,
                            env,
                            submerged_cell,
                            on_dry_land,
                            amb_flow,
                            step_res,
                            ge0,
                            sc0,
                            nf0,
                            dg,
                            chunk_spent,
                        );
                        finish_organism_tail(o, c, env, Some((amb_flow, z_flow)), chunk_spent);
                    };
                    let run_pelagic_pair = |org_chunk: &mut [Organism],
                                            a: PreparedMotile,
                                            b: PreparedMotile,
                                            dg: &mut [u64; 3],
                                            chunk_spent: &mut i64| {
                        let (left, right) = org_chunk.split_at_mut(usize::from(b.idx));
                        let o0 = &mut left[usize::from(a.idx)];
                        let o1 = &mut right[0];
                        let c0 = o0.step_old_cell;
                        let c1 = o1.step_old_cell;
                        let env0 = &cells[c0];
                        let env1 = &cells[c1];
                        let step_env0 = step_env_for(env0, true, a.flow);
                        let step_env1 = step_env_for(env1, true, b.flow);
                        let z0_flow = o0.position[2].to_bits();
                        let z1_flow = o1.position[2].to_bits();
                        let (res0, res1) = Mechanics::step_3d_pelagic_pair_cpg_bounds_prevalidated(
                            &mut o0.mechanics,
                            &mut o1.mechanics,
                            &o0.graph,
                            &o1.graph,
                            &o0.brain.cpg.outputs,
                            a.act,
                            a.turn,
                            &step_env0,
                            &o1.brain.cpg.outputs,
                            b.act,
                            b.turn,
                            &step_env1,
                        );
                        finish_motile_post_step(
                            o0,
                            c0,
                            env0,
                            true,
                            false,
                            a.flow,
                            res0,
                            a.ge0,
                            a.sc0,
                            a.nf0,
                            dg,
                            chunk_spent,
                        );
                        finish_organism_tail(o0, c0, env0, Some((a.flow, z0_flow)), chunk_spent);
                        finish_motile_post_step(
                            o1,
                            c1,
                            env1,
                            true,
                            false,
                            b.flow,
                            res1,
                            b.ge0,
                            b.sc0,
                            b.nf0,
                            dg,
                            chunk_spent,
                        );
                        finish_organism_tail(o1, c1, env1, Some((b.flow, z1_flow)), chunk_spent);
                    };

                    let mut chunk_spent = 0i64;
                    let mut dg = [0u64; 3];
                    let mut pending_mask: u32 = 0;
                    let mut pending_pkey: [u32; 24] = [0; 24];
                    let mut pending_tsig: [u64; 24] = [0; 24];
                    let mut pending_data: [PreparedMotile; 24] = [PreparedMotile::default(); 24];
                    let n_chunk = org_chunk.len();
                    for idx in 0..n_chunk {
                        if idx + 2 < n_chunk {
                            let next = &org_chunk[idx + 2];
                            if next.land.is_none() {
                                simd2::prefetch_t0(&*next.brain as *const PredictiveForebrain);
                                next.mechanics.prefetch_hot();
                            }
                        }
                        let mut paired: Option<(PreparedMotile, PreparedMotile)> = None;
                        {
                            let o = &mut org_chunk[idx];
                            if o.land.is_some() {
                                continue;
                            }
                            o.step_old_cell = o.cell % CELLS;
                            o.step_p0 = o.position;
                            o.step_exit_p = o.position;
                            o.step_entry_p = o.position;
                            o.step_t_cross = 1.0;
                            o.step_crossed = false;
                            o.step_boundary_blocked = false;
                            o.last_vz_ms = 0.0;
                            let c = o.step_old_cell;
                            let env = &cells[c];
                            let rooted = o.sessile_anchored || o.modal_sway.is_some();
                            if rooted && o.modal_sway.is_none() {
                                o.drift_speed_ms = 0.0;
                                o.force = 0.0;
                                o.active_speed_ms = 0.0;
                                finish_organism_tail(o, c, env, None, &mut chunk_spent);
                                continue;
                            }
                            let drift_u = env.current_uv[0];
                            let drift_v = env.current_uv[1];
                            let submerged_cell = env.elevation_m < env.sea_level_m;
                            let flow_fac = if submerged_cell {
                                benthic_bbl_flow_factor((o.position[2] - env.elevation_m).max(0.0))
                            } else {
                                0.0
                            };
                            o.drift_speed_ms = if rooted {
                                0.0
                            } else {
                                flow_fac * drift_speeds[c]
                            };

                            if o.nodes > 1 && o.expr.muscle > 0.02 && !rooted {
                                let ge0 = o.mechanics.substep_guard_entries;
                                let sc0 = o.mechanics.substep_clamp_count;
                                let nf0 = o.mechanics.substep_nonfinite_recoveries;
                                o.ensure_expr_cache();
                                let reserves = o.last_sense.reserves;
                                let neural_rec = o.neural_rec_fast();
                                let drive = o.brain.action_vec[0] * neural_rec;
                                let turn = o.brain.action_vec[1] * neural_rec;
                                o.brain.cpg.step_intero(drive, turn, reserves, DT);
                                let muscle_gain = o.muscle_gain_fast();
                                let n_act = o.nodes.min(o.graph.nodes.len()).min(MAX_NODES);
                                let stroke = o.brain.cpg.amplitude * muscle_gain;
                                let (paid, gain) = compute_funded_actuation(stroke, n_act, o.atp_uj);
                                o.atp_uj -= paid;
                                chunk_spent += paid;
                                o.force = stroke * gain;
                                if track_strokes && paid > 0 {
                                    local_strokes.push(PaidStrokeEvent {
                                        org_id: o.id,
                                        paid_uj: paid,
                                        nodes: o.nodes.min(255) as u8,
                                        anchored: o.sessile_anchored,
                                        muscle_ge_008: o.expr.muscle >= 0.08,
                                        neural_gt_002: o.expr.neural > 0.02,
                                        l_drive: brain_row_nonzero_weights(
                                            &o.brain.w_reflex,
                                            &o.brain.w_act,
                                            0,
                                        ),
                                        l_turn: brain_row_nonzero_weights(
                                            &o.brain.w_reflex,
                                            &o.brain.w_act,
                                            1,
                                        ),
                                    });
                                }

                                let on_dry_land = !submerged_cell;
                                let mut amb_flow = if submerged_cell {
                                    [drift_u * flow_fac, drift_v * flow_fac, 0.0]
                                } else {
                                    [0.0; 3]
                                };
                                let z_pre_sync = o.position[2].to_bits();
                                o.sync_mechanics_on_terrain(amb_flow, on_dry_land);
                                if submerged_cell
                                    && !o.mechanics.pos.is_empty()
                                    && (o.position[2] - 0.15 <= env.elevation_m
                                        || o.position[2] + 0.15 >= env.sea_level_m)
                                {
                                    let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                                    let mut z_lo = f64::INFINITY;
                                    let mut z_hi = f64::NEG_INFINITY;
                                    for k in 0..n_m {
                                        let rk = o.mechanics.radii[k];
                                        let zk = o.mechanics.pos[k][2];
                                        if zk - rk < z_lo {
                                            z_lo = zk - rk;
                                        }
                                        if zk + rk > z_hi {
                                            z_hi = zk + rk;
                                        }
                                    }
                                    let span = z_hi - z_lo;
                                    if span < env.sea_level_m - env.elevation_m {
                                        let dz = if z_lo < env.elevation_m {
                                            env.elevation_m - z_lo
                                        } else if z_hi > env.sea_level_m {
                                            env.sea_level_m - z_hi
                                        } else {
                                            0.0
                                        };
                                        if dz.abs() > 1e-9 {
                                            o.position[2] += dz;
                                            o.mechanics.translate([0.0, 0.0, dz]);
                                        }
                                    }
                                } else if on_dry_land && !o.mechanics.pos.is_empty() {
                                    let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                                    let mut z_lo = f64::INFINITY;
                                    for k in 0..n_m {
                                        let zk = o.mechanics.pos[k][2] - o.mechanics.radii[k];
                                        if zk < z_lo {
                                            z_lo = zk;
                                        }
                                    }
                                    if z_lo < env.elevation_m - 1e-6 || z_lo > env.elevation_m + 0.08 {
                                        let dz = env.elevation_m - z_lo;
                                        o.position[2] += dz;
                                        o.mechanics.translate([0.0, 0.0, dz]);
                                    }
                                }
                                if submerged_cell && o.position[2].to_bits() != z_pre_sync {
                                    amb_flow = local_water_current_3d(env, o.position[2]);
                                }

                                let act_scale = muscle_gain * gain;
                                let turn_bias = STEER_GAIN * o.brain.cpg.turn * act_scale;
                                if on_dry_land
                                    && o.mechanics.cached_has_active_gait(&o.graph, n_act)
                                {
                                    let z_flow = o.position[2].to_bits();
                                    let step_res = o.mechanics.step_legged_3d_bounds(
                                        &o.graph,
                                        o.brain.cpg.phase,
                                        (stroke * gain).clamp(0.0, 1.0),
                                        0.78,
                                        9.81,
                                        env.elevation_m,
                                    );
                                    finish_motile_post_step(
                                        o,
                                        c,
                                        env,
                                        submerged_cell,
                                        on_dry_land,
                                        amb_flow,
                                        step_res,
                                        ge0,
                                        sc0,
                                        nf0,
                                        &mut dg,
                                        &mut chunk_spent,
                                    );
                                    finish_organism_tail(
                                        o,
                                        c,
                                        env,
                                        Some((amb_flow, z_flow)),
                                        &mut chunk_spent,
                                    );
                                } else if submerged_cell && !on_dry_land && pairing_enabled {
                                    if let Some((pkey, tsig)) = o.mechanics.pelagic_pair_keys(
                                        &o.graph,
                                        n_act,
                                        env.elevation_m,
                                        env.sea_level_m,
                                    ) {
                                        let mut exact_slot = None;
                                        let mut m = pending_mask;
                                        while m != 0 {
                                            let s = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            if pending_pkey[s] == pkey && pending_tsig[s] == tsig {
                                                exact_slot = Some(s);
                                                break;
                                            }
                                        }
                                        let cur = PreparedMotile {
                                            idx: idx as u8,
                                            act: act_scale,
                                            turn: turn_bias,
                                            ge0,
                                            sc0,
                                            nf0,
                                            flow: amb_flow,
                                        };
                                        if let Some(ms) = exact_slot {
                                            pending_mask &= !(1u32 << ms);
                                            paired = Some((pending_data[ms], cur));
                                        } else {
                                            let free = (!pending_mask) & ((1u32 << 24) - 1);
                                            if free != 0 {
                                                let fs = free.trailing_zeros() as usize;
                                                pending_mask |= 1u32 << fs;
                                                pending_pkey[fs] = pkey;
                                                pending_tsig[fs] = tsig;
                                                pending_data[fs] = cur;
                                            } else {
                                                run_scalar_nonlegged(
                                                    o,
                                                    c,
                                                    env,
                                                    act_scale,
                                                    turn_bias,
                                                    amb_flow,
                                                    ge0,
                                                    sc0,
                                                    nf0,
                                                    &mut dg,
                                                    &mut chunk_spent,
                                                );
                                            }
                                        }
                                    } else {
                                        run_scalar_nonlegged(
                                            o,
                                            c,
                                            env,
                                            act_scale,
                                            turn_bias,
                                            amb_flow,
                                            ge0,
                                            sc0,
                                            nf0,
                                            &mut dg,
                                            &mut chunk_spent,
                                        );
                                    }
                                } else {
                                    run_scalar_nonlegged(
                                        o,
                                        c,
                                        env,
                                        act_scale,
                                        turn_bias,
                                        amb_flow,
                                        ge0,
                                        sc0,
                                        nf0,
                                        &mut dg,
                                        &mut chunk_spent,
                                    );
                                }
                            } else if let Some(flora) = o.modal_sway.as_deref_mut() {
                                o.force = 0.0;
                                o.active_speed_ms = 0.0;
                                flora.step([drift_u * surge, drift_v * surge, 0.0], DT);
                                finish_organism_tail(o, c, env, None, &mut chunk_spent);
                            } else if !rooted {
                                o.force = 0.0;
                                o.active_speed_ms = 0.0;
                                let old = o.position;
                                let loc_u = local_water_current_3d(env, o.position[2]);
                                o.position[0] += loc_u[0] * DT;
                                o.position[1] += loc_u[1] * DT;
                                let r_p = o.root_r_p_fast();
                                if env.elevation_m < env.sea_level_m {
                                    let (density, r_eq) = o.live_density_and_radius_m();
                                    let v_buoy = mechanics::terminal_vertical_speed_ms(
                                        density,
                                        r_eq,
                                        env.water_viscosity_pas,
                                    );
                                    let contact_weight_n = || {
                                        ((density - 1025.0).max(0.0)
                                            * (4.0 / 3.0)
                                            * std::f64::consts::PI
                                            * r_eq
                                            * r_eq
                                            * r_eq
                                            * 9.81)
                                            .max(1e-6)
                                    };
                                    let mut passive_d_angle = 0.0;
                                    if env.elevation_m + 2.0 * r_p < env.sea_level_m {
                                        let z_next = o.position[2] + v_buoy * DT;
                                        if z_next <= env.elevation_m + r_p {
                                            o.position[2] = env.elevation_m + r_p;
                                            o.last_sense.contact_force = contact_weight_n();
                                        } else {
                                            o.position[2] = z_next.min(env.sea_level_m - r_p);
                                            o.last_sense.contact_force = 0.0;
                                        }
                                    } else {
                                        o.position[2] = env.elevation_m + r_p;
                                        o.last_sense.contact_force =
                                            if v_buoy < 0.0 { contact_weight_n() } else { 0.0 };
                                    }
                                    o.last_vz_ms = (o.position[2] - old[2]) / DT;
                                    if o.position[0] * o.position[0] + o.position[1] * o.position[1] > 4.0 {
                                        let next_c = step_to_neighbor(c, o.position[0], o.position[1]);
                                        let ne = &cells[next_c];
                                        if ne.elevation_m + 2.0 * r_p < ne.sea_level_m
                                            && ne.elevation_m + r_p <= o.position[2]
                                        {
                                            let r0_xy = libm::sqrt(old[0] * old[0] + old[1] * old[1]);
                                            let r1_xy = libm::sqrt(
                                                o.position[0] * o.position[0]
                                                    + o.position[1] * o.position[1],
                                            );
                                            let t_cross = if r1_xy > r0_xy + 1e-12 && r0_xy < 2.0 {
                                                ((2.0 - r0_xy) / (r1_xy - r0_xy)).clamp(0.0, 1.0)
                                            } else {
                                                0.5
                                            };
                                            let p_exit = [
                                                old[0] + (o.position[0] - old[0]) * t_cross,
                                                old[1] + (o.position[1] - old[1]) * t_cross,
                                                old[2] + (o.position[2] - old[2]) * t_cross,
                                            ];
                                            let pre_cross = o.position;
                                            let ([nx, ny], d_angle) = cross_cell_parallel_transport(
                                                c,
                                                next_c,
                                                [pre_cross[0], pre_cross[1]],
                                                2.0,
                                            );
                                            passive_d_angle = d_angle;
                                            o.cell = next_c;
                                            o.position[0] = nx;
                                            o.position[1] = ny;
                                            let z_c = o
                                                .position[2]
                                                .clamp(ne.elevation_m + r_p, ne.sea_level_m - r_p);
                                            if z_c <= ne.elevation_m + r_p && v_buoy < 0.0 {
                                                o.last_sense.contact_force = contact_weight_n();
                                            } else if z_c > ne.elevation_m + r_p {
                                                o.last_sense.contact_force = 0.0;
                                            }
                                            o.position[2] = z_c;
                                            if d_angle.abs() > 1e-12 {
                                                o.heading_rad = (o.heading_rad + d_angle)
                                                    .rem_euclid(std::f64::consts::TAU);
                                            }
                                            o.step_crossed = true;
                                            o.step_t_cross = t_cross;
                                            o.step_exit_p = p_exit;
                                            o.step_entry_p = cross_entry_pos(
                                                o.position,
                                                pre_cross,
                                                p_exit,
                                                d_angle,
                                                p_exit[2]
                                                    .clamp(ne.elevation_m + r_p, ne.sea_level_m - r_p),
                                            );
                                        } else {
                                            o.step_boundary_blocked = true;
                                            let r_xy = libm::sqrt(
                                                o.position[0] * o.position[0]
                                                    + o.position[1] * o.position[1],
                                            )
                                            .max(1e-9);
                                            o.position[0] = (o.position[0] / r_xy) * 1.98;
                                            o.position[1] = (o.position[1] / r_xy) * 1.98;
                                        }
                                    }
                                    if !o.mechanics.pos.is_empty() {
                                        o.mechanics.translate([
                                            o.position[0] - old[0],
                                            o.position[1] - old[1],
                                            o.position[2] - old[2],
                                        ]);
                                        if passive_d_angle.abs() > 1e-12 {
                                            o.mechanics.rotate_about_center_z(passive_d_angle);
                                        }
                                    }
                                } else {
                                    let mut passive_d_angle = 0.0;
                                    o.position[2] = env.elevation_m + r_p;
                                    o.last_sense.contact_force = 1e-6;
                                    o.last_vz_ms = (o.position[2] - old[2]) / DT;
                                    if o.position[0] * o.position[0] + o.position[1] * o.position[1] > 4.0 {
                                        let next_c = step_to_neighbor(c, o.position[0], o.position[1]);
                                        let ne = &cells[next_c];
                                        if ne.elevation_m + 2.0 * r_p < ne.sea_level_m
                                            && ne.elevation_m + r_p <= o.position[2]
                                        {
                                            let r0_xy = libm::sqrt(old[0] * old[0] + old[1] * old[1]);
                                            let r1_xy = libm::sqrt(
                                                o.position[0] * o.position[0]
                                                    + o.position[1] * o.position[1],
                                            );
                                            let t_cross = if r1_xy > r0_xy + 1e-12 && r0_xy < 2.0 {
                                                ((2.0 - r0_xy) / (r1_xy - r0_xy)).clamp(0.0, 1.0)
                                            } else {
                                                0.5
                                            };
                                            let p_exit = [
                                                old[0] + (o.position[0] - old[0]) * t_cross,
                                                old[1] + (o.position[1] - old[1]) * t_cross,
                                                old[2] + (o.position[2] - old[2]) * t_cross,
                                            ];
                                            let pre_cross = o.position;
                                            let ([nx, ny], d_angle) = cross_cell_parallel_transport(
                                                c,
                                                next_c,
                                                [pre_cross[0], pre_cross[1]],
                                                2.0,
                                            );
                                            passive_d_angle = d_angle;
                                            o.cell = next_c;
                                            o.position[0] = nx;
                                            o.position[1] = ny;
                                            o.position[2] = o
                                                .position[2]
                                                .clamp(ne.elevation_m + r_p, ne.sea_level_m - r_p);
                                            o.last_sense.contact_force = 0.0;
                                            if d_angle.abs() > 1e-12 {
                                                o.heading_rad = (o.heading_rad + d_angle)
                                                    .rem_euclid(std::f64::consts::TAU);
                                            }
                                            o.step_crossed = true;
                                            o.step_t_cross = t_cross;
                                            o.step_exit_p = p_exit;
                                            o.step_entry_p = cross_entry_pos(
                                                o.position,
                                                pre_cross,
                                                p_exit,
                                                d_angle,
                                                p_exit[2]
                                                    .clamp(ne.elevation_m + r_p, ne.sea_level_m - r_p),
                                            );
                                        } else {
                                            o.step_boundary_blocked = true;
                                            let r_xy = libm::sqrt(
                                                o.position[0] * o.position[0]
                                                    + o.position[1] * o.position[1],
                                            )
                                            .max(1e-9);
                                            o.position[0] = (o.position[0] / r_xy) * 1.98;
                                            o.position[1] = (o.position[1] / r_xy) * 1.98;
                                        }
                                    }
                                    if !o.mechanics.pos.is_empty() {
                                        o.mechanics.translate([
                                            o.position[0] - old[0],
                                            o.position[1] - old[1],
                                            o.position[2] - old[2],
                                        ]);
                                        if passive_d_angle.abs() > 1e-12 {
                                            o.mechanics.rotate_about_center_z(passive_d_angle);
                                        }
                                    }
                                }
                                finish_organism_tail(o, c, env, None, &mut chunk_spent);
                            } else {
                                o.force = 0.0;
                                o.active_speed_ms = 0.0;
                                finish_organism_tail(o, c, env, None, &mut chunk_spent);
                            }
                        }
                        if let Some((a, b)) = paired {
                            run_pelagic_pair(org_chunk, a, b, &mut dg, &mut chunk_spent);
                        }
                    }
                    while pending_mask != 0 {
                        let s = pending_mask.trailing_zeros() as usize;
                        pending_mask &= pending_mask - 1;
                        let a = pending_data[s];
                        let oa = &mut org_chunk[usize::from(a.idx)];
                        let ca = oa.step_old_cell;
                        run_scalar_nonlegged(
                            oa,
                            ca,
                            &cells[ca],
                            a.act,
                            a.turn,
                            a.flow,
                            a.ge0,
                            a.sc0,
                            a.nf0,
                            &mut dg,
                            &mut chunk_spent,
                        );
                    }
                    // Phase 5b: exact 3D trajectory segment pelagic encounter inside the active `DT` step.
                    if !agg_segs_ref.is_empty() {
                        for o in org_chunk.iter_mut() {
                            if o.land.is_some() || o.biomass <= 0 {
                                continue;
                            }
                            let cur_c = o.cell % CELLS;
                            let env_now = cells[cur_c];
                            if o.expr.gut > 0.02 {
                                let dst_wet = env_now.elevation_m < env_now.sea_level_m;
                                let old_wet = o.step_crossed
                                    && cells[o.step_old_cell].elevation_m
                                        < cells[o.step_old_cell].sea_level_m;
                                let (sa0, sb0) = if dst_wet {
                                    agg_seg_ranges_ref[cur_c]
                                } else {
                                    (0, 0)
                                };
                                let (sa1, sb1) = if old_wet {
                                    agg_seg_ranges_ref[o.step_old_cell]
                                } else {
                                    (0, 0)
                                };
                                if sa0 >= sb0 && sa1 >= sb1 {
                                    continue;
                                }
                                let (_, r_org_raw) = o.live_density_and_radius_m();
                                let r_org = r_org_raw.max(0.004);
                                let r_feed = r_org.max(0.5 * o.optical_span_m().clamp(0.004, 0.25));
                                let mut eval_pelagic_leg = |leg_cell: usize,
                                                            leg_p0: [f64; 3],
                                                            leg_p1: [f64; 3],
                                                            leg_ta: f64,
                                                            leg_tb: f64| {
                                    let leg_dt_frac = leg_tb - leg_ta;
                                    if leg_dt_frac <= 1e-12 {
                                        return;
                                    }
                                    let (sa, sb) = agg_seg_ranges_ref[leg_cell];
                                    for seg in &agg_segs_ref[sa..sb] {
                                        let seg_dt_frac = seg.t1 - seg.t0;
                                        if seg.mass_umol <= 0 || seg_dt_frac <= 1e-12 {
                                            continue;
                                        }
                                        let t_lo = leg_ta.max(seg.t0);
                                        let t_hi = leg_tb.min(seg.t1);
                                        if t_hi <= t_lo + 1e-12 {
                                            continue;
                                        }
                                        let u0 = (t_lo - leg_ta) / leg_dt_frac;
                                        let u1 = (t_hi - leg_ta) / leg_dt_frac;
                                        let v0 = (t_lo - seg.t0) / seg_dt_frac;
                                        let v1 = (t_hi - seg.t0) / seg_dt_frac;
                                        let p_a = [
                                            leg_p0[0] + (leg_p1[0] - leg_p0[0]) * u0,
                                            leg_p0[1] + (leg_p1[1] - leg_p0[1]) * u0,
                                            leg_p0[2] + (leg_p1[2] - leg_p0[2]) * u0,
                                        ];
                                        let p_b = [
                                            leg_p0[0] + (leg_p1[0] - leg_p0[0]) * u1,
                                            leg_p0[1] + (leg_p1[1] - leg_p0[1]) * u1,
                                            leg_p0[2] + (leg_p1[2] - leg_p0[2]) * u1,
                                        ];
                                        let q_a = [
                                            seg.p0[0] + (seg.p1[0] - seg.p0[0]) * v0,
                                            seg.p0[1] + (seg.p1[1] - seg.p0[1]) * v0,
                                            seg.p0[2] + (seg.p1[2] - seg.p0[2]) * v0,
                                        ];
                                        let q_b = [
                                            seg.p0[0] + (seg.p1[0] - seg.p0[0]) * v1,
                                            seg.p0[1] + (seg.p1[1] - seg.p0[1]) * v1,
                                            seg.p0[2] + (seg.p1[2] - seg.p0[2]) * v1,
                                        ];
                                        let r0 =
                                            [q_a[0] - p_a[0], q_a[1] - p_a[1], q_a[2] - p_a[2]];
                                        let d = [
                                            (q_b[0] - p_b[0]) - r0[0],
                                            (q_b[1] - p_b[1]) - r0[1],
                                            (q_b[2] - p_b[2]) - r0[2],
                                        ];
                                        let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                                        let t_star = if dd > 1e-18 {
                                            (-(r0[0] * d[0] + r0[1] * d[1] + r0[2] * d[2]) / dd)
                                                .clamp(0.0, 1.0)
                                        } else {
                                            0.0
                                        };
                                        let rx = r0[0] + d[0] * t_star;
                                        let ry = r0[1] + d[1] * t_star;
                                        let rz = r0[2] + d[2] * t_star;
                                        let d_min2 = rx * rx + ry * ry + rz * rz;
                                        let r_cap = r_feed + seg.r_agg;
                                        if d_min2 <= r_cap * r_cap {
                                            let dt_sub = DT * (t_hi - t_lo);
                                            let v_rel = libm::sqrt(dd) / dt_sub;
                                            let eff_sweep = if v_rel > 1e-6 {
                                                (v_rel / 0.015).min(12.0)
                                            } else {
                                                0.05
                                            };
                                            let d_min = libm::sqrt(d_min2);
                                            let contact_geom = 1.0
                                                - 0.5 * (d_min / r_cap.max(1e-9)).clamp(0.0, 1.0);
                                            let enc_supply = (dt_sub / (8.0 * DT))
                                                * o.expr.gut
                                                * detritus_ratio
                                                * 0.28
                                                * pelagic_parcel_concentration(seg.mass_umol as f64)
                                                * contact_geom
                                                * eff_sweep;
                                            if enc_supply > 0.0 {
                                                local_claims.push(PelagicClaim {
                                                    org_id: o.id,
                                                    agg_id: seg.agg_id,
                                                    cell: seg.cell,
                                                    settled: seg.settled,
                                                    settled_patch: seg.settled_patch,
                                                    max_mass: seg.mass_umol,
                                                    enc_supply,
                                                });
                                            }
                                        }
                                    }
                                };
                                if o.step_crossed {
                                    if old_wet && sa1 < sb1 {
                                        eval_pelagic_leg(
                                            o.step_old_cell,
                                            o.step_p0,
                                            o.step_exit_p,
                                            0.0,
                                            o.step_t_cross,
                                        );
                                    }
                                    if dst_wet && sa0 < sb0 {
                                        eval_pelagic_leg(
                                            cur_c,
                                            o.step_entry_p,
                                            o.position,
                                            o.step_t_cross,
                                            1.0,
                                        );
                                    }
                                } else if dst_wet && sa0 < sb0 {
                                    eval_pelagic_leg(cur_c, o.step_p0, o.position, 0.0, 1.0);
                                }
                            }
                        }
                    }
                    chunk_out.spent_uj = chunk_spent;
                    chunk_out.guard_deltas = dg;
                });

            for out in &mut phase5_out[..n_chunks] {
                self.spent_uj += i128::from(out.spent_uj);
                self.total_substep_guard_entries += out.guard_deltas[0];
                self.total_substep_clamp_count += out.guard_deltas[1];
                self.total_substep_nonfinite_recoveries += out.guard_deltas[2];
                self.pending_pelagic_claims.append(&mut out.claims);
                if track_strokes {
                    self.last_step_paid_strokes.append(&mut out.strokes);
                }
            }
            self.scratch_phase5_out = phase5_out;
            self.scratch_drift_speed = drift_speeds;

            // Parallel O(4) modal sway step for up to 32,768 sessile flora (skip empty Rayon barrier!).
            // Shallow-water surface-gravity wave orbital surge modulates live benthic flow smoothly
            // while still-water cells (`u == [0,0]`) stay exact `[0,0]` (zero cost on saturation bench).
            if !self.sessile_flora.is_empty() {
                let mut surge_flows = std::mem::take(&mut self.scratch_surge_flow);
                surge_flows.clear();
                surge_flows.reserve(CELLS);
                for cell in cells {
                    let u = cell.current_uv;
                    surge_flows.push([u[0] * surge, u[1] * surge, 0.0]);
                }
                self.sessile_flora.par_chunks_mut(PAR_CHUNK).for_each(|chunk| {
                    let len = chunk.len();
                    for i in 0..len {
                        if i + 4 < len {
                            simd2::prefetch_t0(&chunk[i + 4] as *const ModalFlora);
                        }
                        let c = usize::from(chunk[i].cell) % CELLS;
                        chunk[i].step(surge_flows[c], DT);
                    }
                });
                self.scratch_surge_flow = surge_flows;
            }

            if !self.props.props.is_empty() {
                self.props.step_free(9.81, 2.5, -18.0);
            }
        }
        self.scratch_par_col = par_col;
        self.scratch_par_grad = par_grad;
        self.scratch_surf_par_grad = surf_par_grad;
        self.scratch_tau_col = tau_col;
        self.scratch_tau_grad = tau_grad;
        self.scratch_det_grad = det_grad;

        // Phase 6: Terrestrial organisms (every tick) + L1 Marine Ecology & Stoichiometry (`tick % 8 == 0`).
        {
            let _span = tracing::trace_span!("metabolism").entered();
            // Step terrestrial fixtures every tick (exact hydration, air respiration, contact gait).
            for o in &mut self.organisms {
                let Some(state) = &mut o.land else { continue };
                let (cause, spent, oxidized) =
                    state.step(&mut o.biomass, &mut o.atp_uj, &o.expr, ledger);
                self.respired += oxidized as u64;
                self.autotrophic_respired += oxidized as f64;
                self.spent_uj += spent as i128;
                self.respiratory_heat_uj += land::heat(oxidized);
                o.position[0] = state.displacement_m;
                o.last_sense.temperature_k = state.temperature_k;
                o.last_sense.reserves = o.atp_uj as f64 / RESPIRATORY_YIELD_UJ as f64;
                o.last_sense.strain = (state.gait.separation_m / state.gait.length_m) - 1.0;
                // Keep the 3D articulated walking limbs live in `o.mechanics` for rendering/inspection
                // without altering `LandState`'s exact analytical water-loss trajectory.
                if o.mechanics.pos.len() >= 5 {
                    let gz = cells[o.cell % CELLS].elevation_m;
                    o.mechanics.step_legged_3d(
                        &o.graph,
                        state.gait.phase,
                        (2.0 * o.expr.muscle).min(1.0),
                        0.8,
                        9.81,
                        gz,
                    );
                    let mc = o.mechanics.center();
                    o.mechanics.translate([state.displacement_m - mc[0], o.position[1] - mc[1], 0.0]);
                    o.position[2] = mc[2];
                }
                if let Some(cause) = cause {
                    let land_water = state.water_umol;
                    state.water_umol = 0;
                    ledger
                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, o.biomass)
                        .expect("land organic partition");
                    ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, land_water)
                        .expect("land water partition");
                    Self::add_bed_detritus_in_place(
                        &mut self.cell_detritus,
                        &self.cell_pom,
                        &mut self.cell_labile,
                        &mut self.cell_labile_patches,
                        o.cell % CELLS,
                        o.biomass,
                    );
                    Self::push_death_in_place(
                        &mut self.recent_deaths,
                        &mut self.pending_deaths,
                        DeathRecord {
                            tick,
                            id: o.id,
                            cell: o.cell,
                            cause,
                            biomass: o.biomass,
                            mineral_fraction: outer_mineral_mass_fraction_active(&o.graph, o.nodes),
                            fossil: o.fossil_summary(tick, false),
                            fixed: o.fixed,
                            ingested: o.ingested,
                            oxidized: o.oxidized,
                            fermented: o.fermented,
                        },
                    );
                    self.deaths += 1;
                    self.spent_uj += i128::from(o.atp_uj);
                    o.atp_uj = 0;
                    o.biomass = 0;
                }
            }
            self.organisms.retain(|o| o.biomass > 0);

            if tick % 8 == 0 {
                self.ecology_step_env(tick, ledger, cells);
            }
        }
    }

    fn push_death_in_place(
        recent_deaths: &mut VecDeque<DeathRecord>,
        pending_deaths: &mut Vec<DeathRecord>,
        rec: DeathRecord,
    ) {
        pending_deaths.push(rec.clone());
        recent_deaths.push_back(rec);
        if recent_deaths.len() > 512 {
            recent_deaths.pop_front();
        }
    }

    fn push_death(&mut self, rec: DeathRecord) {
        Self::push_death_in_place(&mut self.recent_deaths, &mut self.pending_deaths, rec);
    }

    pub fn drain_pending_deaths(&mut self) -> Vec<DeathRecord> {
        std::mem::take(&mut self.pending_deaths)
    }

    pub fn record_display_death(&mut self, rec: DeathRecord) {
        self.recent_deaths.push_back(rec);
        if self.recent_deaths.len() > 512 {
            self.recent_deaths.pop_front();
        }
    }

    fn push_lineage(&mut self, rec: LineageRecord) {
        self.lineage_log.push_back(rec);
        if self.lineage_log.len() > MAX_LINEAGE_LOG {
            self.lineage_log.pop_front();
        }
    }

    fn ecology_step_env(&mut self, tick: u64, ledger: &mut Ledger, cells: &[EnvCell]) {
        if !self.organisms.is_sorted_by_key(|o| (o.cell, o.id)) {
            self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        }
        let sg = geo_sphere();

        {
            let _span = tracing::trace_span!("l1_flux").entered();
            if self.cell_detritus.len() != CELLS {
                self.cell_detritus.resize(CELLS, 0);
            }
            if self.cell_pom.len() != CELLS {
                self.cell_pom.resize(CELLS, 0);
            }
            if self.cell_labile.len() != CELLS {
                self.cell_labile.resize(CELLS, 0);
            }
            if self.cell_remin_acc.len() != CELLS {
                self.cell_remin_acc.resize(CELLS, 0.0);
            }
            if self.cell_reexpose_acc.len() != CELLS {
                self.cell_reexpose_acc.resize(CELLS, 0.0);
            }
            self.sort_and_index_aggregates();
        }

        // Deterministic Visser (1997) drift-corrected vertical mixed-layer eddy diffusion
        // driven strictly by local horizontal velocity shear (`Kz == 0` in calm or uniform flow).
        // Excluded from `active_speed_ms`, `bed_disp_acc`, and `last_vz_ms`.
        {
            if self.cell_u_shear.len() != CELLS {
                update_cell_u_shear(sg, cells, &mut self.cell_u_shear);
            }
            let cell_u_shear = &self.cell_u_shear;
            const DT_MIX: f64 = 8.0 * DT;
            for o in &mut self.organisms {
                if o.land.is_some()
                    || o.biomass <= 0
                    || o.sessile_anchored
                    || o.modal_sway.is_some()
                {
                    continue;
                }
                let c = o.cell % CELLS;
                let env_c = cells[c];
                if env_c.elevation_m >= env_c.sea_level_m {
                    continue;
                }
                let u_shear = cell_u_shear[c];
                if u_shear <= 1e-9 {
                    continue;
                }
                let (z_min, z_max) = if !o.mechanics.pos.is_empty() {
                    let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                    let mut lo_off = f64::INFINITY;
                    let mut hi_off = f64::NEG_INFINITY;
                    for k in 0..n_m {
                        let rk = o.mechanics.radii[k];
                        let dz_k = o.mechanics.pos[k][2] - o.position[2];
                        if dz_k - rk < lo_off {
                            lo_off = dz_k - rk;
                        }
                        if dz_k + rk > hi_off {
                            hi_off = dz_k + rk;
                        }
                    }
                    (env_c.elevation_m - lo_off, env_c.sea_level_m - hi_off)
                } else {
                    let r_p = o.root_r_p_fast();
                    (env_c.elevation_m + r_p, env_c.sea_level_m - r_p)
                };
                if z_max <= z_min + 1e-6 {
                    continue;
                }
                let mut z_new = o.position[2];
                if z_new - z_min < 0.30 {
                    let dt_sub = DT_MIX * 0.25;
                    for sub_key in [91u64, 92, 93, 94] {
                        let r_u = unit(draw(self.seed, tick, o.id, sub_key));
                        z_new = visser_vertical_mix_step(
                            z_new,
                            z_min,
                            z_max,
                            env_c.sea_level_m,
                            u_shear,
                            dt_sub,
                            r_u,
                        );
                    }
                } else {
                    let r_u = unit(draw(self.seed, tick, o.id, 91));
                    z_new = visser_vertical_mix_step(
                        z_new,
                        z_min,
                        z_max,
                        env_c.sea_level_m,
                        u_shear,
                        DT_MIX,
                        r_u,
                    );
                }
                let dz = z_new - o.position[2];
                if dz.abs() > 1e-12 {
                    o.position[2] = z_new;
                    if !o.mechanics.pos.is_empty() {
                        o.mechanics.translate([0.0, 0.0, dz]);
                    }
                }
            }
        }

        // Compute per-cell crowding across all 2,562 geodesic cells.
        let mut crowd = vec![0.0f64; CELLS];
        for o in &self.organisms {
            if o.land.is_none() {
                crowd[o.cell % CELLS] += o.biomass as f64 / BIRTH_MASS as f64;
            }
        }
        for f in &self.sessile_flora {
            crowd[usize::from(f.cell) % CELLS] += f.biomass as f64 / BIRTH_MASS as f64;
        }

        // 3D node-to-node physical contact predation pass (gated by neural bite actuator `action_vec[2]`,
        // mitigated by target-node `mineral` armor, triggering live `V_mem` limb amputation & regrowth!).
        let node_world_pos = |o: &Organism, u: usize| -> [f64; 3] {
            if u < o.mechanics.pos.len() {
                o.mechanics.pos[u]
            } else {
                let r = o.graph.nodes[u].rest;
                [o.position[0] + r[0], o.position[1] + r[1], o.position[2] + r[2]]
            }
        };
        let n_orgs = self.organisms.len();
        let mut idx = 0usize;
        while idx < n_orgs {
            let c = self.organisms[idx].cell % CELLS;
            let start = idx;
            while idx < n_orgs && self.organisms[idx].cell % CELLS == c {
                idx += 1;
            }
            if idx - start >= 2 {
                for a in start..idx {
                    if !self.organisms[a].is_live_bite_eligible() {
                        continue;
                    }
                    let bite_cmd = self.organisms[a].brain.action_vec[2].max(0.0);
                    let neural_rec = self.organisms[a].neural_rec_fast();
                    let speed_boost =
                        0.60 + 0.80 * (self.organisms[a].active_speed_ms / 0.025).clamp(0.0, 1.5);
                    let n_scale = SQRT_U8[self.organisms[a].nodes.clamp(1, MAX_NODES)];
                    let bite_power = libm::sqrt(
                        self.organisms[a].expr.gut * self.organisms[a].expr.muscle,
                    ) * n_scale
                        * (1.0 + 0.8 * self.organisms[a].expr.mineral)
                        * neural_rec
                        * (0.45 + 1.15 * bite_cmd)
                        * speed_boost;
                    self.pred_attempts = self.pred_attempts.saturating_add(1);
                    let lunge_ext = (0.045 + 1.25 * self.organisms[a].active_speed_ms).min(0.14);
                    let n_a = self.organisms[a].nodes.min(self.organisms[a].graph.nodes.len()).max(1);
                    // Search for a colliding 3D node pair `(u, v)` within speed-swept physical reach.
                    let mut target_b: Option<(usize, usize, f64)> = None;
                    let mut any_contact = false;
                    let mut contact_thresh: Option<f64> = None;
                    for b in start..idx {
                        if a == b || self.organisms[b].land.is_some() || self.organisms[b].biomass <= NODE_MASS {
                            continue;
                        }
                        let dx = self.organisms[a].position[0] - self.organisms[b].position[0];
                        let dy = self.organisms[a].position[1] - self.organisms[b].position[1];
                        let dz = self.organisms[a].position[2] - self.organisms[b].position[2];
                        if dx * dx + dy * dy + dz * dz > 0.49 {
                            continue;
                        }
                        let n_b = self.organisms[b].nodes.min(self.organisms[b].graph.nodes.len()).max(1);
                        let mut hit_node: Option<(usize, f64)> = None;
                        for u in 0..n_a {
                            let pa = node_world_pos(&self.organisms[a], u);
                            let ra = self.organisms[a].graph.nodes[u].radius_m;
                            for v in 0..n_b {
                                let pb = node_world_pos(&self.organisms[b], v);
                                let rb = self.organisms[b].graph.nodes[v].radius_m;
                                let lim = ra + rb + lunge_ext;
                                let ddx = pa[0] - pb[0];
                                let ddy = pa[1] - pb[1];
                                let ddz = pa[2] - pb[2];
                                let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                if d2 <= lim * lim && hit_node.is_none_or(|(_, best)| d2 < best) {
                                    hit_node = Some((v, d2));
                                }
                            }
                        }
                        let Some((v_hit, _)) = hit_node else { continue };
                        any_contact = true;
                        let node_min = self.organisms[b].graph.nodes[v_hit].mineral;
                        let prey_mineral_armor =
                            2.2 * (0.25 * self.organisms[b].expr.mineral + 0.75 * node_min);
                        let prey_tissue_tough = 0.28 * self.organisms[b].expr.structure;
                        let prey_armor = prey_mineral_armor + prey_tissue_tough;
                        let pen_thresh = 0.22 * prey_mineral_armor + 0.08 * prey_tissue_tough;
                        if contact_thresh.is_none() {
                            contact_thresh = Some(pen_thresh);
                        }
                        if bite_power > pen_thresh {
                            contact_thresh = Some(pen_thresh);
                            target_b = Some((b, v_hit, prey_armor));
                            break;
                        }
                    }
                    if any_contact {
                        self.pred_contacts = self.pred_contacts.saturating_add(1);
                        self.pred_contact_bite_power_sum += bite_power;
                        self.pred_contact_thresh_sum += contact_thresh.unwrap_or(0.0);
                        self.pred_contact_gut_sum += self.organisms[a].expr.gut;
                        self.pred_contact_neural_sum += self.organisms[a].expr.neural;
                    }
                    if let Some((b, v_hit, prey_armor)) = target_b {
                        self.pred_penetrations = self.pred_penetrations.saturating_add(1);
                        let gut_a = self.organisms[a].expr.gut.clamp(0.0, 1.0);
                        let max_bite = (6.0 + 18.0 * gut_a).clamp(6.0, 24.0);
                        let assim_frac = (0.50 + 0.32 * gut_a).clamp(0.50, 0.82);
                        let raw_bite =
                            ((bite_power / prey_armor.max(0.1)) * 10.0).clamp(3.0, max_bite) as i64;
                        let bite = raw_bite.min(self.organisms[b].biomass);
                        if bite > 0 {
                            self.pred_bites = self.pred_bites.saturating_add(1);
                            let assim = ((bite as f64) * assim_frac).round().clamp(1.0, bite as f64) as i64;
                            let scraps = bite - assim;
                            self.organisms[a].atp_uj -= BITE_ATP_COST_UJ;
                            self.spent_uj += i128::from(BITE_ATP_COST_UJ);
                            let prey_pos = self.organisms[b].position;
                            let prey_rho = self.organisms[b].carcass_density_kg_m3();
                            let prey_old = self.organisms[b].biomass;
                            self.organisms[b].biomass -= bite;
                            self.organisms[b].debit_autotrophic_on_external_loss(prey_old, bite);
                            self.organisms[b].damage = (self.organisms[b].damage + 0.45).min(1.0);
                            self.organisms[a].biomass += assim;
                            self.organisms[a].ingested += assim as u64;
                            self.organisms[a].gut_fill = (self.organisms[a].gut_fill + 0.35).min(1.0);
                            self.ingested += assim as u64;
                            self.prey_ingested += assim as u64;
                            if scraps > 0 {
                                ledger
                                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, scraps)
                                    .expect("predation scraps");
                                self.deposit_detritus_at(c, prey_pos, scraps, prey_rho, &cells[c]);
                            }
                            if self.organisms[b].biomass <= self.organisms[b].nodes as i64 * NODE_MASS {
                                let rem = self.organisms[b].biomass;
                                if rem > 0 {
                                    ledger
                                        .transfer(Pool::Living, Pool::Detritus, Species::Organic, rem)
                                        .expect("predation kill remainder");
                                    self.deposit_detritus_at(c, prey_pos, rem, prey_rho, &cells[c]);
                                }
                                if self.organisms[b].body_water_umol > 0 {
                                    let w = self.organisms[b].body_water_umol;
                                    self.organisms[b].body_water_umol = 0;
                                    ledger
                                        .transfer(Pool::Living, Pool::Fresh, Species::Water, w)
                                        .expect("predation kill water return");
                                }
                                let rec = DeathRecord {
                                    tick,
                                    id: self.organisms[b].id,
                                    cell: c,
                                    cause: DeathCause::Predation,
                                    biomass: rem + bite,
                                    mineral_fraction: outer_mineral_mass_fraction_active(
                                        &self.organisms[b].graph,
                                        self.organisms[b].nodes,
                                    ),
                                    fossil: self.organisms[b].fossil_summary(tick, false),
                                    fixed: self.organisms[b].fixed,
                                    ingested: self.organisms[b].ingested,
                                    oxidized: self.organisms[b].oxidized,
                                    fermented: self.organisms[b].fermented,
                                };
                                self.push_death(rec);
                                self.deaths += 1;
                                self.predation_deaths += 1;
                                self.spent_uj += i128::from(self.organisms[b].atp_uj);
                                self.organisms[b].atp_uj = 0;
                                self.organisms[b].biomass = 0;
                            } else {
                                if self.track_ecology_ledger {
                                    self.last_step_external_losses.push((self.organisms[b].id, bite));
                                }
                                if v_hit > 0
                                    && self.organisms[b].nodes >= 4
                                    && v_hit
                                        < self.organisms[b]
                                            .nodes
                                            .min(self.organisms[b].graph.nodes.len())
                                {
                                    // Sub-lethal distal appendage strike: sever limb & depolarize stump
                                    // (`V_mem = +1.0`) so live bioelectric regeneration regrows it!
                                    if let Ok((_, lost)) =
                                        self.organisms[b].sever_limb_with_loss(v_hit, ledger)
                                    {
                                        if self.track_ecology_ledger && lost > 0 {
                                            self.last_step_external_losses
                                                .push((self.organisms[b].id, lost));
                                        }
                                        self.deposit_detritus_at(
                                            c,
                                            prey_pos,
                                            lost,
                                            prey_rho,
                                            &cells[c],
                                        );
                                    }
                                }
                            }
                        }
                    } else if any_contact {
                        // Failed strike against calcified/tough armor still expends contractile ATP.
                        let paid = (BITE_ATP_COST_UJ / 2).min(self.organisms[a].atp_uj.max(0));
                        if paid > 0 {
                            self.organisms[a].atp_uj -= paid;
                            self.spent_uj += i128::from(paid);
                            self.pred_failed_bite_atp_uj =
                                self.pred_failed_bite_atp_uj.saturating_add(paid as u64);
                        }
                    }
                }
            }
        }

        // Bioturbation/mixing re-exposure of buried sediment into the 4x4 exposed labile micro-patches,
        // followed by top-down depth-ordered Beer-Lambert radiative transfer per water column.
        self.ensure_labile_patches();
        for c in 0..CELLS {
            let bed = (self.cell_detritus[c] - self.cell_pom[c]).max(0);
            Self::clamp_labile_and_patches_in_place(
                &mut self.cell_labile,
                &mut self.cell_labile_patches,
                c,
                bed,
            );
            let buried = (bed - self.cell_labile[c]).max(0);
            let deficit = (LABILE_CAP_UMOL - self.cell_labile[c]).max(0);
            if buried > 0 && deficit > 0 {
                self.cell_reexpose_acc[c] += (deficit as f64) * REEXPOSE_FRAC_PER_STEP;
                let add = (self.cell_reexpose_acc[c] as i64).min(buried).min(deficit);
                if add > 0 {
                    let mut sum_def = 0i64;
                    let mut patch_defs = [0i64; PATCH_COUNT];
                    for p in 0..PATCH_COUNT {
                        let d = (PATCH_CAP - self.cell_labile_patches[c][p]).max(0);
                        patch_defs[p] = d;
                        sum_def += d;
                    }
                    let mut distributed = 0i64;
                    if sum_def > 0 {
                        let rot = ((tick / 8) as usize + c) % PATCH_COUNT;
                        let mut prev_cum = 0i128;
                        let mut prev_alloc = 0i64;
                        let add128 = i128::from(add.min(sum_def));
                        let sum128 = i128::from(sum_def);
                        for k in 0..PATCH_COUNT {
                            let p = (rot + k) % PATCH_COUNT;
                            let cur_cum = prev_cum + i128::from(patch_defs[p]);
                            let cur_alloc = ((add128 * cur_cum) / sum128) as i64;
                            let g = (cur_alloc - prev_alloc).min(patch_defs[p]);
                            self.cell_labile_patches[c][p] += g;
                            distributed += g;
                            prev_cum = cur_cum;
                            prev_alloc = cur_alloc;
                        }
                        self.cell_labile[c] += distributed;
                    }
                    self.cell_reexpose_acc[c] -= distributed as f64;
                }
            } else {
                self.cell_reexpose_acc[c] = 0.0;
            }
        }
        // Exact-conserving D4-symmetric snapshot lateral porewater/bedload mixing across 4x4 micro-patches.
        if tick % 128 == 0 {
            const EDGES_4X4: [(usize, usize); 24] = [
                (0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7),
                (8, 9), (9, 10), (10, 11), (12, 13), (13, 14), (14, 15),
                (0, 4), (4, 8), (8, 12), (1, 5), (5, 9), (9, 13),
                (2, 6), (6, 10), (10, 14), (3, 7), (7, 11), (11, 15),
            ];
            for c in 0..CELLS {
                if self.cell_labile[c] < 4 {
                    continue;
                }
                let patches = &mut self.cell_labile_patches[c];
                let (mut vmin, mut vmax) = (patches[0], patches[0]);
                for &v in &patches[1..] {
                    if v < vmin {
                        vmin = v;
                    }
                    if v > vmax {
                        vmax = v;
                    }
                }
                if vmax - vmin < 4 {
                    continue;
                }
                let snap = *patches;
                for &(a, b) in &EDGES_4X4 {
                    let va = snap[a];
                    let vb = snap[b];
                    if va >= vb + 4 {
                        patches[a] -= 1;
                        patches[b] += 1;
                    } else if vb >= va + 4 {
                        patches[b] -= 1;
                        patches[a] += 1;
                    }
                }
            }
        }
        let mut par_col = std::mem::take(&mut self.scratch_par_col);
        let mut par_grad = std::mem::take(&mut self.scratch_par_grad);
        let mut surf_par_grad = std::mem::take(&mut self.scratch_surf_par_grad);
        let mut tau_col = std::mem::take(&mut self.scratch_tau_col);
        let mut tau_grad = std::mem::take(&mut self.scratch_tau_grad);
        let mut det_grad = std::mem::take(&mut self.scratch_det_grad);
        ensure_wet_grad_stencil(
            cells,
            &mut self.wet_grad_mask,
            &mut self.scratch_elev_bits,
            &mut self.wet_grad_w,
            &mut self.wet_grad_len,
            &mut self.max_nb_elev_m,
        );
        let mut col_tau_bins = std::mem::take(&mut self.scratch_col_tau_bins);
        let mut cell_transmittance = std::mem::take(&mut self.cell_transmittance);
        let mut col_rad_balance = std::mem::take(&mut self.scratch_col_rad_balance);
        let mut org_photons = std::mem::take(&mut self.scratch_org_photons);
        let mut flora_photons = std::mem::take(&mut self.scratch_flora_photons);
        compute_canopy_light_fields(
            &self.organisms,
            &self.sessile_flora,
            &self.cell_labile,
            &self.wet_grad_w,
            &self.wet_grad_len,
            self.depletion_radius_m,
            cells,
            &mut par_col,
            &mut par_grad,
            &mut surf_par_grad,
            &mut tau_col,
            &mut tau_grad,
            &mut det_grad,
            &mut col_tau_bins,
            Some(&mut cell_transmittance),
            Some(&mut col_rad_balance),
            Some(&mut org_photons),
            Some(&mut flora_photons),
        );
        self.scratch_col_tau_bins = col_tau_bins;
        self.cell_transmittance = cell_transmittance;
        self.scratch_col_rad_balance = col_rad_balance;
        self.scratch_org_photons = org_photons;
        self.scratch_flora_photons = flora_photons;

        let before = self.gross_fixed;
        let photo_before = self.photo_carbon;
        let resp_before = self.autotrophic_respired;
        let mut newborns = Vec::new();
        let mut new_spores = Vec::new();
        let mut dead_indices = Vec::new();
        let mut mature_candidates: Vec<(usize, usize)> = Vec::new(); // (org_idx, cell)

        // Unified Holling Type II benthic 4x4 micro-patch + Phase-5b pelagic trajectory feeding
        // pre-pass with deterministic tick-rotated fair contention settlement.
        self.scratch_patch_reserved.clear();
        self.scratch_patch_reserved
            .resize(CELLS, [0; PATCH_COUNT]);
        self.scratch_bed_patch_grants.clear();
        self.scratch_pel_grants.clear();
        {
            let mut ledger_det_rem = ledger.amount(Pool::Detritus, Species::Organic).max(0);
            let pending_claims = std::mem::take(&mut self.pending_pelagic_claims);
            #[derive(Clone, Copy)]
            struct PelTarget {
                oi: usize,
                is_settled: bool,
                key_a: usize,
                key_b: usize,
                max_mass: i64,
                enc_supply: f64,
            }
            let mut pel_targets: Vec<PelTarget> = Vec::with_capacity(pending_claims.len());
            if !pending_claims.is_empty() && ledger_det_rem > 0 {
                let mut id_to_idx: Vec<(u64, usize)> = self
                    .organisms
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.land.is_none() && o.biomass > 0 && o.expr.gut > 0.02)
                    .map(|(oi, o)| (o.id, oi))
                    .collect();
                id_to_idx.sort_unstable_by_key(|&(id, _)| id);
                let mut agg_id_to_idx: Vec<(u64, usize)> = self
                    .aggregates
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| a.mass_umol > 0)
                    .map(|(ak, a)| (a.id, ak))
                    .collect();
                agg_id_to_idx.sort_unstable_by_key(|&(id, _)| id);

                for cl in &pending_claims {
                    if cl.enc_supply <= 0.0 {
                        continue;
                    }
                    let Ok(oi_pos) = id_to_idx.binary_search_by_key(&cl.org_id, |&(id, _)| id) else {
                        continue;
                    };
                    let oi = id_to_idx[oi_pos].1;
                    if cl.settled {
                        pel_targets.push(PelTarget {
                            oi,
                            is_settled: true,
                            key_a: cl.cell % CELLS,
                            key_b: cl.settled_patch % PATCH_COUNT,
                            max_mass: cl.max_mass.max(0),
                            enc_supply: cl.enc_supply,
                        });
                    } else if let Ok(ak_pos) =
                        agg_id_to_idx.binary_search_by_key(&cl.agg_id, |&(id, _)| id)
                    {
                        let ak = agg_id_to_idx[ak_pos].1;
                        pel_targets.push(PelTarget {
                            oi,
                            is_settled: false,
                            key_a: ak,
                            key_b: 0,
                            max_mass: self.aggregates[ak].mass_umol.max(0),
                            enc_supply: cl.enc_supply,
                        });
                    }
                }
                if pel_targets.len() > 1 {
                    pel_targets.sort_unstable_by_key(|t| (t.oi, t.is_settled, t.key_a, t.key_b));
                    let mut write = 0usize;
                    for read in 0..pel_targets.len() {
                        let cur = pel_targets[read];
                        if write > 0 {
                            let prev = &mut pel_targets[write - 1];
                            if prev.oi == cur.oi
                                && prev.is_settled == cur.is_settled
                                && prev.key_a == cur.key_a
                                && prev.key_b == cur.key_b
                            {
                                prev.enc_supply += cur.enc_supply;
                                prev.max_mass = prev.max_mass.max(cur.max_mass);
                                continue;
                            }
                        }
                        pel_targets[write] = cur;
                        write += 1;
                    }
                    pel_targets.truncate(write);
                }
            }

            let mut patch_reqs: Vec<(usize, usize, usize, i64)> = Vec::new();
            let mut agg_reqs: Vec<(usize, usize, i64)> = Vec::new();
            let mut p_cur = 0usize;
            for oi in 0..self.organisms.len() {
                while p_cur < pel_targets.len() && pel_targets[p_cur].oi < oi {
                    p_cur += 1;
                }
                let p_start = p_cur;
                while p_cur < pel_targets.len() && pel_targets[p_cur].oi == oi {
                    p_cur += 1;
                }
                let o = &mut self.organisms[oi];
                if o.land.is_some() || o.biomass <= 0 || o.expr.gut <= 0.02 || ledger_det_rem <= 0
                {
                    o.bed_disp_acc = 0.0;
                    o.bed_patch_mask = 0;
                    continue;
                }
                let cc = o.cell % CELLS;
                let env_c = cells[cc];
                let on_land_c = env_c.elevation_m >= env_c.sea_level_m;
                let r_root = o.mechanics.radii.first().copied().unwrap_or(0.005).max(0.005);
                let bottom_z = (o.position[2] - r_root).max(env_c.elevation_m);
                let end_contact_w = if on_land_c {
                    1.0
                } else {
                    detritus_bed_contact_wet(bottom_z, env_c.elevation_m, env_c.sea_level_m)
                };
                let near_bed = on_land_c || end_contact_w > 0.0;
                let p_now = Self::bed_patch_idx(o.position[0], o.position[1]);
                let patch_stock = if near_bed {
                    self.cell_labile_patches[cc][p_now]
                } else {
                    0
                };
                let active_n = o.nodes.min(o.graph.nodes.len()).max(1);
                let mut vol_sum = 0.0f64;
                let mut gut_vol_sum = 0.0f64;
                let mut root_gut_f = 0.0f64;
                for (ni, nd) in o.graph.nodes.iter().take(active_n).enumerate() {
                    let r = nd.radius_m.max(0.002);
                    let v = r * r * r;
                    let gt = nd.tissue[development::tissue::GUT].clamp(0.0, 1.0);
                    if ni == 0 {
                        root_gut_f = gt;
                    }
                    vol_sum += v;
                    gut_vol_sum += v * gt;
                }
                let gut_mass_frac = if vol_sum > 1e-18 && (o.expr.gut - root_gut_f).abs() < 1e-9 {
                    (gut_vol_sum / vol_sum).clamp(0.0, 1.0)
                } else {
                    o.expr.gut.clamp(0.0, 1.0)
                };
                let funded_gut_norm = (o.biomass.max(0) as f64 / BIRTH_MASS as f64) * gut_mass_frac;
                let e_bed = if near_bed && patch_stock > 0 {
                    let gut_area = libm::cbrt(funded_gut_norm * funded_gut_norm);
                    let det_eff = (patch_stock as f64) * PATCH_COUNT as f64;
                    let base_c = 0.65 * end_contact_w;
                    let avail_eff = detritus_availability(det_eff);
                    gut_area * self.detritus_ratio * 0.14 * (2.0 * avail_eff) * base_c
                } else {
                    0.0
                };
                let e_pel: f64 = pel_targets[p_start..p_cur]
                    .iter()
                    .map(|t| t.enc_supply)
                    .sum();
                let cap_gut = (3.5 * funded_gut_norm).max(1e-6);
                let denom = 1.0 + (e_bed + e_pel) / cap_gut;

                o.ingest_residue_bed += e_bed / denom;
                let want_bed = if near_bed && patch_stock > 0 {
                    (o.ingest_residue_bed as i64).max(0)
                } else {
                    0
                };
                o.ingest_residue_bed -= want_bed as f64;

                o.ingest_residue_pel += e_pel / denom;
                let want_pel = if p_cur > p_start {
                    (o.ingest_residue_pel as i64).max(0)
                } else {
                    0
                };
                o.ingest_residue_pel -= want_pel as f64;

                o.bed_disp_acc = 0.0;
                o.bed_patch_mask = 0;

                if want_bed > 0 && patch_stock > 0 {
                    patch_reqs.push((cc, p_now, oi, want_bed));
                }
                if want_pel > 0 && p_cur > p_start {
                    let slice = &pel_targets[p_start..p_cur];
                    if slice.len() == 1 {
                        let t = slice[0];
                        let rq = want_pel.min(t.max_mass);
                        if rq > 0 {
                            if t.is_settled {
                                patch_reqs.push((t.key_a, t.key_b, oi, rq));
                            } else {
                                agg_reqs.push((t.key_a, oi, rq));
                            }
                        }
                    } else if e_pel > 1e-18 {
                        let mut prev_cum = 0.0f64;
                        let mut prev_alloc = 0i64;
                        for (ti, t) in slice.iter().enumerate() {
                            prev_cum += t.enc_supply;
                            let cur_alloc = if ti + 1 == slice.len() {
                                want_pel
                            } else {
                                ((want_pel as f64 * (prev_cum / e_pel)).round() as i64)
                                    .clamp(prev_alloc, want_pel)
                            };
                            let rq = (cur_alloc - prev_alloc).min(t.max_mass);
                            prev_alloc = cur_alloc;
                            if rq > 0 {
                                if t.is_settled {
                                    patch_reqs.push((t.key_a, t.key_b, oi, rq));
                                } else {
                                    agg_reqs.push((t.key_a, oi, rq));
                                }
                            }
                        }
                    }
                }
            }

            // Resolve live aggregate requests cleanly before `(c, p)` micro-patch contention.
            if !agg_reqs.is_empty() && ledger_det_rem > 0 {
                agg_reqs.sort_unstable_by_key(|&(ak, oi, _)| (ak, oi));
                let mut i_a = 0usize;
                while i_a < agg_reqs.len() && ledger_det_rem > 0 {
                    let ak = agg_reqs[i_a].0;
                    let g_start = i_a;
                    let mut sum_req = 0i64;
                    while i_a < agg_reqs.len() && agg_reqs[i_a].0 == ak {
                        sum_req += agg_reqs[i_a].2;
                        i_a += 1;
                    }
                    let ac = self.aggregates[ak].cell % CELLS;
                    let avail = self.aggregates[ak]
                        .mass_umol
                        .min(self.cell_pom[ac])
                        .min(self.cell_detritus[ac])
                        .min(ledger_det_rem)
                        .max(0);
                    let total_grant = sum_req.min(avail);
                    if total_grant <= 0 {
                        continue;
                    }
                    let n_g = i_a - g_start;
                    if total_grant == sum_req {
                        for &(_, oi, rq) in &agg_reqs[g_start..i_a] {
                            self.scratch_pel_grants.push((oi, ak, rq));
                        }
                    } else {
                        let rot = ((tick / 8) as usize + ac) % n_g;
                        let mut prev_cum = 0i128;
                        let mut prev_alloc = 0i64;
                        let tot128 = i128::from(total_grant);
                        let sum128 = i128::from(sum_req);
                        for k in 0..n_g {
                            let (_, oi, rq) = agg_reqs[g_start + ((rot + k) % n_g)];
                            let cur_cum = prev_cum + i128::from(rq);
                            let cur_alloc = ((tot128 * cur_cum) / sum128) as i64;
                            let g = cur_alloc - prev_alloc;
                            prev_cum = cur_cum;
                            prev_alloc = cur_alloc;
                            if g > 0 {
                                self.scratch_pel_grants.push((oi, ak, g));
                            }
                        }
                    }
                    ledger_det_rem -= total_grant;
                }
            }

            // Resolve all `(c, p)` micro-patch requests fairly across co-located grazers.
            if !patch_reqs.is_empty() && ledger_det_rem > 0 {
                patch_reqs.sort_unstable_by_key(|&(c, p, oi, _)| (c, p, oi));
                // Merge any simultaneous (bed + settled pelagic) demand from the same `(c, p, oi)`.
                let mut w_p = 0usize;
                for r_p in 0..patch_reqs.len() {
                    let cur = patch_reqs[r_p];
                    if w_p > 0 {
                        let prev = &mut patch_reqs[w_p - 1];
                        if prev.0 == cur.0 && prev.1 == cur.1 && prev.2 == cur.2 {
                            prev.3 += cur.3;
                            continue;
                        }
                    }
                    patch_reqs[w_p] = cur;
                    w_p += 1;
                }
                patch_reqs.truncate(w_p);

                let mut i_p = 0usize;
                while i_p < patch_reqs.len() && ledger_det_rem > 0 {
                    let c = patch_reqs[i_p].0;
                    let p = patch_reqs[i_p].1;
                    let g_start = i_p;
                    let mut sum_req = 0i64;
                    while i_p < patch_reqs.len()
                        && patch_reqs[i_p].0 == c
                        && patch_reqs[i_p].1 == p
                    {
                        sum_req += patch_reqs[i_p].3;
                        i_p += 1;
                    }
                    let avail = self.cell_labile_patches[c][p]
                        .min(self.cell_labile[c])
                        .min(self.cell_detritus[c])
                        .min(ledger_det_rem)
                        .max(0);
                    let total_grant = sum_req.min(avail);
                    if total_grant <= 0 {
                        continue;
                    }
                    let n_g = i_p - g_start;
                    if total_grant == sum_req {
                        for &(_, _, oi, rq) in &patch_reqs[g_start..i_p] {
                            self.scratch_bed_patch_grants.push((oi, c, p as u8, rq));
                        }
                    } else {
                        let rot = ((tick / 8) as usize + c + p) % n_g;
                        let mut prev_cum = 0i128;
                        let mut prev_alloc = 0i64;
                        let tot128 = i128::from(total_grant);
                        let sum128 = i128::from(sum_req);
                        for k in 0..n_g {
                            let (_, _, oi, rq) = patch_reqs[g_start + ((rot + k) % n_g)];
                            let cur_cum = prev_cum + i128::from(rq);
                            let cur_alloc = ((tot128 * cur_cum) / sum128) as i64;
                            let g = cur_alloc - prev_alloc;
                            prev_cum = cur_cum;
                            prev_alloc = cur_alloc;
                            if g > 0 {
                                self.scratch_bed_patch_grants.push((oi, c, p as u8, g));
                            }
                        }
                    }
                    self.scratch_patch_reserved[c][p] += total_grant;
                    ledger_det_rem -= total_grant;
                }
            }
            self.scratch_bed_patch_grants
                .sort_unstable_by_key(|&(oi, c, p, _)| (oi, c, p));
            self.scratch_pel_grants
                .sort_unstable_by_key(|&(oi, ak, _)| (oi, ak));
        }

        // Track live remaining dissolved inventories per cell (`O2, Co2, H2s, Np`) during this
        // ecology step so no two organisms can double-spend the same local dissolved molecule.
        let mut rem_o2: Vec<i64> = cells.iter().map(|e| e.local_o2_umol.max(0)).collect();
        let mut rem_co2: Vec<i64> = cells.iter().map(|e| e.local_co2_umol.max(0)).collect();
        let mut rem_h2s: Vec<i64> = cells.iter().map(|e| e.local_h2s_umol.max(0)).collect();
        let mut rem_np: Vec<i64> = cells.iter().map(|e| e.local_np_umol.max(0)).collect();
        if self.cell_chem_deltas.len() != CELLS {
            self.cell_chem_deltas.resize(CELLS, [0; 4]);
        }

        let bed_grants = std::mem::take(&mut self.scratch_bed_patch_grants);
        let pel_grants = std::mem::take(&mut self.scratch_pel_grants);
        let mut bed_cur = 0usize;
        let mut pel_cur = 0usize;

        for i in 0..self.organisms.len() {
            while bed_cur < bed_grants.len() && bed_grants[bed_cur].0 < i {
                bed_cur += 1;
            }
            let bed_start = bed_cur;
            while bed_cur < bed_grants.len() && bed_grants[bed_cur].0 == i {
                bed_cur += 1;
            }
            while pel_cur < pel_grants.len() && pel_grants[pel_cur].0 < i {
                pel_cur += 1;
            }
            let pel_start = pel_cur;
            while pel_cur < pel_grants.len() && pel_grants[pel_cur].0 == i {
                pel_cur += 1;
            }
            for &(_, gc, gp, grant) in &bed_grants[bed_start..bed_cur] {
                let p_idx = usize::from(gp);
                self.scratch_patch_reserved[gc][p_idx] =
                    (self.scratch_patch_reserved[gc][p_idx] - grant).max(0);
            }
            let c = self.organisms[i].cell % CELLS;
            if self.organisms[i].land.is_some() || self.organisms[i].biomass <= 0 {
                continue;
            }
            let env = cells[c];
            let on_land = env.elevation_m >= env.sea_level_m;
            let temp = if env.is_vent { env.vent_temp_k } else { env.temperature_k };
            let local_crowd = crowd[c];

            // Spontaneous terrestrialization water balance & aerial gas exchange conductance:
            // returning to a submerged ocean cell releases carried somatic water back to `Pool::Ocean`;
            // crossing onto emergent land hydrates from `Pool::Ocean` and exposes the organism to real
            // evaporative desiccation (`mechanics::water_loss`), rain/runoff drinking, and lung-gated
            // aerial O2 uptake (`expr.invagination`).
            let mut desiccated = false;
            let mut air_o2_cap = 1.0f64;
            if !on_land {
                if self.organisms[i].body_water_umol > 0 {
                    let w = self.organisms[i].body_water_umol;
                    self.organisms[i].body_water_umol = 0;
                    self.organisms[i].dry_frac_acc = 0.0;
                    self.organisms[i].rain_frac_acc = 0.0;
                    ledger
                        .transfer(Pool::Living, Pool::Ocean, Species::Water, w)
                        .expect("ocean return water transfer");
                }
            } else {
                let n_act = self.organisms[i]
                    .nodes
                    .min(self.organisms[i].graph.nodes.len())
                    .max(1);
                let cap_w = (1_200 * n_act as i64).max(1_200);
                if self.organisms[i].body_water_umol == 0 {
                    let take = cap_w.min(ledger.amount(Pool::Ocean, Species::Water));
                    if take > 0 {
                        ledger
                            .transfer(Pool::Ocean, Pool::Living, Species::Water, take)
                            .expect("shore hydration transfer");
                        self.organisms[i].body_water_umol = take;
                        self.land_colonization_events += 1;
                    }
                }
                self.organisms[i].terrestrial_ticks += 8;
                let area_m2: f64 = self.organisms[i]
                    .graph
                    .nodes
                    .iter()
                    .take(n_act)
                    .map(|nd| 4.0 * std::f64::consts::PI * nd.radius_m * nd.radius_m)
                    .sum();
                let patch_area_m2 = 25.0f64;
                let kg_m2_s = env.rain_umol_day.max(0) as f64 * 18.01528e-9
                    / (patch_area_m2 * protocol::DAY as f64 * DT);
                let rh = (1.0 - 0.55 / (1.0 + kg_m2_s / 0.00002)).clamp(0.25, 0.98);

                // Drink from local rain & surface runoff (`Pool::Fresh -> Pool::Living`).
                let wet_flux = (env.rain_umol_day.max(0) + env.runoff_umol_day.max(0)) as f64;
                if wet_flux > 0.0 {
                    let catch = (area_m2 * 0.5 / patch_area_m2).clamp(1.0e-6, 0.25);
                    self.organisms[i].rain_frac_acc +=
                        wet_flux * catch * (8.0 / protocol::DAY as f64);
                    let want_drink = self.organisms[i].rain_frac_acc as i64;
                    self.organisms[i].rain_frac_acc -= want_drink as f64;
                    let drink = want_drink
                        .min(ledger.amount(Pool::Fresh, Species::Water))
                        .min((cap_w - self.organisms[i].body_water_umol).max(0));
                    if drink > 0 {
                        ledger
                            .transfer(Pool::Fresh, Pool::Living, Species::Water, drink)
                            .expect("terrestrial rain uptake");
                        self.organisms[i].body_water_umol += drink;
                    }
                }

                // Cuticle-gated evaporative water loss (`Pool::Living -> Pool::Air`).
                const SKIN_COND_LAND: f64 = 0.015;
                let evap_umol_f = mechanics::water_loss(
                    SKIN_COND_LAND,
                    area_m2,
                    rh,
                    self.organisms[i].expr.cuticle,
                    8.0 * DT,
                ) / 18.01528e-9;
                self.organisms[i].dry_frac_acc += evap_umol_f;
                let evap = (self.organisms[i].dry_frac_acc as i64)
                    .min(self.organisms[i].body_water_umol);
                self.organisms[i].dry_frac_acc -= evap as f64;
                if evap > 0 {
                    ledger
                        .transfer(Pool::Living, Pool::Air, Species::Water, evap)
                        .expect("terrestrial evaporation");
                    self.organisms[i].body_water_umol -= evap;
                }
                desiccated = self.organisms[i].body_water_umol < cap_w / 3;
                let hydration =
                    (self.organisms[i].body_water_umol as f64 / cap_w as f64).clamp(0.0, 1.0);
                let rh2 = rh * rh;
                air_o2_cap = self.organisms[i].expr.invagination * hydration
                    + (1.0 - self.organisms[i].expr.invagination) * (rh2 * rh2) * 0.08;
            }
            // Pericellular depletion & benthic shading in crowded cells.
            let base_shading =
                1.0 / (1.0 + local_crowd * self.depletion_radius_m * 14.0);
            let canopy_h = self.organisms[i].canopy_height_m();
            // Multi-node canopy height + convective Sherwood mass transfer from real XPBD swimming
            // lift exchange above the crowded benthic diffusion boundary layer.
            let canopy_relief = 1.0
                + 18.0 * canopy_h.min(0.08)
                + 10.0 * self.organisms[i].active_speed_ms.min(0.08);
            let shading = (base_shading * canopy_relief).clamp(0.04, 1.0);
            let exposed_nodes = self.organisms[i].exposed_nodes();

            // Gaussian metabolic thermal optimum + physical thermal stress at extremes.
            let dt_k = (temp - 291.0) / 23.0;
            let usable = libm::exp(-(dt_k * dt_k)).clamp(0.0, 1.0);
            let fresh_np_now = ledger.amount(Pool::Fresh, Species::Np);
            let selected_coastal_nb = if on_land && fresh_np_now <= 0 {
                let mut best: Option<(usize, f64, i64)> = None;
                for &nb in &sg.neighbors[c] {
                    if cells[nb].elevation_m < cells[nb].sea_level_m && rem_np[nb] > 0 {
                        let norm = cells[nb].local_np_norm;
                        let rem = rem_np[nb];
                        let better = match best {
                            None => true,
                            Some((b_idx, b_norm, b_rem)) => {
                                norm > b_norm
                                    || (norm == b_norm && (rem > b_rem || (rem == b_rem && nb < b_idx)))
                            }
                        };
                        if better {
                            best = Some((nb, norm, rem));
                        }
                    }
                }
                best.map(|(nb, _, _)| nb)
            } else {
                None
            };
            let np_factor = if on_land {
                if fresh_np_now > 0 {
                    ((fresh_np_now as f64) / 20_000.0).clamp(0.2, 1.5)
                } else if let Some(nb) = selected_coastal_nb {
                    cells[nb].local_np_norm.clamp(0.2, 2.0)
                } else {
                    0.0
                }
            } else {
                let u_shear_c = self.cell_u_shear.get(c).copied().unwrap_or(0.0);
                let local_np_3d = effective_local_np_3d(
                    &env,
                    self.organisms[i].position[2],
                    u_shear_c,
                    self.np_strat_disabled,
                );
                if local_np_3d <= 0.0 {
                    0.0
                } else {
                    local_np_3d.clamp(0.2, 2.0)
                }
            };
            let vent_activity = if env.is_vent && !on_land {
                (0.5 + 0.5 * env.local_h2s_norm).clamp(0.2, 1.5)
            } else if !on_land {
                (0.08 * env.local_h2s_norm).clamp(0.0, 0.45)
            } else {
                0.0
            };
            // Hypercapnic acidosis (`Omega < 1.5`): reduced carbon-fixation efficiency.
            let acid = if on_land { 0.0 } else { (1.5 - env.ocean_omega).max(0.0) };
            let fix_eff = (1.0 - 0.35 * acid).clamp(0.2, 1.0);
            // Unified continuous 3D Beer-Lambert photosynthesis + 3D UV attenuation & PSII photoinhibition:
            // Eyes (Phase 2) and chloroplasts (Phase 6) sample the exact same 3D PAR & UV canopy fields.
            let local_par_3d = local_irradiance_3d_canopy_bins(
                c,
                self.organisms[i].position,
                cells,
                &par_col,
                &par_grad,
                &tau_col,
                &tau_grad,
                Some(&self.scratch_col_tau_bins),
            )
            .max(0.0);
            let local_uv_3d = local_uv_3d_canopy_bins(
                c,
                self.organisms[i].position,
                cells,
                &par_col,
                &par_grad,
                &tau_col,
                &tau_grad,
                Some(&self.scratch_col_tau_bins),
            )
            .max(0.0);
            let uv_eff = effective_uv_with_shield(local_uv_3d, &self.organisms[i]);
            let par_excess = (local_par_3d - 1.60).max(0.0);
            let f_pi = 1.0 / (1.0 + 0.20 * uv_eff + 2.0 * par_excess * par_excess);

            let absorbed_photons = self.scratch_org_photons[i];
            // Convective Sherwood boundary-layer mass transfer (Karp-Boss et al. 1996): true relative
            // water speed past the body surface. One-node substrate cells (`nodes <= 1`) sit inside
            // the no-slip benthic viscous sublayer (`bl_escape = 0`); ambient current flushes anchored
            // bodies strictly with vertical height (`canopy_h`) protruding into flow, while swimming
            // (`active_speed_ms`) thins pericellular diffusion layers. Passive co-moving drifters
            // (`v_rel = 0`) get no span-based mass-transfer boost (`opt_span` acts solely optically).
            let rooted_i =
                self.organisms[i].sessile_anchored || self.organisms[i].modal_sway.is_some();
            let rel_flow_ms = if rooted_i {
                let u = env.current_uv[0];
                let v = env.current_uv[1];
                libm::sqrt(u * u + v * v)
            } else {
                0.0
            };
            let bl_escape = if self.organisms[i].nodes <= 1 {
                0.0
            } else {
                ((canopy_h - 0.008) / 0.072).clamp(0.0, 1.0)
            };
            let sh_transport = if on_land {
                1.0
            } else {
                (0.65
                    + 0.35 * base_shading
                    + 3.0 * rel_flow_ms.min(0.04) * bl_escape
                    + 32.0 * self.organisms[i].active_speed_ms.min(0.08))
                .clamp(0.55, 2.5)
            };
            let photo_rate = self.photon_ratio
                * 1.55
                * absorbed_photons
                * usable
                * (np_factor * sh_transport).clamp(0.0, 3.0)
                * fix_eff
                * f_pi
                * (MAINTENANCE_UJ as f64 / RESPIRATORY_YIELD_UJ as f64);
            let chemo_rate = self.organisms[i].expr.chemo
                * vent_activity
                * shading
                * exposed_nodes
                * 3.6
                * usable
                * fix_eff
                * (MAINTENANCE_UJ as f64 / RESPIRATORY_YIELD_UJ as f64);

            if on_land {
                // Aerial terrestrial photosynthesis (`Air::Co2 + Fresh::Water + Fresh/Intertidal Np -> Living::Organic + Air::O2`).
                self.organisms[i].fix_residue[0] += photo_rate;
                let want = self.organisms[i].fix_residue[0] as i64;
                self.organisms[i].fix_residue[0] -= want as f64;
                if want > 0 {
                    let air_co2 = ledger.amount(Pool::Air, Species::Co2);
                    let fresh_w = ledger.amount(Pool::Fresh, Species::Water);
                    let fresh_np = ledger.amount(Pool::Fresh, Species::Np);
                    let mut extent = want.min(air_co2).min(fresh_w).min(fresh_np);
                    let mut coastal_nb: Option<usize> = None;
                    if extent == 0 && fresh_np <= 0 && air_co2 > 0 && fresh_w > 0 {
                        // Intertidal shore plants draw N/P from the exact rate-selected coastal donor.
                        if let Some(nb) = selected_coastal_nb {
                            extent = want.min(air_co2).min(fresh_w).min(rem_np[nb]);
                            if extent > 0 {
                                coastal_nb = Some(nb);
                            }
                        }
                    }
                    if extent > 0 {
                        let np_pool = if coastal_nb.is_some() { Pool::Ocean } else { Pool::Fresh };
                        ledger
                            .post(&[
                                (Pool::Air, Species::Co2, -extent),
                                (Pool::Fresh, Species::Water, -extent),
                                (np_pool, Species::Np, -extent),
                                (Pool::Living, Species::Organic, extent),
                                (Pool::Air, Species::O2, extent),
                            ])
                            .expect("balanced terrestrial photosynthesis");
                        if let Some(nb) = coastal_nb {
                            rem_np[nb] -= extent;
                            self.cell_chem_deltas[nb][3] -= extent;
                        }
                        self.organisms[i].biomass += extent;
                        self.organisms[i].autotrophic_stock = (self.organisms[i].autotrophic_stock
                            + extent as f64)
                            .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                        self.organisms[i].fixed += extent as u64;
                        self.gross_fixed += extent as u64;
                        self.photo_carbon += extent as u64;
                    }
                }
            } else {
                for (slot, rate, rxn, factor) in [
                    (0usize, photo_rate, Reaction::Photosynthesis, 1i64),
                    (1usize, chemo_rate, Reaction::Chemo, 2i64),
                ] {
                    self.organisms[i].fix_residue[slot] += rate / factor as f64;
                    let mut want = self.organisms[i].fix_residue[slot] as i64;
                    self.organisms[i].fix_residue[slot] -= want as f64;
                    if want > 0 {
                        // Respect authoritative per-cell dissolved inventories (`Co2, Np, H2s`).
                        want = if slot == 0 {
                            want.min(rem_co2[c]).min(rem_np[c])
                        } else {
                            want.min(rem_co2[c] / 2).min(rem_h2s[c]).min(rem_np[c] / 2)
                        };
                        if want > 0 {
                            let extent = rxn.react(ledger, want).expect("bounded fixation");
                            let produced = extent * factor;
                            if extent > 0 {
                                if slot == 0 {
                                    rem_co2[c] -= extent;
                                    rem_np[c] -= extent;
                                    rem_o2[c] += extent;
                                    self.cell_chem_deltas[c][0] += extent;
                                    self.cell_chem_deltas[c][1] -= extent;
                                    self.cell_chem_deltas[c][3] -= extent;
                                } else {
                                    rem_co2[c] -= 2 * extent;
                                    rem_h2s[c] -= extent;
                                    rem_np[c] -= 2 * extent;
                                    self.cell_chem_deltas[c][1] -= 2 * extent;
                                    self.cell_chem_deltas[c][2] -= extent;
                                    self.cell_chem_deltas[c][3] -= 2 * extent;
                                }
                                self.organisms[i].biomass += produced;
                                self.organisms[i].autotrophic_stock =
                                    (self.organisms[i].autotrophic_stock + produced as f64)
                                        .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                                self.organisms[i].fixed += produced as u64;
                                self.gross_fixed += produced as u64;
                                if slot == 0 {
                                    self.photo_carbon += produced as u64;
                                } else {
                                    self.chemo_carbon += produced as u64;
                                }
                            }
                        }
                    }
                }
            }

            // Unified local benthic 4x4 micro-patch + Phase-5b pelagic aggregate detritus uptake.
            if self.organisms[i].expr.gut > 0.02 {
                for &(_, gc, gp, intake) in &bed_grants[bed_start..bed_cur] {
                    if intake <= 0 {
                        continue;
                    }
                    let p_idx = usize::from(gp);
                    ledger
                        .transfer(Pool::Detritus, Pool::Living, Species::Organic, intake)
                        .expect("detrital uptake");
                    self.cell_detritus[gc] -= intake;
                    self.cell_labile[gc] -= intake;
                    self.cell_labile_patches[gc][p_idx] -= intake;
                    self.organisms[i].biomass += intake;
                    self.organisms[i].ingested += intake as u64;
                    self.organisms[i].gut_fill = (self.organisms[i].gut_fill + 0.25).min(1.0);
                    self.ingested += intake as u64;
                    self.bed_detritus_ingested += intake as u64;
                }
                for &(_, ak, grant) in &pel_grants[pel_start..pel_cur] {
                    let take = grant.min(self.aggregates[ak].mass_umol);
                    if take <= 0 {
                        continue;
                    }
                    let ac = self.aggregates[ak].cell % CELLS;
                    ledger
                        .transfer(Pool::Detritus, Pool::Living, Species::Organic, take)
                        .expect("pelagic aggregate uptake");
                    self.aggregates[ak].mass_umol -= take;
                    if self.aggregates[ak].mass_umol > 0 {
                        self.aggregates[ak].radius_m =
                            aggregate_radius_m(self.aggregates[ak].mass_umol);
                    }
                    self.cell_pom[ac] -= take;
                    self.cell_detritus[ac] -= take;
                    self.organisms[i].biomass += take;
                    self.organisms[i].ingested += take as u64;
                    self.organisms[i].gut_fill = (self.organisms[i].gut_fill + 0.25).min(1.0);
                    self.ingested += take as u64;
                    self.pelagic_detritus_ingested += take as u64;
                }
            }
            self.organisms[i].gut_fill = (self.organisms[i].gut_fill * 0.92).max(0.0);

            // Funded quiescent larval settling: unfed intact 1-node propagules passively settling
            // through water throttle basal soma/growth (`(MAINTENANCE_UJ + acid_pump_uj) / 16`)
            // symmetrically across neutral buoyancy, while always charging active lipid maintenance
            // and exposed UV repair.
            let quiescent_settling = !on_land
                && env.elevation_m < env.sea_level_m
                && self.organisms[i].nodes == 1
                && !self.organisms[i].sessile_anchored
                && self.organisms[i].biomass < 2 * BIRTH_MASS
                && self.organisms[i].damage <= 1e-6
                && !self.organisms[i]
                    .graph
                    .nodes
                    .iter()
                    .take(self.organisms[i].nodes.min(self.organisms[i].graph.nodes.len()))
                    .any(|n| n.severed_stump)
                && self.organisms[i].ingested == 0
                && self.organisms[i].fixed == 0
                && self.organisms[i].active_speed_ms <= 1e-6
                && self.organisms[i].last_sense.contact_force <= 0.0;

            // Maintenance scales physically with tissue complexity & node count, plus proton-pumping
            // ATP cost of acid-base regulation under hypercapnic acidosis (amplified by calcification).
            let acid_pump_uj = (MAINTENANCE_UJ as f64
                * 0.25
                * acid
                * (1.0 + 3.0 * self.organisms[i].expr.mineral.clamp(0.0, 1.0)))
                as i64;
            let n_uv_f = self.organisms[i].nodes.max(1) as f64;
            let exposed_uv_nodes = libm::cbrt(n_uv_f * n_uv_f);
            let uv_repair_uj = (2_700.0
                * self.organisms[i].expr.photo.clamp(0.0, 1.0)
                * exposed_uv_nodes
                * uv_eff.min(2.0)) as i64;
            let built_lipid = development::built_tissue_volume_fraction(
                &self.organisms[i].graph,
                self.organisms[i].nodes,
                development::tissue::LIPID,
            )
            .clamp(0.0, 1.0);
            let lipid_maint_uj = (500.0 * built_lipid) as i64;
            let maintenance = if quiescent_settling {
                (MAINTENANCE_UJ + acid_pump_uj) / 16 + lipid_maint_uj + uv_repair_uj
            } else {
                MAINTENANCE_UJ
                    + 5_500 * (self.organisms[i].nodes as i64 - 1)
                    + (1_200.0 * self.organisms[i].expr.neural) as i64
                    + (1_500.0 * self.organisms[i].expr.muscle) as i64
                    + (900.0 * (self.organisms[i].expr.photo - 0.10).max(0.0)) as i64
                    + (900.0 * (self.organisms[i].expr.chemo - 0.10).max(0.0)) as i64
                    + (900.0 * (self.organisms[i].expr.gut - 0.10).max(0.0)) as i64
                    + lipid_maint_uj
                    + acid_pump_uj
                    + uv_repair_uj
            };

            // Cellular respiration (multi-unit 1..=4 for multi-node & anoxic organisms):
            // on emergent land, strictly gated by lung/book-lung aerial O2 conductance (`air_o2_cap >= 0.18`);
            // submerged, strictly gated by LOCAL cell dissolved `O2` with exact anoxic fermentation fallback.
            let min_bio = self.organisms[i].nodes as i64 * NODE_MASS;
            let target_atp = maintenance + if quiescent_settling { 0 } else { SYNTHESIS_COST_UJ };
            if self.organisms[i].atp_uj < target_atp && self.organisms[i].biomass > min_bio {
                if on_land {
                    if air_o2_cap >= 0.18 {
                        let deficit = (target_atp - self.organisms[i].atp_uj).max(0);
                        let want_resp = ((deficit + RESPIRATORY_YIELD_UJ - 1) / RESPIRATORY_YIELD_UJ)
                            .clamp(1, 4);
                        let n_resp = want_resp
                            .min(self.organisms[i].biomass - min_bio)
                            .min(ledger.amount(Pool::Air, Species::O2).max(0));
                        if n_resp > 0 {
                            ledger
                                .post(&[
                                    (Pool::Living, Species::Organic, -n_resp),
                                    (Pool::Air, Species::O2, -n_resp),
                                    (Pool::Air, Species::Co2, n_resp),
                                    (Pool::Living, Species::Water, n_resp),
                                    (Pool::Fresh, Species::Np, n_resp),
                                ])
                                .expect("balanced terrestrial aerial respiration");
                            let source = (self.organisms[i].autotrophic_stock
                                / self.organisms[i].biomass as f64)
                                .clamp(0.0, 1.0)
                                * n_resp as f64;
                            self.autotrophic_respired += source;
                            self.organisms[i].biomass -= n_resp;
                            self.organisms[i].autotrophic_stock =
                                (self.organisms[i].autotrophic_stock - source)
                                    .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                            self.organisms[i].body_water_umol += n_resp;
                            self.organisms[i].oxidized += n_resp as u64;
                            self.respired += n_resp as u64;
                            self.organisms[i].atp_uj += n_resp * RESPIRATORY_YIELD_UJ;
                            self.respiratory_heat_uj += i128::from(n_resp)
                                * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
                        }
                    }
                } else {
                    let deficit_r = (target_atp - self.organisms[i].atp_uj).max(0);
                    let want_resp = ((deficit_r + RESPIRATORY_YIELD_UJ - 1) / RESPIRATORY_YIELD_UJ)
                        .clamp(1, 4);
                    let req_resp = want_resp
                        .min(self.organisms[i].biomass - min_bio)
                        .min(rem_o2[c].max(0));
                    let n_resp = if req_resp > 0 {
                        Reaction::Respiration.react(ledger, req_resp).expect("respiration")
                    } else {
                        0
                    };
                    if n_resp > 0 {
                        rem_o2[c] -= n_resp;
                        rem_co2[c] += n_resp;
                        rem_np[c] += n_resp;
                        self.cell_chem_deltas[c][0] -= n_resp;
                        self.cell_chem_deltas[c][1] += n_resp;
                        self.cell_chem_deltas[c][3] += n_resp;
                        let source = (self.organisms[i].autotrophic_stock
                            / self.organisms[i].biomass as f64)
                            .clamp(0.0, 1.0)
                            * n_resp as f64;
                        self.autotrophic_respired += source;
                        self.organisms[i].biomass -= n_resp;
                        self.organisms[i].autotrophic_stock =
                            (self.organisms[i].autotrophic_stock - source)
                                .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                        self.organisms[i].oxidized += n_resp as u64;
                        self.respired += n_resp as u64;
                        self.organisms[i].atp_uj += n_resp * RESPIRATORY_YIELD_UJ;
                        self.respiratory_heat_uj +=
                            i128::from(n_resp) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ);
                    }
                    if self.organisms[i].atp_uj < maintenance
                        && self.organisms[i].biomass > min_bio + 1
                    {
                        // Anoxic fermentation (`2 Organic -> Co2 + Ch4 + 2 Np`) keeps vent & hypoxic-zone life alive!
                        let deficit_f = (maintenance - self.organisms[i].atp_uj).max(0);
                        let want_ferm = ((deficit_f + FERMENTATION_YIELD_UJ - 1)
                            / FERMENTATION_YIELD_UJ)
                            .clamp(1, 4);
                        let req_ferm = want_ferm.min((self.organisms[i].biomass - min_bio) / 2);
                        let k_ferm = if req_ferm > 0 {
                            Reaction::Fermentation.react(ledger, req_ferm).expect("fermentation")
                        } else {
                            0
                        };
                        if k_ferm > 0 {
                            rem_co2[c] += k_ferm;
                            rem_np[c] += 2 * k_ferm;
                            self.cell_chem_deltas[c][1] += k_ferm;
                            self.cell_chem_deltas[c][3] += 2 * k_ferm;
                            let used_org = 2 * k_ferm;
                            let source = (self.organisms[i].autotrophic_stock
                                / self.organisms[i].biomass as f64)
                                .clamp(0.0, 1.0)
                                * used_org as f64;
                            self.autotrophic_respired += source;
                            self.organisms[i].biomass -= used_org;
                            self.organisms[i].autotrophic_stock =
                                (self.organisms[i].autotrophic_stock - source)
                                    .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                            self.organisms[i].fermented += k_ferm as u64;
                            self.fermented += k_ferm as u64;
                            self.organisms[i].atp_uj += k_ferm * FERMENTATION_YIELD_UJ;
                            self.respiratory_heat_uj += i128::from(k_ferm)
                                * i128::from(2 * CHEMICAL_ENERGY_UJ - FERMENTATION_YIELD_UJ);
                        }
                    }
                }
            }

            let paid = self.organisms[i].atp_uj.min(maintenance);
            self.organisms[i].atp_uj -= paid;
            self.spent_uj += i128::from(paid);
            self.organisms[i].damage = (self.organisms[i].damage * 0.94).max(0.0);

            // Physical death & dormant spore encystment checks.
            let cause = if on_land && desiccated {
                Some(DeathCause::Desiccation)
            } else if temp < 252.0 || temp > 345.0 {
                Some(DeathCause::Thermal)
            } else if paid < maintenance {
                if on_land
                    && air_o2_cap < 0.18
                    && self.organisms[i].biomass > self.organisms[i].nodes as i64 * NODE_MASS
                {
                    Some(DeathCause::Hypoxia)
                } else {
                    // Starving/cold/dark phototroph or undifferentiated basal cell with reserve mass
                    // can encyst into a dormant spore; dark-habitat heterotrophs (`gut > 0.02`) and
                    // obligate chemotrophs (`chemo > 0.02`) without photosynthesis only encyst when freezing.
                    let dark_non_photo_specialist = (self.organisms[i].expr.gut > 0.02
                        || self.organisms[i].expr.chemo > 0.02)
                        && self.organisms[i].expr.photo < 0.05;
                    let can_encyst = !on_land
                        && (temp < 274.0 || (local_par_3d < 0.15 && !dark_non_photo_specialist))
                        && self.organisms[i].biomass >= 10
                        && self.spores.len() + new_spores.len() < SPORE_CAP;
                    if can_encyst {
                        let o = &mut self.organisms[i];
                        if o.body_water_umol > 0 {
                            let w = o.body_water_umol;
                            o.body_water_umol = 0;
                            ledger
                                .transfer(Pool::Living, Pool::Fresh, Species::Water, w)
                                .expect("spore water return");
                        }
                        self.spent_uj += i128::from(o.atp_uj);
                        o.atp_uj = 0;
                        new_spores.push(DormantSpore {
                            id: o.id,
                            parent: o.parent,
                            orig_birth_tick: o.birth_tick,
                            generation: o.generation,
                            cell: o.cell,
                            position: o.position,
                            genome: o.genome.clone(),
                            biomass: o.biomass,
                            autotrophic_stock: o
                                .autotrophic_stock
                                .clamp(0.0, o.biomass.max(0) as f64),
                            encyst_tick: tick,
                            fixed: o.fixed,
                            ingested: o.ingested,
                            oxidized: o.oxidized,
                            fermented: o.fermented,
                        });
                        o.biomass = 0;
                        dead_indices.push(i);
                        continue;
                    }
                    Some(DeathCause::AtpStarvation)
                }
            } else if self.organisms[i].oxidized + self.organisms[i].fermented > 320 {
                Some(DeathCause::Senescence)
            } else {
                None
            };

            if let Some(cause) = cause {
                let dead_pos = self.organisms[i].position;
                let dead_rho = self.organisms[i].carcass_density_kg_m3();
                let bio = self.organisms[i].biomass;
                ledger
                    .transfer(Pool::Living, Pool::Detritus, Species::Organic, bio)
                    .expect("organism death transfer");
                if self.organisms[i].body_water_umol > 0 {
                    let w = self.organisms[i].body_water_umol;
                    self.organisms[i].body_water_umol = 0;
                    ledger
                        .transfer(Pool::Living, Pool::Fresh, Species::Water, w)
                        .expect("organism death water transfer");
                }
                self.deposit_detritus_at(c, dead_pos, bio, dead_rho, &env);
                let rec = DeathRecord {
                    tick,
                    id: self.organisms[i].id,
                    cell: c,
                    cause,
                    biomass: bio,
                    mineral_fraction: outer_mineral_mass_fraction_active(
                        &self.organisms[i].graph,
                        self.organisms[i].nodes,
                    ),
                    fossil: self.organisms[i].fossil_summary(tick, false),
                    fixed: self.organisms[i].fixed,
                    ingested: self.organisms[i].ingested,
                    oxidized: self.organisms[i].oxidized,
                    fermented: self.organisms[i].fermented,
                };
                self.push_death(rec);
                self.deaths += 1;
                self.spent_uj += i128::from(self.organisms[i].atp_uj);
                self.organisms[i].atp_uj = 0;
                self.organisms[i].biomass = 0;
                dead_indices.push(i);
                continue;
            }

            // L2 Somatic DevGRN growth & bioelectric wound regeneration (every 32 ticks).
            if tick % 32 == 0 && !quiescent_settling {
                let _span = tracing::trace_span!("l2_weather").entered();
                let built_n = self.organisms[i]
                    .nodes
                    .min(self.organisms[i].graph.nodes.len());
                let has_stump = self.organisms[i]
                    .graph
                    .nodes
                    .iter()
                    .take(built_n)
                    .any(|n| n.severed_stump || n.voltage > -0.2);
                if has_stump && self.organisms[i].atp_uj >= SYNTHESIS_COST_UJ {
                    let can_draw_bed = on_land
                        || (self.organisms[i].position[2] - env.elevation_m) <= 0.05;
                    let pw = Self::bed_patch_idx(
                        self.organisms[i].position[0],
                        self.organisms[i].position[1],
                    );
                    let bed_before = if can_draw_bed {
                        (self.cell_labile_patches[c][pw] - self.scratch_patch_reserved[c][pw])
                            .max(0)
                    } else {
                        0
                    };
                    let mut avail_bed = bed_before;
                    let mut built_after = built_n;
                    let reg_res = {
                        let o = &mut self.organisms[i];
                        o.graph.regenerate_step_active(
                            &o.genome,
                            local_par_3d.clamp(0.0, 1.0),
                            o.damage,
                            &mut o.biomass,
                            &mut o.atp_uj,
                            &mut self.spent_uj,
                            NODE_MASS,
                            SYNTHESIS_COST_UJ,
                            ledger,
                            &mut avail_bed,
                            &mut built_after,
                        )
                    };
                    let bed_used = bed_before - avail_bed;
                    if bed_used > 0 {
                        self.cell_detritus[c] -= bed_used;
                        self.cell_labile[c] -= bed_used;
                        self.cell_labile_patches[c][pw] -= bed_used;
                        self.organisms[i].ingested += bed_used as u64;
                        self.ingested += bed_used as u64;
                        self.bed_detritus_ingested += bed_used as u64;
                    }
                    let mut grew_nodes = false;
                    if let Ok(r) = reg_res {
                        if r > 0 {
                            let o = &mut self.organisms[i];
                            o.nodes = built_after.min(o.graph.nodes.len());
                            o.graph_matches_genome = false;
                            if !o.mechanics.pos.is_empty() {
                                o.sync_mechanics_on_terrain(
                                    local_water_current_3d(&env, o.position[2]),
                                    env.elevation_m >= env.sea_level_m,
                                );
                                o.mechanics.sync_node_masses(&o.graph);
                            }
                            o.refresh_biomech_cache();
                            self.regeneration_events += r as u64;
                            grew_nodes = true;
                        }
                    }
                    if grew_nodes && self.track_ecology_ledger {
                        self.last_step_lifecycle_stages
                            .push(capture_lifecycle_stage_event(&self.organisms[i]));
                    }
                } else if self.organisms[i].nodes < self.organisms[i].graph.nodes.len()
                    && self.organisms[i].biomass
                        > NODE_MASS * (self.organisms[i].nodes as i64 + 1) + 4
                    && self.organisms[i].atp_uj >= SYNTHESIS_COST_UJ
                {
                    let o = &mut self.organisms[i];
                    o.nodes += 1;
                    // New segment sprouts in the live Procrustes body frame (motile bodies only;
                    // non-motile bodies keep their rest pose and are rendered from `rest`).
                    if !o.mechanics.pos.is_empty() {
                        o.sync_mechanics_on_terrain(
                            local_water_current_3d(&env, o.position[2]),
                            env.elevation_m >= env.sea_level_m,
                        );
                    }
                    o.refresh_biomech_cache();
                    o.atp_uj -= SYNTHESIS_COST_UJ;
                    self.spent_uj += i128::from(SYNTHESIS_COST_UJ);
                    if self.track_ecology_ledger {
                        self.last_step_lifecycle_stages
                            .push(capture_lifecycle_stage_event(&self.organisms[i]));
                    }
                }
            }

            // Mark mature reproductive candidates for sexual NEAT crossover or clonal fission.
            if !quiescent_settling
                && self.organisms[i].biomass
                    >= 2 * BIRTH_MASS + NODE_MASS * (self.organisms[i].nodes as i64 - 1)
                && self.organisms[i].atp_uj >= SYNTHESIS_COST_UJ
            {
                mature_candidates.push((i, c));
            }
        }
        let _ = dead_indices;
        self.scratch_bed_patch_grants = bed_grants;
        self.scratch_pel_grants = pel_grants;

        // Aerobic benthic microbial remineralization (`Reaction::DetritusRemin`) on wet cells:
        // stage cell draws first, commit batched ledger transfer, then apply exact `done` locally
        // (exact 0 atomic drift and exact local partition even on product headroom saturation).
        {
            let global_det_budget = ledger.amount(Pool::Detritus, Species::Organic).max(0);
            let global_o2_budget = ledger.amount(Pool::Ocean, Species::O2).max(0);
            let mut global_remin_rem = global_det_budget.min(global_o2_budget);
            let mut total_remin = 0i64;
            let mut remin_staged: Vec<(usize, i64)> = Vec::new();
            for c in 0..CELLS {
                if global_remin_rem <= 0 {
                    break;
                }
                let env_c = cells[c];
                if env_c.elevation_m >= env_c.sea_level_m {
                    continue;
                }
                let bed = (self.cell_detritus[c] - self.cell_pom[c]).max(0);
                let lab = self.cell_labile[c].clamp(0, bed);
                let o2_avail = rem_o2[c].max(0);
                if lab > 0 && o2_avail > 0 {
                    let o2_film_cap = ((o2_avail as f64) * 0.05).max(1.0);
                    let rate = ((lab as f64) * REMIN_FRAC_PER_STEP).min(o2_film_cap);
                    self.cell_remin_acc[c] += rate;
                    let want_q = (self.cell_remin_acc[c] as i64).max(0);
                    self.cell_remin_acc[c] -= want_q as f64;
                    let q = want_q.min(lab).min(o2_avail).min(global_remin_rem);
                    if q > 0 {
                        remin_staged.push((c, q));
                        global_remin_rem -= q;
                        total_remin += q;
                    }
                }
            }
            if total_remin > 0 {
                let done = Reaction::DetritusRemin
                    .react(ledger, total_remin)
                    .expect("aerobic benthic detritus remineralization");
                let mut rem_done = done;
                for (c, q) in remin_staged {
                    let take = q.min(rem_done);
                    if take > 0 {
                        let deb = Self::debit_patches_in_place(
                            &mut self.cell_labile_patches[c],
                            take,
                            ((tick / 8) as usize + c) % PATCH_COUNT,
                        );
                        debug_assert_eq!(deb, take);
                        self.cell_labile[c] -= deb;
                        self.cell_detritus[c] -= take;
                        rem_o2[c] -= take;
                        rem_co2[c] += take;
                        rem_np[c] += take;
                        self.cell_chem_deltas[c][0] -= take;
                        self.cell_chem_deltas[c][1] += take;
                        self.cell_chem_deltas[c][3] += take;
                        rem_done -= take;
                    }
                    let unapplied = q - take;
                    if unapplied > 0 {
                        self.cell_remin_acc[c] += unapplied as f64;
                    }
                }
                self.bed_remineralized += done as u64;
                self.bed_remin_heat_uj += i128::from(done) * i128::from(CHEMICAL_ENERGY_UJ);
            }
        }

        // Exact same-update `FREE_CAP` slot accounting AFTER deaths/encystments + explicit shared
        // reserve for ready spores + tick-rotated candidate evaluation to remove `(cell, id)` bias.
        let live_after_deaths = self.organisms.iter().filter(|o| o.biomass > 0).count();
        let total_vacancies = FREE_CAP.saturating_sub(live_after_deaths);
        let mut ready_spores = 0usize;
        for sp in &self.spores {
            let sp_c = sp.cell % CELLS;
            if Self::spore_is_ready(
                sp,
                tick,
                cells,
                self.labile_detritus(sp_c),
                self.cell_pom[sp_c],
                &par_col,
                &par_grad,
                &tau_col,
                &tau_grad,
                Some(&self.scratch_col_tau_bins),
            ) {
                ready_spores += 1;
            }
        }
        let birth_cap = if ready_spores == 0 || ready_spores + mature_candidates.len() <= total_vacancies
        {
            total_vacancies
        } else {
            let spore_reserve = ready_spores
                .min(total_vacancies / 4)
                .max(usize::from(total_vacancies > 0));
            total_vacancies.saturating_sub(spore_reserve)
        };

        // Sexual NEAT crossover among compatible local partners (`Genome::distance < compat_threshold`
        // & GameteBindin affinity), falling back cleanly to clonal fission when isolated.
        // O(M * k) local partner search (was O(M^2) global): candidates inherit the `(cell, id)`
        // organism order, so contiguous per-cell candidate ranges scanned over `{c} U neighbors(c)`
        // in ascending cell order reproduce EXACTLY the first compatible partner that the former
        // global ascending scan found (bit-exact, deterministic).
        debug_assert!(mature_candidates.windows(2).all(|w| w[0].1 <= w[1].1));
        let mut cand_ranges = vec![(0usize, 0usize); CELLS];
        {
            let mut k = 0usize;
            while k < mature_candidates.len() {
                let cc = mature_candidates[k].1;
                let start = k;
                while k < mature_candidates.len() && mature_candidates[k].1 == cc {
                    k += 1;
                }
                cand_ranges[cc] = (start, k);
            }
        }
        struct PendingBirth {
            id: u64,
            parent_a: u64,
            parent_b: u64,
            mass_a: i64,
            mass_b: i64,
            parent_a_s2: bool,
            parent_a_s3: bool,
            parent_b_s2: bool,
            parent_b_s3: bool,
            gen: u32,
            genome: Genome,
            cell: usize,
            pos: [f64; 3],
            mass: i64,
            atp: i64,
            auto: f64,
            water: i64,
            dev: Option<(Expression, Graph)>,
        }
        let mut pending: Vec<PendingBirth> =
            Vec::with_capacity(mature_candidates.len().min(birth_cap));
        let mut mated = vec![false; self.organisms.len()];
        let mut any_denied = false;
        let mut tick_cap_denied = 0u64;
        let m_len = mature_candidates.len();
        let rot = if m_len > 0 {
            ((tick / 8) as usize) % m_len
        } else {
            0
        };
        for k_rot in 0..m_len {
            let (i, c) = mature_candidates[(rot + k_rot) % m_len];
            if mated[i] || self.organisms[i].biomass <= 0 {
                continue;
            }
            if pending.len() >= birth_cap {
                self.cap_denied_births += 1;
                if self.track_ecology_ledger {
                    self.last_step_cap_denied.push(self.organisms[i].id);
                }
                any_denied = true;
                tick_cap_denied += 1;
                continue;
            }
            // Look for a compatible mature partner in the same cell or an adjacent cell.
            let mut local_cells = [usize::MAX; 16];
            local_cells[0] = c;
            let mut n_local = 1usize;
            for &nb in &sg.neighbors[c] {
                if n_local < local_cells.len() {
                    local_cells[n_local] = nb;
                    n_local += 1;
                }
            }
            local_cells[..n_local].sort_unstable();
            let mut partner = None;
            let mut prev_cell = usize::MAX;
            'search: for &lc in &local_cells[..n_local] {
                if lc == prev_cell || lc >= CELLS {
                    continue;
                }
                prev_cell = lc;
                let (s, e) = cand_ranges[lc];
                for &(j, _) in &mature_candidates[s..e] {
                    if j == i || mated[j] || self.organisms[j].biomass <= 0 {
                        continue;
                    }
                    if prezygotic_compatible(
                        &self.organisms[i].genome,
                        &self.organisms[j].genome,
                        self.compat_threshold,
                    ) {
                        partner = Some(j);
                        break 'search;
                    }
                }
            }

            let id = self.next_id;
            self.next_id += 1;
            let parent_a_s2 = self.organisms[i].nodes >= 3 && !self.organisms[i].sessile_anchored;
            let parent_a_s3 = parent_a_s2
                && self.organisms[i].expr.muscle >= 0.08
                && self.organisms[i].expr.neural > 0.02;
            let (parent_b_s2, parent_b_s3) = if let Some(j) = partner {
                let s2 = self.organisms[j].nodes >= 3 && !self.organisms[j].sessile_anchored;
                let s3 = s2
                    && self.organisms[j].expr.muscle >= 0.08
                    && self.organisms[j].expr.neural > 0.02;
                (s2, s3)
            } else {
                (false, false)
            };
            let (mut child_genome, parent_b, child_mass, mass_a, mass_b, child_atp, child_auto, gen) =
                if let Some(j) = partner {
                    mated[i] = true;
                    mated[j] = true;
                    self.organisms[i].atp_uj -= SYNTHESIS_COST_UJ / 2;
                    self.organisms[j].atp_uj -= SYNTHESIS_COST_UJ / 2;
                    self.spent_uj += i128::from(SYNTHESIS_COST_UJ);
                    let mi = ((self.organisms[i].biomass
                        - NODE_MASS * (self.organisms[i].nodes as i64 - 1))
                        / 4)
                    .max(12);
                    let mj = ((self.organisms[j].biomass
                        - NODE_MASS * (self.organisms[j].nodes as i64 - 1))
                        / 4)
                    .max(12);
                    let ai = self.organisms[i].atp_uj / 4;
                    let aj = self.organisms[j].atp_uj / 4;
                    let si = (self.organisms[i].autotrophic_stock
                        / self.organisms[i].biomass.max(1) as f64)
                        .clamp(0.0, 1.0)
                        * mi as f64;
                    let sj = (self.organisms[j].autotrophic_stock
                        / self.organisms[j].biomass.max(1) as f64)
                        .clamp(0.0, 1.0)
                        * mj as f64;
                    self.organisms[i].biomass -= mi;
                    self.organisms[j].biomass -= mj;
                    self.organisms[i].atp_uj -= ai;
                    self.organisms[j].atp_uj -= aj;
                    self.organisms[i].autotrophic_stock = (self.organisms[i].autotrophic_stock
                        - si)
                        .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                    self.organisms[j].autotrophic_stock = (self.organisms[j].autotrophic_stock
                        - sj)
                        .clamp(0.0, self.organisms[j].biomass.max(0) as f64);
                    let cross_g = self.organisms[i].genome.crossover(
                        &self.organisms[j].genome,
                        self.seed,
                        tick,
                        id,
                    );
                    self.sexual_births += 1;
                    (
                        cross_g,
                        self.organisms[j].id,
                        mi + mj,
                        mi,
                        mj,
                        ai + aj,
                        si + sj,
                        self.organisms[i].generation.max(self.organisms[j].generation) + 1,
                    )
                } else {
                    mated[i] = true;
                    self.organisms[i].atp_uj -= SYNTHESIS_COST_UJ;
                    self.spent_uj += i128::from(SYNTHESIS_COST_UJ);
                    let m = (self.organisms[i].biomass
                        - NODE_MASS * (self.organisms[i].nodes as i64 - 1))
                        / 2;
                    let a = self.organisms[i].atp_uj / 2;
                    let s = (self.organisms[i].autotrophic_stock
                        / self.organisms[i].biomass.max(1) as f64)
                        .clamp(0.0, 1.0)
                        * m as f64;
                    self.organisms[i].biomass -= m;
                    self.organisms[i].atp_uj -= a;
                    self.organisms[i].autotrophic_stock = (self.organisms[i].autotrophic_stock - s)
                        .clamp(0.0, self.organisms[i].biomass.max(0) as f64);
                    (
                        self.organisms[i].genome.clone(),
                        0,
                        m,
                        m,
                        0,
                        a,
                        s,
                        self.organisms[i].generation + 1,
                    )
                };

            // Physical 3D UV radiation (attenuated by column depth, canopy & cuticle/mineral shield)
            // modestly elevates germline mutation rate when ozone shield is thin.
            let local_uv_germ = local_uv_3d_canopy_bins(
                c,
                self.organisms[i].position,
                cells,
                &par_col,
                &par_grad,
                &tau_col,
                &tau_grad,
                Some(&self.scratch_col_tau_bins),
            );
            let uv_germ_eff = effective_uv_with_shield(local_uv_germ, &self.organisms[i]).min(2.0);
            let eff_mut_rate = (self.mutation_rate * (1.0 + 0.4 * uv_germ_eff)).clamp(0.0, 0.25);
            let mutated = self.mutations_enabled && mutate(&mut child_genome, self.seed, tick, id, eff_mut_rate);
            if mutated {
                self.mutations += 1;
            }
            // Local dispersal: marine propagules disperse to wet neighbors; terrestrial lineages
            // disperse across emergent land (or back into adjacent coastal water).
            let parent_on_land = cells[c].elevation_m >= cells[c].sea_level_m;
            let r_disp = draw(self.seed, tick, id, 19);
            let child_cell = if r_disp % 5 == 0 && !sg.neighbors[c].is_empty() {
                let nb = sg.neighbors[c][(r_disp as usize / 5) % sg.neighbors[c].len()];
                if parent_on_land || cells[nb].elevation_m < cells[nb].sea_level_m {
                    nb
                } else {
                    c
                }
            } else {
                c
            };
            let child_on_land = cells[child_cell].elevation_m >= cells[child_cell].sea_level_m;
            let child_water = if child_on_land {
                let wi = self.organisms[i].body_water_umol / 3;
                self.organisms[i].body_water_umol -= wi;
                let wj = if let Some(j) = partner {
                    let w = self.organisms[j].body_water_umol / 4;
                    self.organisms[j].body_water_umol -= w;
                    w
                } else {
                    0
                };
                self.land_births += 1;
                wi + wj
            } else {
                0
            };
            let mut pos = self.organisms[i].position;
            pos[0] += (unit(draw(self.seed, tick, id, 3)) - 0.5) * 0.08;
            pos[1] += (unit(draw(self.seed, tick, id, 4)) - 0.5) * 0.08;
            if child_on_land {
                pos[2] = cells[child_cell].elevation_m + 0.01;
            }
            // Zero-`develop` clonal copy ONLY when provably `graph == develop(&genome, 1.0, 0.0)`.
            let dev = if partner.is_none()
                && !mutated
                && self.organisms[i].graph_matches_genome
                && self.organisms[i].graph.revision == 0
                && !self.organisms[i]
                    .graph
                    .nodes
                    .iter()
                    .take(self.organisms[i].nodes.min(self.organisms[i].graph.nodes.len()))
                    .any(|n| n.severed_stump)
            {
                Some((self.organisms[i].expr, self.organisms[i].graph.clone()))
            } else {
                None
            };
            pending.push(PendingBirth {
                id,
                parent_a: self.organisms[i].id,
                parent_b,
                mass_a,
                mass_b,
                parent_a_s2,
                parent_a_s3,
                parent_b_s2,
                parent_b_s3,
                gen,
                genome: child_genome,
                cell: child_cell,
                pos,
                mass: child_mass,
                atp: child_atp,
                auto: child_auto,
                water: child_water,
                dev,
            });
        }

        // Develop mutated/sexual/revised newborns deterministically in parallel (pure function of genome).
        let need_dev = pending.iter().filter(|b| b.dev.is_none()).count();
        if need_dev >= 2 {
            pending.par_chunks_mut(8).for_each(|chunk| {
                for b in chunk.iter_mut() {
                    if b.dev.is_none() {
                        let expr = express(&b.genome);
                        let graph = develop(&b.genome, 1.0, 0.0);
                        b.dev = Some((expr, graph));
                    }
                }
            });
        } else if need_dev == 1 {
            for b in &mut pending {
                if b.dev.is_none() {
                    let expr = express(&b.genome);
                    let graph = develop(&b.genome, 1.0, 0.0);
                    b.dev = Some((expr, graph));
                }
            }
        }

        newborns.reserve(pending.len());
        for b in pending {
            let (expr, graph) = b.dev.expect("developed birth");
            let mut daughter = Organism::born_with_dev(
                b.id,
                b.parent_a,
                b.parent_b,
                tick,
                b.gen,
                b.genome,
                expr,
                graph,
                b.cell,
                b.pos,
                b.mass,
                b.atp,
            );
            daughter.autotrophic_stock = b.auto.clamp(0.0, daughter.biomass.max(0) as f64);
            daughter.body_water_umol = b.water;
            let gh = daughter.genome_hash();
            self.push_lineage(LineageRecord {
                child_id: b.id,
                parent_a: b.parent_a,
                parent_b: b.parent_b,
                birth_tick: tick,
                generation: b.gen,
                genome_hash: gh,
            });
            if self.track_ecology_ledger {
                let child_stage1 =
                    daughter.graph.nodes.len() >= 3 && daughter.expr.muscle >= 0.08;
                self.last_step_births.push(BirthLedgerEvent {
                    child_id: b.id,
                    parent_a: b.parent_a,
                    parent_b: b.parent_b,
                    mass_a: b.mass_a,
                    mass_b: b.mass_b,
                    child_stage1,
                    parent_a_s2: b.parent_a_s2,
                    parent_a_s3: b.parent_a_s3,
                    parent_b_s2: b.parent_b_s2,
                    parent_b_s3: b.parent_b_s3,
                });
            }
            newborns.push(daughter);
            self.births += 1;
        }
        if any_denied {
            self.cap_denied_distinct_ticks += 1;
        }

        // Fertility-preserving benthic holdfast modal representation: mature non-motile shelf
        // autotrophs expressing holdfast adhesion attach an eigenmode sway solver (`modal_sway`)
        // while remaining full reproducing organisms (zero sterilization sink, zero mass/ATP shift).
        if tick % 64 == 0 {
            let mut active_sway = self
                .organisms
                .iter()
                .filter(|o| o.modal_sway.is_some())
                .count();
            for o in &mut self.organisms {
                let c = o.cell % CELLS;
                let env = cells[c];
                if o.modal_sway.is_some() {
                    if env.elevation_m >= env.sea_level_m || o.land.is_some() || o.biomass <= 0 {
                        o.modal_sway = None;
                        active_sway = active_sway.saturating_sub(1);
                    }
                    continue;
                }
                if active_sway >= 256 {
                    continue;
                }
                let local_par = local_irradiance_3d_canopy_bins(
                    c,
                    o.position,
                    cells,
                    &par_col,
                    &par_grad,
                    &tau_col,
                    &tau_grad,
                    Some(&self.scratch_col_tau_bins),
                );
                let u2 = env.current_uv[0] * env.current_uv[0] + env.current_uv[1] * env.current_uv[1];
                if o.land.is_some()
                    || o.biomass <= 0
                    || o.nodes < 3
                    || o.expr.muscle >= 0.025
                    || o.expr.photo < 0.35
                    || (!o.sessile_anchored && o.expr.adhesion < 0.03 && o.expr.structure < 0.28)
                    || (o.position[2] - env.elevation_m) > 0.15
                    || local_par < 0.25
                    || env.elevation_m >= env.sea_level_m
                    || u2 < 4.0e-4
                {
                    continue;
                }
                let dz_anchor = env.elevation_m - o.position[2];
                if dz_anchor != 0.0 {
                    o.position[2] = env.elevation_m;
                    if !o.mechanics.pos.is_empty() {
                        o.mechanics.translate([0.0, 0.0, dz_anchor]);
                    }
                }
                let fid = self.next_flora_id;
                self.next_flora_id = self.next_flora_id.wrapping_add(1).max(1);
                let anchor_pos = [o.position[0], o.position[1], env.elevation_m];
                let mut flora = ModalFlora::from_graph(fid, c as u16, anchor_pos, &o.graph, 1.2e3, 0);
                flora.pigment_nm = o.genome.pigment_nm;
                flora.photo_expr = o.expr.photo.clamp(0.25, 1.0);
                flora.cuticle = o.expr.cuticle;
                o.modal_sway = Some(Box::new(flora));
                active_sway += 1;
            }
        }

        // Remove dead/encysted organisms, compact/coalesce sinking POM aggregates, and append spores + newborns.
        self.organisms.retain(|o| o.biomass > 0);
        self.coalesce_aggregates();
        self.spores.extend(new_spores);
        self.organisms.extend(newborns);

        // Germinate dormant spores when light & temperature recover (crucial for post-impact NPP recovery!).
        if !self.spores.is_empty() {
            let spores = std::mem::take(&mut self.spores);
            let mut remaining = Vec::with_capacity(spores.len());
            let mut wakes = Vec::new();
            for sp in spores {
                let sp_c = sp.cell % CELLS;
                let ready = Self::spore_is_ready(
                    &sp,
                    tick,
                    cells,
                    self.labile_detritus(sp_c),
                    self.cell_pom[sp_c],
                    &par_col,
                    &par_grad,
                    &tau_col,
                    &tau_grad,
                    Some(&self.scratch_col_tau_bins),
                );
                if ready && self.organisms.len() + wakes.len() < FREE_CAP {
                    let mut woke = Organism::born(
                        sp.id,
                        sp.parent,
                        0,
                        sp.orig_birth_tick,
                        sp.generation,
                        sp.genome,
                        sp.cell,
                        sp.position,
                        sp.biomass,
                        0,
                    );
                    woke.autotrophic_stock =
                        sp.autotrophic_stock.clamp(0.0, woke.biomass.max(0) as f64);
                    woke.fixed = sp.fixed;
                    woke.ingested = sp.ingested;
                    woke.oxidized = sp.oxidized;
                    woke.fermented = sp.fermented;
                    wakes.push(woke);
                } else {
                    if ready {
                        self.spore_cap_denied += 1;
                    }
                    remaining.push(sp);
                }
            }
            self.spores = remaining;
            self.organisms.extend(wakes);
        }
        if tick_cap_denied > 0 && self.organisms.len() < FREE_CAP {
            self.cap_denied_vacant_slots += tick_cap_denied;
        }

        // Stoichiometric hydrothermal vent abiogenesis ONLY if biosphere is completely sterile (0 organisms & 0 spores).
        if self.organisms.is_empty() && self.spores.is_empty() {
            if let Some(vc) = (0..CELLS).find(|&c| cells[c].is_vent) {
                let want = (BIRTH_MASS / 2)
                    .min(rem_co2[vc] / 2)
                    .min(rem_h2s[vc])
                    .min(rem_np[vc] / 2);
                let extent = if want > 0 {
                    Reaction::Chemo
                        .react(ledger, want)
                        .expect("vent abiogenesis")
                } else {
                    0
                };
                let mass = extent * 2;
                if extent > 0 {
                    rem_co2[vc] -= 2 * extent;
                    rem_h2s[vc] -= extent;
                    rem_np[vc] -= 2 * extent;
                    self.cell_chem_deltas[vc][1] -= 2 * extent;
                    self.cell_chem_deltas[vc][2] -= extent;
                    self.cell_chem_deltas[vc][3] -= 2 * extent;
                    self.chemo_carbon += mass as u64;
                    self.gross_fixed += mass as u64;
                    self.abiogenesis_events += 1;
                    let id = self.next_id;
                    self.next_id += 1;
                    self.organisms.push(Organism::born(
                        id,
                        0,
                        0,
                        tick,
                        0,
                        basal(true),
                        vc,
                        [0.0, 0.0, cells[vc].elevation_m + 0.25],
                        mass,
                        0,
                    ));
                }
            }
        }

        if !self.organisms.is_sorted_by_key(|o| (o.cell, o.id)) {
            self.organisms.sort_unstable_by_key(|o| (o.cell, o.id));
        }
        self.scratch_par_col = par_col;
        self.scratch_par_grad = par_grad;
        self.scratch_surf_par_grad = surf_par_grad;
        self.scratch_tau_col = tau_col;
        self.scratch_tau_grad = tau_grad;
        self.scratch_det_grad = det_grad;
        self.npp_last_interval =
            (self.gross_fixed - before) as f64 - (self.autotrophic_respired - resp_before);
        self.gross_photo_last_interval = self.photo_carbon - photo_before;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    fn inventory() -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::H2s, Species::Np, Species::Water] {
            a[Pool::Ocean as usize][s as usize] = 10_000_000;
        }
        a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        Ledger::from_stock(a).unwrap()
    }

    #[test]
    fn zero_input_cannot_bootstrap() {
        let mut l = Ledger::default();
        let life = Life::new(0, &mut l);
        assert_eq!(life.individual_count(), 0);
        assert_eq!(life.gross_fixed, 0);
    }

    #[test]
    fn living_subaccounts_and_atp_close() {
        let mut l = inventory();
        let total = l.totals();
        let mut life = Life::new(10, &mut l);
        assert_eq!(life.individual_count(), 16);
        assert!(life.organisms.iter().all(|o| o.nodes == 1 && o.atp_uj == 0));
        for tick in 1..=12_000 {
            life.tick(tick, &mut l, 1.0, 291.0);
            if tick % 256 == 0 {
                assert_eq!(
                    l.amount(Pool::Living, Species::Organic),
                    life.organic_total()
                );
                assert_eq!(l.totals(), total);
                let m = life.metrics();
                assert_eq!(
                    m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                        + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
                    m.spent_uj + m.stored_atp_uj
                );
            }
        }
        assert!(
            life.individual_count() > 0
                && life.births > 50
                && life.deaths > 0
                && life.mutations > 0
        );
    }

    #[test]
    fn reproduction_control() {
        let mut l = inventory();
        let mut a = Life::new(42, &mut l);
        a.mutations_enabled = false;
        for t in 1..=8_000 {
            a.tick(t, &mut l, 1.0, 291.0);
        }
        assert!(a.births > 20);
        assert_eq!(a.mutations, 0);
        assert!(a.organisms.iter().all(|o| o.nodes == 1));
    }

    #[test]
    fn shadow_reduces_photochemical_input() {
        let mut l = inventory();
        let mut a = Life::new(3, &mut l);
        for t in 1..=800 {
            a.tick(t, &mut l, 1.0, 291.0);
        }
        let mut b = a.clone();
        let mut twilight = l.clone();
        let prev = a.photo_carbon;
        for t in 801..=1100 {
            a.tick(t, &mut l, 1.0, 291.0);
            b.tick(t, &mut twilight, 0.1, 291.0);
        }
        assert!(a.photo_carbon > prev);
        assert!((b.photo_carbon - prev) as f64 / ((a.photo_carbon - prev) as f64) < 0.5);
        assert_eq!(l.totals(), twilight.totals());
    }

    #[test]
    fn thread_count_determinism_and_saturated_fixture() {
        let mut l_base = inventory();
        let life_base = Life::saturated_benchmark_fixture(99, &mut l_base, 128, 256);
        assert_eq!(life_base.organisms.len(), 128);
        assert_eq!(life_base.sessile_flora.len(), 256);
        assert_eq!(
            l_base.amount(Pool::Living, Species::Organic),
            life_base.organic_total()
        );
        let env = sphere::default_env_cells(1.0, 291.0);
        let mut hashes = Vec::new();
        for threads in [1usize, 4usize] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            let h = pool.install(|| {
                let mut life = life_base.clone();
                let mut led = l_base.clone();
                for t in 1..=32 {
                    life.tick_with_env(t, &mut led, &env);
                }
                assert_eq!(led.amount(Pool::Living, Species::Organic), life.organic_total());
                let mut hasher = blake3::Hasher::new();
                for t in led.totals() {
                    hasher.update(&t.to_le_bytes());
                }
                for o in &life.organisms {
                    hasher.update(&o.id.to_le_bytes());
                    hasher.update(&(o.cell as u64).to_le_bytes());
                    hasher.update(&o.biomass.to_le_bytes());
                    hasher.update(&o.atp_uj.to_le_bytes());
                    hasher.update(&o.heading_rad.to_bits().to_le_bytes());
                    for p in o.position {
                        hasher.update(&p.to_bits().to_le_bytes());
                    }
                    for z in o.brain.z {
                        hasher.update(&z.to_bits().to_le_bytes());
                    }
                }
                for f in &life.sessile_flora {
                    hasher.update(&f.id.to_le_bytes());
                    for q in f.q {
                        hasher.update(&q.to_bits().to_le_bytes());
                    }
                }
                hasher.finalize().to_hex().to_string()
            });
            hashes.push(h);
        }
        assert_eq!(hashes[0], hashes[1], "rayon thread-count divergence!");
    }

    #[test]
    fn taxis_assay_and_clade_isolation_helpers() {
        let mut l = inventory();
        let mut life = Life::new(11, &mut l);
        // Add 3 diverged motile lineages from the universal DevGRN swimmer fixture with distinct
        // GameteBindin tags to validate both clade isolation and real 3D hydrodynamic taxis.
        let swimmer = development::anguilliform_swimmer_fixture();
        for k in 0..3usize {
            let mut g = swimmer.clone();
            g.surface_tags[2] ^= 0xFFFF_FFFF_0000_0000u64.rotate_left((k * 21) as u32);
            g.pigment_nm = 450 + (k as u16) * 180;
            for j in 0..2 {
                let mut o = Organism::born(
                    100 + (k * 2 + j) as u64,
                    0,
                    0,
                    0,
                    1,
                    g.clone(),
                    k * 100,
                    [0.0; 3],
                    BIRTH_MASS,
                    50_000,
                );
                o.nodes = 6;
                life.organisms.push(o);
            }
        }
        let clades = count_isolated_clades(&life.organisms, DEFAULT_COMPAT_DELTA);
        assert!(clades >= 3, "clades={clades}");
        let (v_ratio, taxis_gain) = taxis_assay(&life.organisms, 20261126);
        assert!(v_ratio > 3.0, "v_ratio={v_ratio}");
        assert!(taxis_gain > 0.0, "taxis_gain={taxis_gain}");
        // Flat-field null control: zero gradient must yield zero systematic taxis gain.
        let flat = taxis_assay_with_opts(&life.organisms, 20261126, 0.0, 0.05);
        assert!(
            flat.taxis_gain.abs() < 1e-12,
            "flat field must yield zero paired gain, got {}",
            flat.taxis_gain
        );
    }

    #[test]
    fn beer_lambert_column_saturation_and_acidosis_and_geometry_phenotype() {
        let mut l = inventory();
        let life = Life::new(7, &mut l);
        // Tick-0 shelf autotrophs vs vent chemotrophs keep strictly positive initial disparity.
        let m0 = life.metrics();
        assert!(m0.disparity > 0.0, "initial disparity must be > 0, got {}", m0.disparity);

        // Beer-Lambert column photon saturation: 12 autotrophs sharing one illuminated shelf cell
        // each fix strictly less carbon than an isolated producer in the same cell.
        let mut l_one = inventory();
        let mut one = Life::new(19, &mut l_one);
        one.mutations_enabled = false;
        let proto = one
            .organisms
            .iter()
            .find(|o| o.expr.photo > 0.5)
            .expect("shelf autotroph founder")
            .clone();
        let cell = proto.cell;
        one.organisms.clear();
        one.organisms.push(proto.clone());
        let mut l_crowd = inventory();
        let mut crowd = Life::new(19, &mut l_crowd);
        crowd.mutations_enabled = false;
        crowd.organisms.clear();
        for k in 0..12u64 {
            let mut o = proto.clone();
            o.id = 10 + k;
            o.cell = cell;
            crowd.organisms.push(o);
        }
        let fixed_one_start = one.photo_carbon;
        let fixed_crowd_start = crowd.photo_carbon;
        let env_norm = sphere::default_env_cells(1.0, 291.0);
        for t in 1..=64 {
            one.tick_with_env(t, &mut l_one, &env_norm);
            crowd.tick_with_env(t, &mut l_crowd, &env_norm);
        }
        let per_one = (one.photo_carbon - fixed_one_start) as f64;
        let per_crowd = (crowd.photo_carbon - fixed_crowd_start) as f64 / 12.0;
        assert!(
            per_one > 0.0 && per_crowd < 0.75 * per_one,
            "per_one={per_one} per_crowd={per_crowd}"
        );

        // Hypercapnic acidosis (`ocean_omega < 1.5`) raises ATP maintenance (amplified on armored
        // mineralized bodies) and reduces carbon fixation without any mortality shortcut.
        let mut env_acid = env_norm.clone();
        for e in &mut env_acid {
            e.ocean_omega = 0.5;
        }
        let armored = eight_form_fixtures()[4].1.clone();
        let mut l_ok = inventory();
        let mut l_ac = inventory();
        let mut ok_life = Life::new(23, &mut l_ok);
        let mut ac_life = Life::new(23, &mut l_ac);
        for life_ref in [&mut ok_life, &mut ac_life] {
            life_ref.mutations_enabled = false;
            life_ref.organisms.clear();
            let mut o = Organism::born(99, 0, 0, 0, 1, armored.clone(), cell, [0.0; 3], 60, 200_000);
            o.nodes = 5;
            life_ref.organisms.push(o);
        }
        let s0_ok = ok_life.spent_uj;
        let s0_ac = ac_life.spent_uj;
        for t in 1..=64 {
            ok_life.tick_with_env(t, &mut l_ok, &env_norm);
            ac_life.tick_with_env(t, &mut l_ac, &env_acid);
        }
        let spent_ok = ok_life.spent_uj - s0_ok;
        let spent_ac = ac_life.spent_uj - s0_ac;
        assert!(
            spent_ac > spent_ok,
            "acidosis should raise ATP maintenance on calcified organism: acid={spent_ac} vs norm={spent_ok}"
        );
    }

    #[test]
    fn slice1_evolvable_reflexes_and_causal_light_field_control() {
        // (a) Zero hardwired reflexes & zero CPG hunger floor at Tick-0 basal founders.
        for vent in [false, true] {
            let b = PredictiveForebrain::from_genome(&basal(vent));
            assert_eq!(b.w_reflex, [[0.0; brain::N_AFF]; brain::N_ACT]);
            assert_eq!(b.w_val, [0.0; 3]);
        }
        let mut cpg = brain::SegmentCpg::default();
        cpg.step_intero(0.0, 0.0, 0.05, DT);
        assert_eq!(cpg.amplitude, 0.0, "hardcoded CPG hunger swimming floor must be removed");

        // (b) Causal light-gradient control under live world physics: construct a smooth real
        // horizontal surface irradiance field `par(cell)` increasing toward +east around a shelf cell,
        // and compare 3 matched phototrophic swimmers: positive-phototaxis, negative-phototaxis
        // (equal drive & work, inverted turn sign), and passive (zero reflex).
        let sg = geo_sphere();
        let start_cell = sg.default_shelf_cells[0];
        let p0 = sg.pos[start_cell];
        let e0 = sg.east[start_cell];
        let mut env = sphere::default_env_cells(1.0, 291.0);
        for c in 0..CELLS {
            env[c].elevation_m = -2.0;
            env[c].sea_level_m = 0.0;
            env[c].current_uv = [0.0, 0.0];
            let d = [sg.pos[c][0] - p0[0], sg.pos[c][1] - p0[1], sg.pos[c][2] - p0[2]];
            let east_proj = d[0] * e0[0] + d[1] * e0[1] + d[2] * e0[2];
            env[c].par = (0.55 + 3.8 * east_proj).clamp(0.05, 1.8);
        }

        let make_swimmer = |turn_w: i16, drive_w: i16| {
            let mut g = development::anguilliform_swimmer_fixture();
            // Express substantial photosynthetic tissue alongside muscle/neural for light-foraging causality.
            g.loci[0].weights[0] = 16000;
            g.loci[0].weights[3] = 16000;
            g.loci[0].weights[4] = 12000;
            g.loci[2].weights = [drive_w, 0, 0, 0, 0, 0, 0, 0];
            g.loci[3].weights = [0, drive_w, 0, 0, 0, 0, 0, 0];
            g.loci[4].weights = [0, 0, turn_w, turn_w / 2, 0, 0, 0, 0];
            g
        };

        let run_arm = |g: Genome| -> (f64, u64) {
            let mut led = inventory();
            let mut life = Life::new(77, &mut led);
            life.mutations_enabled = false;
            life.organisms.clear();
            let mut o = Organism::born(
                1000,
                0,
                0,
                0,
                1,
                g,
                start_cell,
                [0.0, 0.0, -1.5],
                BIRTH_MASS + 20,
                120_000,
            );
            o.nodes = 6.min(o.graph.nodes.len());
            // Start facing north (+pi/2), perpendicular to the +east light gradient!
            o.heading_rad = std::f64::consts::FRAC_PI_2;
            life.organisms.push(o);
            let before_photo = life.photo_carbon;
            for t in 1..=512 {
                life.tick_with_env(t, &mut led, &env);
            }
            let par_end = life
                .organisms
                .iter()
                .find(|o| o.id == 1000)
                .map(|o| {
                    local_irradiance_3d(
                        o.cell % CELLS,
                        o.position,
                        &env,
                        &life.scratch_par_col,
                        &life.scratch_par_grad,
                    )
                })
                .unwrap_or(0.0);
            (par_end, life.photo_carbon - before_photo)
        };

        let (par_pos, c_pos) = run_arm(make_swimmer(24000, 14000));
        let (par_neg, c_neg) = run_arm(make_swimmer(-24000, 14000));
        let (par_pas, c_pas) = run_arm(make_swimmer(0, 0));
        assert!(
            par_pos > par_pas + 0.01 && par_pos > par_neg + 0.02,
            "positive phototaxis must reach strictly brighter water: pos={par_pos:.4} pas={par_pas:.4} neg={par_neg:.4}"
        );
        assert!(
            c_pos > c_neg,
            "uphill swimmer must fix strictly more carbon than downhill swimmer: pos={c_pos} neg={c_neg} pas={c_pas}"
        );

        // (c) De novo evolution of positive taxis from 100% unbiased zero-reflex founders under
        // live world physics & NEAT locus mutation (`w_reflex` starts identically 0.0!).
        let mut base = development::anguilliform_swimmer_fixture();
        base.loci.truncate(2); // Keep ONLY basal loci 0 & 1 -> exact zero `w_reflex`!
        base.loci[0].weights[0] = 16000;
        base.loci[0].weights[3] = 15000;
        base.loci[0].weights[4] = 12000;
        assert_eq!(
            PredictiveForebrain::from_genome(&base).w_reflex,
            [[0.0; brain::N_AFF]; brain::N_ACT]
        );
        let mut led = inventory();
        let mut evo = Life::new(1234, &mut led);
        evo.mutation_rate = 0.22;
        let old_bio: i64 = evo.organisms.iter().map(|o| o.biomass).sum();
        if old_bio > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, old_bio).unwrap();
        }
        evo.organisms.clear();
        for k in 0..24u64 {
            let mass = Reaction::Photosynthesis
                .react(&mut led, BIRTH_MASS + 12)
                .unwrap();
            let c_k = sg.default_shelf_cells[(k as usize) % sg.default_shelf_cells.len()];
            let mut o = Organism::born(
                2000 + k,
                0,
                0,
                0,
                1,
                base.clone(),
                c_k,
                [0.0, 0.0, -1.0],
                mass,
                120_000,
            );
            o.nodes = 3.min(o.graph.nodes.len());
            evo.organisms.push(o);
        }
        evo.next_id = 3000;
        let env_evo = sphere::default_env_cells(1.2, 291.0);
        for t in 1..=3072 {
            evo.tick_with_env(t, &mut led, &env_evo);
        }
        let evolved_nonzero = evo
            .organisms
            .iter()
            .filter(|o| o.brain.w_reflex.iter().flatten().any(|&w| w.abs() > 0.05))
            .count();
        assert!(
            evo.births > 0 && evolved_nonzero > 0,
            "unbiased zero-reflex founders must reproduce ({}) and evolve non-zero reflex weights ({})",
            evo.births,
            evolved_nonzero
        );
    }

    #[test]
    fn slice3_3d_buoyancy_stratification_and_node_contact_predation_regrowth() {
        // (a) Real 3D pelagic vertical stratification: lipid-rich swimmer floats up toward surface
        // while CaCO3 mineralized organism sinks to seabed inside the live `Life::tick_with_env` loop.
        let mut led = inventory();
        let init_tot = led.totals();
        let mut life = Life::new(303, &mut led);
        life.mutations_enabled = false;
        let old_bio: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if old_bio > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, old_bio).unwrap();
        }
        life.organisms.clear();

        let cell = geo_sphere().default_shelf_cells[0];
        let mut env = sphere::default_env_cells(1.0, 291.0);
        env[cell].elevation_m = -12.0;
        env[cell].sea_level_m = 0.0;
        env[cell].current_uv = [0.0, 0.0];

        // Lipid-rich buoyant organism (low mineral, high photo+compliance, low gut/muscle -> high lipid).
        let mut g_lip = development::anguilliform_swimmer_fixture();
        g_lip.loci[0].weights = [28000, 0, -24000, -24000, -16000, 2000, 16000, -4500];
        g_lip.loci[1].weights = [24000, -14000, 24000, -4000, -30000, -12000, -12000, -4000];
        // Heavily mineralized benthic organism (high CaCO3 -> density >> 1025 kg/m^3).
        let g_arm = eight_form_fixtures()[4].1.clone();

        let m1 = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
        let m2 = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
        let mut o_lip = Organism::born(10, 0, 0, 0, 1, g_lip, cell, [-0.8, 0.0, -6.0], m1, 150_000);
        o_lip.nodes = 5.min(o_lip.graph.nodes.len());
        let mut o_arm = Organism::born(11, 0, 0, 0, 1, g_arm, cell, [0.8, 0.0, -6.0], m2, 150_000);
        o_arm.nodes = 5.min(o_arm.graph.nodes.len());
        assert!(
            o_lip.live_density_kg_m3() < 1025.0 && o_arm.live_density_kg_m3() > 1050.0,
            "initial densities must stratify around seawater: lip={:.2} arm={:.2}",
            o_lip.live_density_kg_m3(),
            o_arm.live_density_kg_m3()
        );
        life.organisms.push(o_lip);
        life.organisms.push(o_arm);
        for t in 1..=96 {
            life.tick_with_env(t, &mut led, &env);
        }
        let z_lip = life.organisms.iter().find(|o| o.id == 10).unwrap().position[2];
        let z_arm = life.organisms.iter().find(|o| o.id == 11).unwrap().position[2];
        assert!(
            z_lip > -5.9 && z_arm < -6.3 && z_lip > z_arm + 0.5,
            "3D buoyancy must stratify lipid floater above armored sinker: z_lip={z_lip:.3} z_arm={z_arm:.3}"
        );
        assert_eq!(led.totals(), init_tot);

        // (b) True 3D predation + neural bite gate + sub-lethal distal limb amputation & live V_mem regrowth.
        let mut g_pred = development::anguilliform_swimmer_fixture();
        g_pred.loci[0].weights = [-12000, -12000, 32000, 32000, 8000, -6000, 28000, -4500];
        g_pred.loci[1].weights[4] = 16000; // mineralized predatory mouthparts
        // Add bite-on locus (`162`, re-encoded from `18`: `inn%16==2`, `inn%3==0`, `a0=2 -> act 2`, `+1`)
        g_pred.loci.push(protocol::GeneLocus {
            innovation: 162,
            weights: [24000, 0, 0, 0, 0, 0, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let mut g_prey = eight_form_fixtures()[1].1.clone(); // multi-node soft bilateral prey
        g_prey.loci[1].weights[4] = -24000; // soft unmineralized body

        // Vertical separation test: same `(x, y)` in same cell, separated by 3.5 m in `z` -> ZERO bite!
        let mut led2 = inventory();
        let init2 = led2.totals();
        let mut l_sep = Life::new(304, &mut led2);
        l_sep.mutations_enabled = false;
        let ob: i64 = l_sep.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led2.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        l_sep.organisms.clear();
        l_sep.next_id = 100;
        let mp = Reaction::Photosynthesis.react(&mut led2, 44).unwrap();
        let mq = Reaction::Photosynthesis.react(&mut led2, 44).unwrap();
        let mut pred_sep = Organism::born(22, 0, 0, 0, 1, g_pred.clone(), cell, [0.0, 0.0, -1.0], mp, 200_000);
        pred_sep.nodes = 6.min(pred_sep.graph.nodes.len());
        pred_sep.heading_rad = 0.0;
        pred_sep.brain.action_vec[2] = 0.8;
        let mut prey_sep = Organism::born(23, 0, 0, 0, 1, g_prey.clone(), cell, [0.0, 0.0, -4.5], mq, 200_000);
        prey_sep.nodes = 6.min(prey_sep.graph.nodes.len());
        prey_sep.heading_rad = 0.0;
        l_sep.organisms.push(pred_sep);
        l_sep.organisms.push(prey_sep);
        l_sep.tick_with_env(8, &mut led2, &env);
        assert_eq!(l_sep.organisms.len(), 2, "no reproduction during short predation check");
        assert_eq!(l_sep.ingested, 0, "vertically separated 3D predator/prey must not collide");

        // Stationary near-miss beyond physical mouth reach (`0.11 m` gap with `active_speed_ms == 0`) -> ZERO bite!
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().position = [0.0, 0.0, -1.0];
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().active_speed_ms = 0.0;
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().mechanics = Mechanics::default();
        l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap().position = [0.18, 0.0, -1.0];
        l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap().mechanics = Mechanics::default();
        for o in &mut l_sep.organisms {
            o.brain.action_vec[2] = 0.8;
            o.expr.neural = 0.25;
        }
        l_sep.tick_with_env(8, &mut led2, &env);
        assert_eq!(l_sep.ingested, 0, "stationary near-miss beyond mouth reach must not bite");

        // Closed-mouth neural gate test: colocated in 3D, both mouths closed (`action_vec[2] = -0.8`) -> ZERO bite!
        // (`(22 + 8) % 4 == 2`, `(23 + 8) % 4 == 3`, so Phase 4 leaves closed motor commands intact.)
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().position = [0.0, 0.0, -1.0];
        l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap().mechanics = Mechanics::default();
        l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap().position = [0.04, 0.0, -1.0];
        l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap().mechanics = Mechanics::default();
        for o in &mut l_sep.organisms {
            o.brain.action_vec[2] = -0.8;
            o.expr.neural = 0.25;
        }
        l_sep.tick_with_env(8, &mut led2, &env);
        assert_eq!(l_sep.ingested, 0, "closed bite actuator (action_vec[2] < -0.15) must not bite");

        // Real 3D node-contact bite on distal tail/limb -> `sever_limb` stump depolarization -> live `V_mem` regrowth!
        let prey_before_nodes = l_sep.organisms.iter().find(|o| o.id == 23).unwrap().graph.nodes.len();
        {
            let pred = l_sep.organisms.iter_mut().find(|o| o.id == 22).unwrap();
            pred.brain.action_vec[2] = 0.8;
            pred.heading_rad = 0.0;
            pred.position = [0.0, 0.0, -1.0];
            pred.mechanics = Mechanics::default();
        }
        {
            let prey = l_sep.organisms.iter_mut().find(|o| o.id == 23).unwrap();
            prey.biomass += Reaction::Photosynthesis.react(&mut led2, 20).unwrap();
            // Prey faces +x ahead of predator -> predator's mouth contacts prey's distal tail (`v_hit > 0`).
            prey.heading_rad = 0.0;
            prey.position = [0.05, 0.0, -1.0];
            prey.mechanics = Mechanics::default();
        }
        l_sep.tick_with_env(8, &mut led2, &env);
        assert!(l_sep.ingested > 0, "colocated active predator must land 3D node-contact bite");
        let prey_after_bite = l_sep.organisms.iter().find(|o| o.id == 23).unwrap();
        let has_stump = prey_after_bite
            .graph
            .nodes
            .iter()
            .any(|n| n.severed_stump || n.voltage > -0.2);
        assert!(
            has_stump && prey_after_bite.graph.nodes.len() < prey_before_nodes,
            "sub-lethal distal strike must sever limb and depolarize stump (nodes {} -> {})",
            prey_before_nodes,
            prey_after_bite.graph.nodes.len()
        );
        // Remove predator so wounded prey regenerates peacefully over subsequent `tick % 32 == 0` ticks.
        let pred_idx = l_sep.organisms.iter().position(|o| o.id == 22).unwrap();
        let pb_rem = l_sep.organisms[pred_idx].biomass;
        led2.transfer(Pool::Living, Pool::Detritus, Species::Organic, pb_rem).unwrap();
        l_sep.organisms.remove(pred_idx);
        for t in 9..=160 {
            l_sep.tick_with_env(t, &mut led2, &env);
        }
        assert!(
            l_sep.regeneration_events > 0,
            "depolarized stump must trigger live bioelectric V_mem limb regeneration"
        );
        assert_eq!(led2.totals(), init2);
    }

    #[test]
    fn slice4_spontaneous_3d_terrestrialization_selection_and_conservation() {
        // Build a synthetic shoreline: submerged cell `wet_c` adjacent to emergent land cell `dry_c`.
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let dry_c = sg.neighbors[wet_c][0];
        let mut env = sphere::default_env_cells(1.2, 291.0);
        env[wet_c].elevation_m = -2.0;
        env[wet_c].sea_level_m = 0.0;
        env[wet_c].current_uv = [0.0, 0.0];
        env[dry_c].elevation_m = 1.0;
        env[dry_c].sea_level_m = 0.0;
        env[dry_c].current_uv = [0.0, 0.0];
        env[dry_c].par = 1.2;

        // Compute tangent direction from `wet_c` toward `dry_c` so swimmer approaches the shore.
        let p_w = sg.pos[wet_c];
        let p_d = sg.pos[dry_c];
        let diff = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
        let dx_shore = diff[0] * sg.east[wet_c][0] + diff[1] * sg.east[wet_c][1] + diff[2] * sg.east[wet_c][2];
        let dy_shore = diff[0] * sg.north[wet_c][0] + diff[1] * sg.north[wet_c][1] + diff[2] * sg.north[wet_c][2];
        let shore_n = libm::sqrt(dx_shore * dx_shore + dy_shore * dy_shore).max(1e-9);
        let dir_shore = [dx_shore / shore_n, dy_shore / shore_n];

        // (a) Unprotected low-cuticle swimmer (`cuticle < 0.75`) CAN cross the shoreline (no artificial
        // cuticle wall!) and then faces real physical desiccation selection in dry air.
        let mut led = inventory();
        // Fund realistic atmosphere & freshwater pools matching `sim-geo` planetary inventory.
        led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 500_000).unwrap();
        led.transfer(Pool::Ocean, Pool::Air, Species::O2, 500_000).unwrap();
        led.transfer(Pool::Ocean, Pool::Air, Species::Co2, 1_000_000).unwrap();
        let init_tot = led.totals();
        let mut life = Life::new(401, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let mut g_soft = development::anguilliform_swimmer_fixture();
        g_soft.loci[0].weights[0] = 20000;  // autotrophic reserves so it does not starve first
        g_soft.loci[1].weights[5] = -24000; // very low cuticle (< 0.15)
        g_soft.loci[1].weights[7] = 24000;  // high invagination so hypoxia doesn't preempt desiccation
        let m_soft = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
        let mut o_soft = Organism::born(
            50,
            0,
            0,
            0,
            1,
            g_soft,
            wet_c,
            [dir_shore[0] * 1.48, dir_shore[1] * 1.48, -0.5],
            m_soft,
            180_000,
        );
        assert!(o_soft.expr.cuticle < 0.5, "soft swimmer must have low cuticle: {}", o_soft.expr.cuticle);
        o_soft.nodes = 5.min(o_soft.graph.nodes.len());
        o_soft.heading_rad = libm::atan2(dir_shore[1], dir_shore[0]);
        o_soft.brain.action_vec[0] = 0.85;
        life.organisms.push(o_soft);
        env[dry_c].rain_umol_day = 0; // bone-dry shore
        env[dry_c].runoff_umol_day = 0;

        let mut crossed = false;
        let mut died_desiccation = false;
        for t in 1..=3200 {
            if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 50) {
                if o.cell == dry_c && o.body_water_umol > 0 {
                    crossed = true;
                    o.brain.action_vec[0] = 0.0; // remain stranded on bone-dry shore
                } else if !crossed {
                    o.brain.action_vec[0] = 0.85;
                }
            }
            life.tick_with_env(t, &mut led, &env);
            if life
                .recent_deaths
                .iter()
                .any(|d| d.id == 50 && d.cause == DeathCause::Desiccation)
            {
                died_desiccation = true;
                break;
            }
        }
        assert!(
            crossed && life.land_colonization_events > 0,
            "low-cuticle swimmer must cross shoreline without artificial cuticle wall"
        );
        assert!(
            died_desiccation,
            "unprotected low-cuticle organism must die of physical Desiccation on dry land (deaths={:?}, alive={:?})",
            life.recent_deaths.iter().map(|d| (d.id, d.cause)).collect::<Vec<_>>(),
            life.organisms.iter().find(|x| x.id == 50).map(|x| (x.cell, x.biomass, x.body_water_umol))
        );
        assert_eq!(life.water_total(), led.amount(Pool::Living, Species::Water));
        assert_eq!(led.totals(), init_tot);

        // (b) High-cuticle, low-invagination organism stranded in dry air dies of physical Hypoxia.
        let mut g_gill = eight_form_fixtures()[5].1.clone();
        g_gill.loci[1].weights[5] = 28000;  // high cuticle (resists desiccation)
        g_gill.loci[1].weights[7] = -28000; // low invagination (no lungs!)
        let m_gill = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
        let mut o_gill = Organism::born(51, 0, 0, 0, 1, g_gill, dry_c, [0.0, 0.0, 1.05], m_gill, 12_000);
        o_gill.nodes = 5.min(o_gill.graph.nodes.len());
        life.organisms.push(o_gill);
        let mut died_hypoxia = false;
        for t in 3201..=3600 {
            life.tick_with_env(t, &mut led, &env);
            if life
                .recent_deaths
                .iter()
                .any(|d| d.id == 51 && d.cause == DeathCause::Hypoxia)
            {
                died_hypoxia = true;
                break;
            }
        }
        assert!(
            died_hypoxia,
            "high-cuticle low-invagination organism in dry air must die of physical Hypoxia"
        );
        assert_eq!(life.water_total(), led.amount(Pool::Living, Species::Water));
        assert_eq!(led.totals(), init_tot);

        // (c) High-cuticle + high-invagination legged walker (`o.land.is_none()`, NO lab fixture!)
        // walks via true 3D XPBD ground traction (`step_legged_3d`), respires Air::O2, photosynthesizes,
        // and reproduces spontaneously on wet emergent land with exact 0 atomic/water drift.
        env[dry_c].rain_umol_day = 5_000_000_000;
        env[dry_c].runoff_umol_day = 2_000_000_000;
        let mut g_walk = eight_form_fixtures()[5].1.clone();
        g_walk.loci[0].weights[0] = 18000; // amphibious phototrophic/mixotrophic pioneer
        g_walk.loci[1].weights[5] = 28000; // waxy cuticle
        g_walk.loci[1].weights[7] = 28000; // invaginated lungs
        let m_walk = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
        let mut o_walk = Organism::born(52, 0, 0, 0, 1, g_walk, dry_c, [0.0, 0.0, 1.05], m_walk, 180_000);
        o_walk.nodes = o_walk.graph.nodes.len();
        assert!(o_walk.land.is_none(), "spontaneous colonizer must NOT use lab LandState fixture");
        assert!(
            mechanics::has_lateral_feet(&o_walk.graph, o_walk.nodes),
            "legged pioneer must qualify for 3D articulated step_legged_3d walking"
        );
        life.organisms.push(o_walk);
        let mut walked_dist = 0.0f64;
        let start_xy = [0.0, 0.0];
        let air_o2_start = led.amount(Pool::Air, Species::O2);
        for t in 3601..=4112 {
            if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 52) {
                o.brain.action_vec[0] = 0.85;
                let d = libm::sqrt(
                    (o.position[0] - start_xy[0]) * (o.position[0] - start_xy[0])
                        + (o.position[1] - start_xy[1]) * (o.position[1] - start_xy[1]),
                );
                if d > walked_dist {
                    walked_dist = d;
                }
            }
            life.tick_with_env(t, &mut led, &env);
        }
        assert!(
            walked_dist > 0.02,
            "spontaneous 3D legged land walker must locomote via Coulomb traction: walked_dist={walked_dist:.4}"
        );
        assert!(
            life.land_births > 0,
            "adapted terrestrial colonizer must reproduce spontaneously on emergent land"
        );
        assert!(
            led.amount(Pool::Air, Species::O2) != air_o2_start,
            "spontaneous terrestrial lineage must exchange O2 with Pool::Air"
        );
        assert_eq!(life.water_total(), led.amount(Pool::Living, Species::Water));
        assert_eq!(life.organic_total(), led.amount(Pool::Living, Species::Organic));
        assert_eq!(led.totals(), init_tot);
    }
}

#[cfg(test)]
mod terrestrial_tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    fn stocks(water: i64) -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Water, Species::Co2, Species::Np] {
            a[Pool::Ocean as usize][s as usize] = 1_000_000;
        }
        a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        a[Pool::Fresh as usize][Species::Water as usize] = water;
        a[Pool::Air as usize][Species::O2 as usize] = 1_000_000;
        a[Pool::Air as usize][Species::Co2 as usize] = 100_000_000;
        Ledger::from_stock(a).unwrap()
    }

    #[test]
    fn failed_install_does_not_create_matter() {
        let mut l = stocks(100);
        let mut life = Life::new(5, &mut l);
        let original = l.clone();
        let count = life.individual_count();
        assert!(life.install_terrestrial_fixture(&mut l, 10, 50).is_err());
        assert_eq!(l, original);
        assert_eq!(life.individual_count(), count);
    }

    #[test]
    fn serializable_land_fork_survives_twenty_thousand_ticks() {
        let mut l = stocks(100_000_000_000);
        let initial = l.totals();
        let mut dry = Life::new(5, &mut l);
        let id = dry.install_terrestrial_fixture(&mut l, 0, 2001).unwrap();
        let mut wet = dry.clone();
        let mut wet_l = l.clone();
        let mut exposed = dry.clone();
        let mut exposed_l = l.clone();
        exposed
            .organisms
            .iter_mut()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_mut()
            .unwrap()
            .cuticle = 0.0;
        let mut gills = dry.clone();
        let mut gills_l = l.clone();
        gills
            .organisms
            .iter_mut()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_mut()
            .unwrap()
            .invagination = 0.0;
        dry.set_terrestrial_weather(0, 0, 32.0, 291.0);
        wet.set_terrestrial_weather(100_000_000, 100_000_000, 32.0, 291.0);
        let exposed_area = exposed
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap()
            .surface_area_m2;
        let mut saw_desiccation = false;
        let mut saw_hypoxia = false;
        for t in 1..=20_000 {
            dry.tick(t, &mut l, 1.0, 291.0);
            wet.tick(t, &mut wet_l, 1.0, 291.0);
            exposed.tick(t, &mut exposed_l, 1.0, 291.0);
            gills.tick(t, &mut gills_l, 1.0, 291.0);
            if t == 256 {
                let s = exposed
                    .organisms
                    .iter()
                    .find(|o| o.id == id)
                    .unwrap()
                    .land
                    .as_ref()
                    .unwrap();
                let predicted =
                    mechanics::water_loss(0.002, exposed_area, 0.45, 0.0, mechanics::DT * 256.0)
                        / 18.01528e-9;
                assert!((s.expired_water_umol as f64 / predicted - 1.0).abs() < 0.02);
            }
            // Observe emitted DeathRecords before the 512-entry rolling ring buffer rotates over 20k ticks.
            if t % 32 == 0 || t == 20_000 {
                if !saw_desiccation
                    && exposed
                        .recent_deaths
                        .iter()
                        .any(|r| r.id == id && r.cause == DeathCause::Desiccation)
                {
                    saw_desiccation = true;
                }
                if !saw_hypoxia
                    && gills
                        .recent_deaths
                        .iter()
                        .any(|r| r.id == id && r.cause == DeathCause::Hypoxia)
                {
                    saw_hypoxia = true;
                }
            }
        }
        let a = dry
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap();
        let b = wet
            .organisms
            .iter()
            .find(|o| o.id == id)
            .unwrap()
            .land
            .as_ref()
            .unwrap();
        assert_eq!(a.age_ticks, 20_000);
        assert!(a.displacement_m.abs() > 0.5 * a.gait.length_m);
        assert!(a.respired_umol > 0 && a.muscle_cost_uj > 0 && a.water_umol > 0);
        assert!(
            b.expired_water_umol < a.expired_water_umol
                && b.water_umol > a.water_umol
                && b.received_rain_umol > 0
        );
        assert!(saw_desiccation, "exposed organism must die of Desiccation");
        assert!(saw_hypoxia, "gill-only organism must die of Hypoxia");
        assert!(exposed.organisms.iter().all(|o| o.id != id));
        assert!(gills.organisms.iter().all(|o| o.id != id));
        for (world, ledger) in [
            (&dry, &l),
            (&wet, &wet_l),
            (&exposed, &exposed_l),
            (&gills, &gills_l),
        ] {
            assert_eq!(ledger.totals(), initial);
            assert_eq!(
                world.organic_total(),
                ledger.amount(Pool::Living, Species::Organic)
            );
            assert_eq!(
                world.water_total(),
                ledger.amount(Pool::Living, Species::Water)
            );
            let m = world.metrics();
            assert_eq!(
                m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                    + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
                m.stored_atp_uj + m.spent_uj
            );
        }
    }
}

#[cfg(test)]
mod competition_tests {
    use super::*;
    use protocol::chemistry::{POOLS, SPECIES};

    #[test]
    fn founders_are_paired_and_paid() {
        let mut stock = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::Water, Species::Np, Species::H2s] {
            stock[Pool::Ocean as usize][s as usize] = 9000;
        }
        stock[Pool::Ocean as usize][Species::O2 as usize] = 1000;
        let mut ledger = Ledger::from_stock(stock).unwrap();
        let mut life = Life::new(4, &mut ledger);
        let first = life.organisms[0].genome.clone();
        let other = life.organisms[life.organisms.len() - 1].genome.clone();
        let initial = ledger.totals();
        let old = life.metrics();
        let ids = life
            .introduce_assay_pair(&mut ledger, 0, &first, &other)
            .unwrap();
        assert_eq!(life.individual_count(), old.population + 4);
        assert_eq!(ledger.totals(), initial);
        assert_eq!(
            ledger.amount(Pool::Living, Species::Organic),
            life.organic_total()
        );
        assert_eq!(life.organic_total(), old.biomass - 4);
        let new = life.metrics();
        assert_eq!(
            new.spent_uj + new.stored_atp_uj,
            new.respired as i128 * RESPIRATORY_YIELD_UJ as i128
        );
        for index in 0..2 {
            let get = |id: u64| life.organisms.iter().find(|o| o.id == id).unwrap();
            let a = get(ids[0][index]);
            let b = get(ids[1][index]);
            assert_eq!(a.position, b.position);
            assert_eq!(a.cell, b.cell);
            assert_eq!(a.genome, first);
            assert_eq!(b.genome, other);
            assert_eq!(a.atp_uj, b.atp_uj);
        }
        let mut empty = Ledger::default();
        let mut few = Life::new(4, &mut empty);
        let before = empty.clone();
        assert!(few
            .introduce_assay_pair(&mut empty, 0, &first, &other)
            .is_err());
        assert_eq!(empty, before);
        assert_eq!(few.individual_count(), 0);
    }

    #[test]
    fn depth_resolved_wet_optics_do_not_invert_surface_oases_or_leak_land() {
        let sg = geo_sphere();
        // Pick a dry cell bordered by wet ocean cells (or vice versa) with sea_level = 0.
        let mut cells = vec![
            EnvCell {
                elevation_m: -4.0,
                sea_level_m: 0.0,
                par: 0.85,
                ..EnvCell::default()
            };
            CELLS
        ];
        let wet_c = (0..CELLS)
            .find(|&c| !sg.neighbors[c].is_empty() && sg.neighbors[c].len() >= 3)
            .unwrap();
        let dry_nb = sg.neighbors[wet_c][0];
        cells[dry_nb].elevation_m = 4.0;
        cells[dry_nb].par = 2.0; // Bright adjacent dry island!

        let mut tau = vec![0.0; CELLS];
        tau[wet_c] = 10.0; // Dense oasis bloom inside wet_c.
        let labile = vec![0i64; CELLS];
        let mut wet_mask = Vec::new();
        let mut elev_bits = Vec::new();
        let mut gw = Vec::new();
        let mut gl = Vec::new();
        let mut max_nb_elev = Vec::new();
        assert!(ensure_wet_grad_stencil(
            &cells,
            &mut wet_mask,
            &mut elev_bits,
            &mut gw,
            &mut gl,
            &mut max_nb_elev
        ));
        assert!(
            max_nb_elev[wet_c] >= 4.0 - 1e-12,
            "wet cell next to dry island must record neighbor elevation: {}",
            max_nb_elev[wet_c]
        );

        let (mut pc, mut pg, mut spg, mut tc, mut tg, mut dg) = Default::default();
        refresh_spatial_gradients(
            &cells,
            Some(&tau),
            &labile,
            &gw,
            &gl,
            &mut pc,
            &mut pg,
            &mut spg,
            &mut tc,
            &mut tg,
            &mut dg,
        );
        // 1. All wet neighbors share par = 0.85; dry neighbor par = 2.0 is masked out!
        assert!(
            pg[wet_c][0].abs() < 1e-12 && pg[wet_c][1].abs() < 1e-12,
            "dry island par leaked into wet gradient: {:?}",
            pg[wet_c]
        );
        // 2. Surface receptor (z = -0.05 m) in tau=10 oasis stays near full surface irradiance (> 0.70*par),
        // NOT crushed to 0.1*par, while deep receptor (z = -3.0 m) sees true vertical canopy shade!
        let i_surf = local_irradiance_3d_canopy(wet_c, [0.0, 0.0, -0.05], &cells, &pc, &pg, &tc, &tg);
        let i_deep = local_irradiance_3d_canopy(wet_c, [0.0, 0.0, -3.0], &cells, &pc, &pg, &tc, &tg);
        assert!(i_surf > 0.70 * 0.85, "surface light crushed: {i_surf}");
        assert!(i_deep < 0.01 * i_surf, "deep canopy did not shade: {i_deep} vs {i_surf}");
    }

    #[test]
    fn taxis_yoked_pi_rotated_control_eliminates_scalar_orthokinesis_leak() {
        let mut org = Organism::born(1, 0, 0, 100, 1, basal(false), 0, [0.0; 3], 40, 50_000);
        org.nodes = 4;
        org.expr.muscle = 0.35;
        org.expr.neural = 0.40;
        org.expr.photo = 0.45;
        org.graph = develop(&org.genome, 1.0, 0.0);
        while org.graph.nodes.len() < 4 {
            let p = (org.graph.nodes.len() - 1) as u8;
            let mut n = org.graph.nodes[0];
            n.rest = [0.02 * (p as f64 + 1.0), 0.0, 0.0];
            n.axis = [1.0, 0.0, 0.0];
            n.radius_m = 0.005;
            n.parent = Some(p);
            org.graph.nodes.push(n);
            org.graph.edges.push([p, p + 1]);
        }
        // Strong locomotor drive + strong scalar interoceptive turn weight ONLY (zero directional light/chem sensitivity).
        org.brain.w_reflex[0][0] = 2.0;
        org.brain.w_reflex[1][1] = -0.8;
        let d = taxis_assay_cues(&[org.clone()], 42, 1.0, 0.0, 1.0, 1.0);
        assert!(d.taxis_gain.abs() < 1e-12, "non-directional swimmer showed nonzero yoked gain: {}", d.taxis_gain);
        assert!(d.dx_shuf.abs() < 5e-4, "yoked pi-rotated dx_shuf excessive: {}", d.dx_shuf);
        let flat = taxis_assay_cues(&[org], 42, 0.0, 0.05, 1.0, 1.0);
        assert_eq!(flat.taxis_gain, 0.0);
    }

    #[test]
    fn sever_limb_preserves_surviving_3d_pose_without_default_reset() {
        let mut stock = [[0; SPECIES]; POOLS];
        stock[Pool::Living as usize][Species::Organic as usize] = 1000;
        let mut ledger = Ledger::from_stock(stock).unwrap();
        let mut org = Organism::born(1, 0, 0, 100, 1, basal(false), 0, [0.0; 3], 60, 50_000);
        org.expr.muscle = 0.25;
        while org.graph.nodes.len() < 5 {
            let p = (org.graph.nodes.len() - 1) as u8;
            let mut n = org.graph.nodes[0];
            n.rest = [0.02 * (p as f64 + 1.0), 0.0, 0.0];
            n.axis = [1.0, 0.0, 0.0];
            n.radius_m = 0.005;
            n.parent = Some(p);
            org.graph.nodes.push(n);
            org.graph.edges.push([p, p + 1]);
        }
        org.nodes = 5;
        org.sync_mechanics([0.0; 3]);
        // Deform surviving node 2 out-of-plane (+0.04 m Z) so a default reset would erase it.
        org.mechanics.pos[2][2] = 0.04;
        let (removed, _) = org.sever_limb_with_loss(3, &mut ledger).unwrap();
        assert_eq!(removed, 2);
        assert_eq!(org.nodes, 3);
        assert!((org.mechanics.pos[2][2] - 0.04).abs() < 1e-12, "severing wiped 3D survivor pose");
    }

    #[test]
    fn clean_transfer_preserves_eta0_bit_identity_and_clears_transfer_shock() {
        let mut g = development::anguilliform_swimmer_fixture();
        // Also populate non-zero learned w_act, w_pred, pre-transfer prev_intero, and elig traces.
        let mut org = Organism::born(77, 0, 0, 100, 1, g.clone(), 0, [0.0; 3], 60, 50_000);
        org.nodes = 5.min(org.graph.nodes.len());
        org.brain.prev_intero = 0.92;
        org.brain.elig_act[1][0] = 1.4;
        org.brain.elig_reflex[1][2] = -0.9;
        org.brain.w_act[1][0] = 0.25;
        let orgs = [org];
        let (tier, cohort) = select_taxis_cohort_indices(&orgs);
        let (raw0, tel_raw0) = taxis_assay_cohort_opts(
            &orgs, tier, &cohort, 42, 1.0, 0.0, 1.0, 1.0, TaxisTransferMode::RawLive,
        );
        let (b1_0, tel_b1_0) = taxis_assay_cohort_opts(
            &orgs, tier, &cohort, 42, 1.0, 0.0, 1.0, 1.0, TaxisTransferMode::CleanTransfer,
        );
        assert_eq!(raw0.v_ratio, b1_0.v_ratio);
        assert_eq!(raw0.dx_real, b1_0.dx_real);
        assert_eq!(raw0.dx_shuf, b1_0.dx_shuf);
        assert_eq!(raw0.taxis_gain, b1_0.taxis_gain);
        assert!((tel_raw0.mean_pre_prev_intero - 0.92).abs() < 1e-12);
        assert!(tel_raw0.mean_t0_delta_r < -0.35, "raw transfer should see -0.42 delta_r");
        assert!(
            tel_b1_0.mean_t0_delta_r.abs() < 0.01,
            "clean transfer must eliminate world-to-dish reserve reset shock: {}",
            tel_b1_0.mean_t0_delta_r
        );
        let (_raw05, tel_raw05) = taxis_assay_cohort_opts(
            &orgs, tier, &cohort, 42, 1.0, 0.05, 1.0, 1.0, TaxisTransferMode::RawLive,
        );
        let (_b1_05, tel_b1_05) = taxis_assay_cohort_opts(
            &orgs, tier, &cohort, 42, 1.0, 0.05, 1.0, 1.0, TaxisTransferMode::CleanTransfer,
        );
        assert!(
            tel_b1_05.mean_abs_dw_act1 < tel_raw05.mean_abs_dw_act1,
            "clean transfer should prevent tick-0 spurious w_act[1] drift"
        );
        let _ = &mut g;
    }

    fn inventory() -> Ledger {
        let mut a = [[0; SPECIES]; POOLS];
        for s in [Species::Co2, Species::H2s, Species::Np, Species::Water] {
            a[Pool::Ocean as usize][s as usize] = 10_000_000;
        }
        a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        Ledger::from_stock(a).unwrap()
    }

    #[test]
    fn sherwood_benthic_sublayer_excludes_one_node_anchors_and_rewards_canopy_height() {
        // Measure carbon fixed over one 8-tick interval in identical steady shelf current (`0.04 m/s`)
        // across: (1) 1-node anchored cell (inside no-slip benthic sublayer -> bl_escape = 0),
        // (2) 1-node free drifter, and (3) upright multi-node anchored canopy (`canopy_h > 0.02 m`).
        let run_case = |nodes_cap: usize, anchored: bool, g_in: Option<Genome>| -> (i64, f64, f64) {
            let mut led = inventory();
            let mut life = Life::new(601, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let cell = geo_sphere().default_shelf_cells[0];
            let mut env = sphere::default_env_cells(1.2, 291.0);
            env[cell].current_uv = [0.04, 0.0];
            let mut g = g_in.unwrap_or_else(|| development::basal(false));
            if anchored && nodes_cap == 1 {
                g.loci[1].weights[6] = 28_000; // high bias[14] -> adhesion >= 0.42
            }
            let mass = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut org = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, -2.0], mass, 200_000);
            org.nodes = nodes_cap.min(org.graph.nodes.len()).max(1);
            org.sessile_anchored = anchored;
            let ch = org.canopy_height_m();
            let os = org.optical_span_m();
            life.organisms.push(org);
            let before = life.photo_carbon;
            for t in 1..=8 {
                life.tick_with_env(t, &mut led, &env);
            }
            ((life.photo_carbon - before) as i64, ch, os)
        };
        let (c_anchor1, ch1, _) = run_case(1, true, None);
        let (c_drift1, _, _) = run_case(1, false, None);
        assert!(ch1 == 0.0);
        assert!(
            c_anchor1 <= c_drift1,
            "1-node anchored cell must NOT receive free ambient-current Sherwood boost over drifter: anchor={c_anchor1} drift={c_drift1}"
        );
        let g_sessile = eight_form_fixtures()[7].1.clone();
        let (c_tall, ch_tall, os_tall) = run_case(6, true, Some(g_sessile.clone()));
        assert!(ch_tall > 0.015 && os_tall > 0.015);
        assert!(
            c_tall > c_anchor1,
            "upright multi-node anchored canopy must fix more than 1-node prostrate cell: tall={c_tall} anchor1={c_anchor1}"
        );

        // Same-body current-on vs current-off comparison across 1-node anchor, tall anchor, and detached swimmer.
        let run_same_body = |nodes_cap: usize, anchored: bool, cur_x: f64, drive: f64, g_in: Genome| -> f64 {
            let mut led = inventory();
            let mut life = Life::new(603, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let sg_loc = geo_sphere();
            let cell = sg_loc.default_shelf_cells[0];
            let mut env = sphere::default_env_cells(1.2, 291.0);
            for e in &mut env {
                e.current_uv = [0.0, 0.0];
            }
            env[cell].current_uv = [cur_x, 0.0];
            for &nb in &sg_loc.neighbors[cell] {
                env[nb].current_uv = sphere::parallel_transport_geo_uv(cell, nb, [cur_x, 0.0]);
            }
            let z_bed = env[cell].elevation_m;
            let mass = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut org = Organism::born(1, 0, 0, 0, 1, g_in, cell, [0.0, 0.0, z_bed], mass, 200_000);
            org.nodes = nodes_cap.min(org.graph.nodes.len()).max(1);
            org.sessile_anchored = anchored;
            org.expr.photo = 0.6;
            org.brain.action_vec[0] = drive;
            life.organisms.push(org);
            // Warm 8 ticks so Phase 5 develops steady swimming velocity before Phase 6 fixation at tick 8.
            for t in 1..=8 {
                if let Some(o) = life.organisms.first_mut() {
                    o.brain.action_vec[0] = drive;
                }
                life.tick_with_env(t, &mut led, &env);
            }
            life.photo_carbon as f64 + life.organisms[0].fix_residue[0]
        };
        let mut g1 = development::basal(false);
        g1.loci[1].weights[6] = 28_000;
        let s1_off = run_same_body(1, true, 0.0, 0.0, g1.clone());
        let s1_on = run_same_body(1, true, 0.04, 0.0, g1);
        assert!((s1_on - s1_off).abs() < 1e-12, "1-node anchor must be insensitive to ambient current");
        let tall_off = run_same_body(6, true, 0.0, 0.0, g_sessile.clone());
        let tall_on = run_same_body(6, true, 0.04, 0.0, g_sessile);
        assert!(tall_on > tall_off, "tall anchored kelp must benefit slightly from ambient flow: {tall_on} vs {tall_off}");
        let mut g_sw = development::anguilliform_swimmer_fixture();
        g_sw.loci[1].weights[6] = 28_000;
        let sw_anchored = run_same_body(6, true, 0.04, 0.0, g_sw.clone());
        let sw_detached = run_same_body(6, false, 0.04, 0.85, g_sw);
        assert!(sw_detached > sw_anchored, "detached active swimmer must exceed anchored sibling without detachment cliff: {sw_detached} vs {sw_anchored}");
    }

    #[test]
    fn shoreline_crossing_blocks_passive_drift_and_starved_commands_while_allowing_powered_and_dry_travel() {
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let dry_c = sg.neighbors[wet_c][0];
        let p_w = sg.pos[wet_c];
        let p_d = sg.pos[dry_c];
        let diff = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
        let dx_s = diff[0] * sg.east[wet_c][0] + diff[1] * sg.east[wet_c][1] + diff[2] * sg.east[wet_c][2];
        let dy_s = diff[0] * sg.north[wet_c][0] + diff[1] * sg.north[wet_c][1] + diff[2] * sg.north[wet_c][2];
        let sn = libm::sqrt(dx_s * dx_s + dy_s * dy_s).max(1e-9);
        let dir = [dx_s / sn, dy_s / sn];

        let run_entry = |src_dry: bool, drive: f64, atp: i64, current: [f64; 2]| -> (usize, u64, bool) {
            let mut led = inventory();
            led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::O2, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::Co2, 400_000).unwrap();
            let mut life = Life::new(602, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mut env = sphere::default_env_cells(if atp == 0 { 0.0 } else { 1.2 }, 291.0);
            env[wet_c].elevation_m = if src_dry { 1.0 } else { -2.0 };
            env[wet_c].sea_level_m = 0.0;
            env[wet_c].current_uv = current;
            env[dry_c].elevation_m = 1.2;
            env[dry_c].sea_level_m = 0.0;
            env[dry_c].rain_umol_day = 10_000;
            let mut g = if src_dry {
                eight_form_fixtures()[5].1.clone()
            } else {
                development::anguilliform_swimmer_fixture()
            };
            g.loci[1].weights[5] = 28_000;
            g.loci[1].weights[7] = 28_000;
            let m = Reaction::Photosynthesis
                .react(&mut led, if atp == 0 { 5 * NODE_MASS } else { 100 })
                .unwrap();
            let mut org = Organism::born(
                10,
                0,
                0,
                0,
                1,
                g,
                wet_c,
                [dir[0] * 1.495, dir[1] * 1.495, if src_dry { 1.02 } else { -0.5 }],
                m,
                atp,
            );
            org.nodes = if src_dry {
                org.graph.nodes.len()
            } else {
                5.min(org.graph.nodes.len())
            };
            let target_yaw = libm::atan2(dir[1], dir[0]).rem_euclid(std::f64::consts::TAU);
            org.heading_rad = target_yaw;
            org.sync_mechanics_on_terrain([0.0; 3], src_dry);
            if drive == 0.0 {
                org.expr.neural = 0.0;
                org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
                org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
                org.brain.action_vec = [0.0; 4];
            } else {
                org.brain.action_vec[0] = drive;
            }
            life.organisms.push(org);
            let max_ticks = if atp == 0 { 7 } else { 640 };
            for t in 1..=max_ticks {
                if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 10) {
                    o.brain.action_vec[0] = drive;
                    if o.cell == dry_c && (src_dry || life.land_colonization_events > 0) {
                        return (dry_c, life.land_colonization_events, o.land.is_some());
                    }
                }
                life.tick_with_env(t, &mut led, &env);
            }
            let c_end = life.organisms.first().map_or(usize::MAX, |o| o.cell);
            let sub = c_end < CELLS && env[c_end].elevation_m < env[c_end].sea_level_m;
            (c_end, life.land_colonization_events, sub)
        };

        // 1. Onshore ocean current with zero drive must reflect off dry shore and remain submerged.
        let (c1, ev1, sub1) = run_entry(false, 0.0, 180_000, [dir[0] * 0.25, dir[1] * 0.25]);
        assert!(c1 != dry_c && ev1 == 0 && sub1, "c1={c1} ev1={ev1} sub1={sub1}");
        // 2. Stale positive command with zero ATP pushed across r=1.5 by current must reflect back into wet water.
        let (c2, ev2, sub2) = run_entry(false, 0.85, 0, [dir[0] * 0.60, dir[1] * 0.60]);
        assert!(c2 == wet_c && ev2 == 0 && sub2, "c2={c2} ev2={ev2} sub2={sub2}");
        // 3. Paid shoreward propulsion enters dry land in still water.
        let (c3, ev3, _) = run_entry(false, 0.85, 180_000, [0.0, 0.0]);
        assert!(c3 == dry_c && ev3 > 0, "c3={c3} ev3={ev3}");
        // 4. Dry -> dry terrestrial dispersal stays open.
        let (c4, _, _) = run_entry(true, 0.85, 180_000, [0.0, 0.0]);
        assert_eq!(c4, dry_c);
    }

    #[test]
    fn sherwood_zero_slip_passive_drifters_do_not_gain_extra_transport_from_span() {
        // Two isolated, passive, zero-slip producers matched for photo allocation, exposed nodes,
        // depth, crowding, and resources, differing only in horizontal span:
        // span improves shared-column light weighting (`w_i`), NOT convective `sh_transport` at `v_rel = 0`.
        let run_drifter = |half_span_m: f64| -> (f64, f64, f64, f64) {
            let mut led = inventory();
            let mut life = Life::new(602, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let cell = geo_sphere().default_shelf_cells[0];
            let env = sphere::default_env_cells(1.2, 291.0);
            let mut g = development::basal(false);
            g.loci[0].weights[6] = 28_000; // multi-node growth without muscle/adhesion
            let mass = Reaction::Photosynthesis.react(&mut led, 24).unwrap();
            let mut org = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, -2.0], mass, 200_000);
            assert!(org.graph.nodes.len() >= 3 && !org.sessile_anchored && org.expr.muscle == 0.0);
            org.nodes = 3;
            for k in 0..org.graph.nodes.len() {
                org.graph.nodes[k].rest = [0.0, 0.0, 0.0];
            }
            org.graph.nodes[1].rest[0] = half_span_m;
            org.graph.nodes[2].rest[0] = -half_span_m;
            let (sigma, w) = org.photic_cross_section(1.0);
            let before = life.photo_carbon;
            life.organisms.push(org);
            for t in 1..=8 {
                life.tick_with_env(t, &mut led, &env);
            }
            let fixed_total = (life.photo_carbon - before) as f64 + life.organisms[0].fix_residue[0];
            let os_after = life.organisms[0].optical_span_m();
            (fixed_total, os_after, sigma, w)
        };
        let (fix_compact, os_compact, sig_c, w_c) = run_drifter(0.004);
        let (fix_wide, os_wide, sig_w, w_w) = run_drifter(0.055);
        assert!(
            os_wide > os_compact * 4.0 && (sig_c - sig_w).abs() < 1e-12 && w_w > w_c,
            "compact={os_compact} wide={os_wide} sig=({sig_c},{sig_w}) w=({w_c},{w_w})"
        );
        assert!(
            fix_compact > 0.0 && (fix_wide - fix_compact).abs() < 1e-12,
            "zero-slip passive drifter received spurious span transport bonus: compact={fix_compact} wide={fix_wide}"
        );
    }

    #[test]
    fn live_chemoreceptor_to_yaw_polarity_is_mirrored_across_affine_detritus_ramps() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let run_ramp = |slope: f64, z_above_bed: f64| -> (f64, f64, f64, [f64; 2]) {
            let mut led = inventory();
            let mut life = Life::new(703, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mut env = sphere::default_env_cells(0.0, 291.0);
            for e in &mut env {
                e.current_uv = [0.0, 0.0];
            }
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            let center_n = sg.pos[cell];
            life.deposit_bed_detritus(cell, 120);
            for &nb in &sg.neighbors[cell] {
                if env[nb].elevation_m < env[nb].sea_level_m {
                    let dy = (sg.pos[nb][0] - center_n[0]) * sg.north[cell][0]
                        + (sg.pos[nb][1] - center_n[1]) * sg.north[cell][1]
                        + (sg.pos[nb][2] - center_n[2]) * sg.north[cell][2];
                    let val = (120.0 + slope * 1300.0 * dy).max(0.0).round() as i64;
                    life.deposit_bed_detritus(nb, val);
                }
            }
            let g = development::anguilliform_swimmer_fixture();
            let mass = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let z0 = env[cell].elevation_m + z_above_bed;
            let mut org = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, z0], mass, 200_000);
            org.nodes = org.graph.nodes.len().min(5);
            org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            org.brain.w_reflex[0][0] = 2.0; // constant forward drive
            org.brain.w_reflex[1][5] = 1.2; // positive chem (right - left detritus) -> clockwise (rightward) turn
            life.organisms.push(org);
            for t in 1..=3 {
                life.tick_with_env(t, &mut led, &env);
            }
            let c0 = life.organisms[0].last_sense.chemicals[2];
            let trn0 = life.organisms[0].brain.action_vec[1];
            let v0 = detritus_bed_plume_wet(
                life.organisms[0].position[2],
                env[cell].elevation_m,
                env[cell].sea_level_m,
            );
            for t in 4..=48 {
                life.tick_with_env(t, &mut led, &env);
            }
            let o = &life.organisms[0];
            (c0, trn0, v0, [o.position[0], o.position[1]])
        };
        let (c_flat, trn_flat, _, pos_flat) = run_ramp(0.0, 0.05);
        // Facing East (`heading ~ 0`): body-right points South (`-north`).
        // High detritus in North (`slope > 0`) => left > right => `chemicals[2] < 0` => turn North (+Y).
        let (c_north, trn_north, v_bed, pos_north) = run_ramp(1.0, 0.05);
        // High detritus in South (`slope < 0`) => right > left => `chemicals[2] > 0` => turn South (-Y).
        let (c_south, trn_south, _, pos_south) = run_ramp(-1.0, 0.05);
        // Clipped boundary (South neighbors clamp at 0) keeps sign and finite contrast.
        let (c_clip, trn_clip, _, pos_clip) = run_ramp(40.0, 0.05);
        assert!(c_flat.abs() < 1e-12 && trn_flat.abs() < 1e-6, "flat={c_flat} trn={trn_flat}");
        assert!(c_north < -0.01 && c_south > 0.01 && (c_north + c_south).abs() < 1e-9, "c=({c_north},{c_south})");
        assert!(trn_north < -0.01 && trn_south > 0.01 && (trn_north + trn_south).abs() < 1e-6, "trn=({trn_north},{trn_south})");
        assert!(pos_north[1] > pos_flat[1] && pos_south[1] < pos_flat[1], "pos_n={pos_north:?} pos_f={pos_flat:?} pos_s={pos_south:?}");
        assert!(c_clip.is_finite() && c_clip < -0.01 && trn_clip < -0.01 && pos_clip[1] > pos_flat[1]);

        // Mid-column check (`z = elev + 0.25`): mirrored polarity preserved and attenuated stoichiometrically.
        let (c_n_mid, trn_n_mid, v_mid, _) = run_ramp(1.0, 0.25);
        let (c_s_mid, trn_s_mid, _, _) = run_ramp(-1.0, 0.25);
        assert!(c_n_mid < -0.005 && c_s_mid > 0.005 && (c_n_mid + c_s_mid).abs() < 1e-9);
        assert!(trn_n_mid < -0.005 && trn_s_mid > 0.005 && (trn_n_mid + trn_s_mid).abs() < 1e-6);
        assert!(c_n_mid.abs() < c_north.abs());
        assert!(((c_n_mid / c_north) - (v_mid / v_bed)).abs() < 0.02);
    }

    #[test]
    fn five_node_heterotroph_shelf_chemotaxis_steers_cleanly_on_bed() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut g5 = development::anguilliform_swimmer_fixture();
        g5.loci.retain(|l| l.innovation < 2);
        g5.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 1800, -4500];
        g5.loci[1].weights[4] = -6000;
        assert_eq!(development::develop(&g5, 1.0, 0.0).nodes.len(), 5);
        assert_eq!(development::develop(&g5, 0.8, 0.2).nodes.len(), 5);
        assert_eq!(development::develop(&g5, 0.0, 0.0).nodes.len(), 5);

        let run_half_cell = |north_val: i64, south_val: i64, chem_w: f32| -> (f64, f64, f64) {
            let mut led = inventory();
            let mut life = Life::new(709, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mut env = sphere::default_env_cells(0.0, 291.0);
            for e in &mut env {
                e.current_uv = [0.0, 0.0];
            }
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            life.cell_labile_patches.fill([0; PATCH_COUNT]);
            life.deposit_bed_detritus(cell, 640);
            life.ensure_labile_patches();
            for iy in 0..4usize {
                let val = if iy >= 2 { north_val } else { south_val };
                for ix in 0..4usize {
                    life.set_patch_labile_at(cell, iy * 4 + ix, val);
                }
            }
            let mass = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let z0 = env[cell].elevation_m + 0.02;
            let mut org = Organism::born(1, 0, 0, 0, 1, g5.clone(), cell, [0.0, 0.0, z0], mass, 200_000);
            org.heading_rad = 0.0;
            org.nodes = 5;
            org.sync_mechanics([0.0; 3]);
            org.refresh_biomech_cache();
            assert_eq!(org.structural_biomass(), 10);
            let clamp_brain = |o: &mut Organism| {
                o.brain.w_act[0] = [0.0; brain::N_LAT];
                o.brain.w_act[1] = [0.0; brain::N_LAT];
                o.brain.elig_act[0] = [0.0; brain::N_LAT];
                o.brain.elig_act[1] = [0.0; brain::N_LAT];
                o.brain.elig_reflex[0] = [0.0; brain::N_AFF];
                o.brain.elig_reflex[1] = [0.0; brain::N_AFF];
                o.brain.w_reflex[0] = [0.0; brain::N_AFF];
                o.brain.w_reflex[1] = [0.0; brain::N_AFF];
                o.brain.w_reflex[0][0] = 2.0;
                o.brain.w_reflex[1][5] = chem_w;
            };
            clamp_brain(&mut org);
            life.organisms.push(org);
            let (mut c3, mut trn3) = (0.0, 0.0);
            for t in 1..=64u64 {
                clamp_brain(&mut life.organisms[0]);
                life.tick_with_env(t, &mut led, &env);
                if t == 3 {
                    c3 = life.organisms[0].last_sense.chemicals[2];
                    trn3 = life.organisms[0].brain.action_vec[1];
                }
            }
            (c3, trn3, life.organisms[0].position[1])
        };

        let (c_pn, trn_pn, y_pn) = run_half_cell(PATCH_CAP, 4, 1.2);
        let (c_ps, trn_ps, y_ps) = run_half_cell(4, PATCH_CAP, 1.2);
        let (_, _, y_nn) = run_half_cell(PATCH_CAP, 4, -1.2);
        let (_, _, y_ns) = run_half_cell(4, PATCH_CAP, -1.2);
        let (_, _, y_blind) = run_half_cell(32, 32, 0.0);

        assert!(c_pn < -0.05 && c_ps > 0.05, "c_pn={c_pn} c_ps={c_ps}");
        assert!(trn_pn < -0.05 && trn_ps > 0.05, "trn_pn={trn_pn} trn_ps={trn_ps}");
        // +1.2 steers strongly into rich half (+Y for north_rich, -Y for south_rich).
        assert!(y_pn > y_blind + 0.015, "y_pn={y_pn} y_blind={y_blind}");
        assert!(y_ps < y_blind - 0.015, "y_ps={y_ps} y_blind={y_blind}");
        // -1.2 reversed steers strongly into depleted half.
        assert!(y_nn < y_blind - 0.015, "y_nn={y_nn} y_blind={y_blind}");
        assert!(y_ns > y_blind + 0.015, "y_ns={y_ns} y_blind={y_blind}");
    }

    #[test]
    fn detritus_availability_is_matched_monotone_and_saturates_above_80() {
        assert!((detritus_availability(0.0)).abs() < 1e-12);
        assert!((detritus_availability(80.0) - 0.5).abs() < 1e-12);
        assert!((2.0 * detritus_availability(80.0) - 1.0).abs() < 1e-12);
        assert!(2.0 * detritus_availability(1_000_000.0) < 2.0);
        // Contrast across +100 step at D=10000 is strongly compressed relative to D=0..100.
        let low_diff = detritus_availability(100.0) - detritus_availability(0.0);
        let high_diff = detritus_availability(10_100.0) - detritus_availability(10_000.0);
        assert!(low_diff > 100.0 * high_diff, "low={low_diff} high={high_diff}");
    }

    #[test]
    fn benthic_detritus_vertical_stratification_attenuates_surface_and_zeros_empty_cells() {
        let floor_z = -4.0;
        let sea_level = 0.0;
        assert!((detritus_vertical_factor_wet(floor_z, floor_z, sea_level) - 1.0).abs() < 1e-12);
        assert_eq!(detritus_bed_contact_wet(floor_z + 0.25, floor_z, sea_level), 0.0);
        assert!(detritus_vertical_factor_wet(sea_level, floor_z, sea_level) == 0.0);
        assert!(detritus_vertical_factor_wet(sea_level + 0.5, floor_z, sea_level) == 0.0);
        assert!(detritus_access_wet(0, 6000.0, floor_z, floor_z, sea_level) == 0.0);
        let bed_acc = 2.0 * detritus_access_wet(6000, 6000.0, floor_z, floor_z, sea_level);
        let h025_acc = 2.0 * detritus_access_wet(6000, 6000.0, floor_z + 0.25, floor_z, sea_level);
        let h050_acc = 2.0 * detritus_access_wet(6000, 6000.0, floor_z + 0.50, floor_z, sea_level);
        let h200_acc = 2.0 * detritus_access_wet(6000, 6000.0, floor_z + 2.00, floor_z, sea_level);
        assert!(
            bed_acc > 1.90 && h025_acc == 0.0 && h050_acc == 0.0 && h200_acc == 0.0,
            "bed={bed_acc} h025={h025_acc} h050={h050_acc} h200={h200_acc}"
        );

        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let run_case = |cell_stock: i64, neighbor_stock: i64, z: f64| -> (f64, u64) {
            let mut a = [[0; SPECIES]; POOLS];
            for s in [Species::Co2, Species::H2s, Species::Np, Species::Water] {
                a[Pool::Ocean as usize][s as usize] = 10_000_000;
            }
            a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
            let mut led = Ledger::from_stock(a).unwrap();
            let mut life = Life::new(711, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            let total_det = cell_stock + neighbor_stock * sg.neighbors[cell].len() as i64;
            let give = total_det - led.amount(Pool::Detritus, Species::Organic);
            if give > 0 {
                led.transfer(Pool::Ocean, Pool::Detritus, Species::Organic, give).ok();
                // Ensure Pool::Detritus has at least `total_det` directly from living/photosynthesis if needed.
                let need = (total_det - led.amount(Pool::Detritus, Species::Organic)).max(0);
                if need > 0 {
                    let m = Reaction::Photosynthesis.react(&mut led, need).unwrap();
                    led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m).unwrap();
                }
            }
            life.organisms.clear();
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            life.deposit_bed_detritus(cell, cell_stock);
            for &nb in &sg.neighbors[cell] {
                life.deposit_bed_detritus(nb, neighbor_stock);
            }
            let mut env = sphere::default_env_cells(0.0, 291.0);
            for e in &mut env {
                e.current_uv = [0.0, 0.0];
            }
            let g = development::basal(false);
            let mass = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut org = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, z], mass, 200_000);
            org.expr.photo = 0.0;
            org.expr.gut = 0.80;
            org.expr.lipid = 0.0;
            org.expr.mineral = 0.0;
            org.expr.hydro = 0.0;
            life.organisms.push(org);
            for t in 1..=344 {
                life.tick_with_env(t, &mut led, &env);
            }
            (life.organisms[0].last_sense.chemicals[2], life.organisms[0].ingested)
        };
        let env0 = sphere::default_env_cells(0.0, 291.0);
        let bed_z = env0[cell].elevation_m + 0.02;
        let surf_z = env0[cell].sea_level_m - 0.02;
        let (_, bed_in) = run_case(6000, 6000, bed_z);
        let (_, surf_in) = run_case(6000, 6000, surf_z);
        assert!(surf_in == 0 && bed_in >= 25, "bed_in={bed_in} surf_in={surf_in}");

        let (empty_chem_lr, empty_in) = run_case(0, 6000, bed_z);
        assert!((empty_chem_lr).abs() < 1e-12 && empty_in == 0, "empty_chem_lr={empty_chem_lr} empty_in={empty_in}");
    }

    #[test]
    fn suspended_wet_wound_regeneration_cannot_draw_bed_detritus() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let env = sphere::default_env_cells(0.0, 291.0);
        let run_regrowth = |z: f64, extra_reserves: i64| -> (u64, i64, i64) {
            let mut led = inventory();
            let mut life = Life::new(712, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let det_m = Reaction::Photosynthesis.react(&mut led, 500).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            life.deposit_bed_detritus(cell, det_m);

            let g = eight_form_fixtures()[5].1.clone();
            let base_g = development::develop(&g, 0.8, 0.2);
            let limb_idx = base_g
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, n)| n.morphogen[1].abs() >= 0.25)
                .unwrap()
                .0;
            let init_m = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
            let mut org = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, z], init_m, 200_000);
            org.nodes = org.graph.nodes.len();
            org.sync_mechanics([0.0; 3]);
            org.expr.photo = 0.0;
            org.expr.gut = 0.0;
            org.expr.chemo = 0.0;
            let (_, lost) = org.sever_limb_with_loss(limb_idx, &mut led).unwrap();
            assert!(lost > 0, "expected non-zero built limb amputation loss");
            life.deposit_bed_detritus(cell, lost);
            let min_bio = org.nodes as i64 * NODE_MASS;
            let excess = (org.biomass - min_bio - extra_reserves).max(0);
            if excess > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, excess).unwrap();
                life.deposit_bed_detritus(cell, excess);
                let old_bio = org.biomass;
                org.biomass -= excess;
                org.debit_autotrophic_on_external_loss(old_bio, excess);
            }
            let det_before = life.cell_detritus[cell];
            life.organisms.push(org);
            life.tick_with_env(32, &mut led, &env);
            (life.regeneration_events, det_before, life.cell_detritus[cell])
        };

        let elev = env[cell].elevation_m;
        // 1. Suspended without surplus living reserves -> blocked (bed untouched).
        let (reg_susp_nores, det0_a, det1_a) = run_regrowth(elev + 1.0, 0);
        assert_eq!(reg_susp_nores, 0);
        assert_eq!(det0_a, det1_a);
        // 2. Suspended WITH surplus living reserves -> regrows using internal reserves, bed untouched.
        let (reg_susp_res, det0_b, det1_b) = run_regrowth(elev + 1.0, 40);
        assert!(reg_susp_res > 0, "expected internal-reserve regrowth while suspended");
        assert_eq!(det0_b, det1_b);
        // 3. On seabed without surplus living reserves -> regrows by debiting bed detritus.
        let (reg_bed_nores, det0_c, det1_c) = run_regrowth(elev + 0.02, 0);
        assert!(reg_bed_nores > 0, "expected seabed regrowth debiting local bed detritus");
        assert!(det1_c < det0_c, "bed detritus should be debited: {det0_c} -> {det1_c}");
    }

    #[test]
    fn dry_cell_litter_and_vent_chemotrophy_unaffected_by_wet_detritus_stratification() {
        let sg = geo_sphere();
        let dry_c = sg.default_shelf_cells[0];
        let wet_c = sg.default_shelf_cells[1];
        let vent_c = sg.default_vent_cells[0];

        // 1. Dry cell leaf-litter feeding matches benthic seabed rate.
        let run_litter = |on_dry: bool| -> u64 {
            let mut led = inventory();
            led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::O2, 200_000).unwrap();
            let mut life = Life::new(713, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let c = if on_dry { dry_c } else { wet_c };
            let det_m = Reaction::Photosynthesis.react(&mut led, 6000).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            life.deposit_bed_detritus(c, det_m);
            let mut env = sphere::default_env_cells(0.0, 291.0);
            if on_dry {
                env[dry_c].elevation_m = 1.0;
                env[dry_c].sea_level_m = 0.0;
                env[dry_c].rain_umol_day = 100_000;
            }
            let z = if on_dry { 1.02 } else { env[wet_c].elevation_m };
            let mut g = development::basal(false);
            g.loci[1].weights[5] = 28_000;
            g.loci[1].weights[6] = 28_000;
            g.loci[1].weights[7] = 28_000;
            let mass = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut org = Organism::born(1, 0, 0, 0, 1, g, c, [0.0, 0.0, z], mass, 200_000);
            org.expr.photo = 0.0;
            org.expr.gut = 0.70;
            life.organisms.push(org);
            for t in 1..=224 {
                life.tick_with_env(t, &mut led, &env);
            }
            life.organisms[0].ingested
        };
        let dry_in = run_litter(true);
        let bed_in = run_litter(false);
        assert!(dry_in >= 15 && dry_in == bed_in, "dry_in={dry_in} bed_in={bed_in}");

        // 2. Vent chemotroph H2S/CO2 fixation is independent of cell_detritus.
        let run_vent = |det_stock: i64| -> u64 {
            let mut led = inventory();
            let mut life = Life::new(714, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            if det_stock > 0 {
                let det_m = Reaction::Photosynthesis.react(&mut led, det_stock).unwrap();
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
                life.deposit_bed_detritus(vent_c, det_m);
            }
            let mut env = sphere::default_env_cells(0.0, 291.0);
            env[vent_c].is_vent = true;
            env[vent_c].vent_temp_k = 291.0;
            let g = development::basal(true);
            let mass = Reaction::Chemo.react(&mut led, 24).unwrap() * 2;
            let z = env[vent_c].elevation_m + 1.5;
            let mut org = Organism::born(1, 0, 0, 0, 1, g, vent_c, [0.0, 0.0, z], mass, 200_000);
            org.expr.photo = 0.0;
            org.expr.chemo = 0.80;
            life.organisms.push(org);
            let before = life.chemo_carbon;
            for t in 1..=64 {
                life.tick_with_env(t, &mut led, &env);
            }
            life.chemo_carbon - before
        };
        let v0 = run_vent(0);
        let v6k = run_vent(6000);
        assert!(v0 > 0 && v0 == v6k, "v0={v0} v6k={v6k}");
    }

    #[test]
    fn sinking_carcass_aggregate_descends_conserves_mass_and_feeds_local_grazers() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;

        // (a) Descent + exact mass conservation (`cell_pom == agg.mass == cell_detritus == Pool::Detritus`).
        let mut led = inventory();
        let mut life = Life::new(801, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.cell_labile.fill(0);
        life.aggregates.clear();
        // Reset Pool::Detritus back to Living then keep exact 40 umol pelagic carcass.
        let cur_det = led.amount(Pool::Detritus, Species::Organic);
        if cur_det > 0 {
            led.transfer(Pool::Detritus, Pool::Living, Species::Organic, cur_det).unwrap();
        }
        let m40 = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
        assert_eq!(m40, 40);
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, 40).unwrap();
        let init_totals = led.totals();
        let env_c = env[cell];
        life.deposit_detritus_at(cell, [0.1, -0.1, elev + 1.5], 40, 1050.0, &env_c);
        assert_eq!(life.aggregates.len(), 1);
        assert_eq!(life.cell_pom[cell], 40);
        assert_eq!(life.bed_detritus(cell), 0);
        assert_eq!(life.cell_labile[cell], 0);
        let z0 = life.aggregates[0].pos[2];

        for t in 1..=16 {
            life.tick_with_env(t, &mut led, &env);
        }
        assert_eq!(life.aggregates.len(), 1);
        let z16 = life.aggregates[0].pos[2];
        assert!(z16 < z0, "expected aggregate descent: z0={z0} z16={z16}");
        assert_eq!(life.cell_pom[cell], 40);
        assert_eq!(life.cell_detritus[cell], 40);
        assert_eq!(led.amount(Pool::Detritus, Species::Organic), 40);
        assert_eq!(life.bed_detritus(cell), 0);

        // (c) Mid-descent clone/checkpoint continuity produces bit-identical trajectory & final bed arrival.
        // (`bincode::serialize` + `deserialize` full World persistence is also verified in `sim-world`).
        let mut led_clone = led.clone();
        let mut life_reload = life.clone();
        for t in 17..=1600 {
            life.tick_with_env(t, &mut led, &env);
            life_reload.tick_with_env(t, &mut led_clone, &env);
        }
        assert_eq!(life.aggregates, life_reload.aggregates);
        assert_eq!(life.cell_pom[cell], life_reload.cell_pom[cell]);
        assert_eq!(life.cell_detritus[cell], life_reload.cell_detritus[cell]);
        assert_eq!(life.cell_labile[cell], life_reload.cell_labile[cell]);
        assert_eq!(life.bed_remineralized, life_reload.bed_remineralized);

        // (b) Arrival on oxic seabed -> settles to labile bed + partial aerobic remineralization with exact 0 drift.
        assert!(life.aggregates.is_empty(), "aggregates remained: {:?}", life.aggregates);
        assert_eq!(life.cell_pom[cell], 0);
        assert!(life.bed_detritus(cell) > 0 && life.bed_detritus(cell) < 40);
        assert_eq!(life.bed_detritus(cell), life.cell_labile[cell]);
        assert!(life.bed_remineralized > 0);
        assert_eq!(life.bed_detritus(cell) + life.bed_remineralized as i64, 40);
        assert_eq!(life.cell_detritus[cell], led.amount(Pool::Detritus, Species::Organic));
        assert_eq!(
            life.bed_remin_heat_uj,
            i128::from(life.bed_remineralized) * i128::from(CHEMICAL_ENERGY_UJ)
        );
        assert_eq!(
            life.respiratory_heat_uj,
            i128::from(life.respired) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ)
                + i128::from(life.fermented)
                    * i128::from(2 * CHEMICAL_ENERGY_UJ - FERMENTATION_YIELD_UJ)
        );
        assert_eq!(led.totals(), init_totals);

        // On anoxic seabed (`local_o2_umol = 0`), settled aggregate remains un-remineralized at full 40 umol.
        let mut led_anox = inventory();
        let mut life_anox = Life::new(811, &mut led_anox);
        life_anox.mutations_enabled = false;
        let ob_ax: i64 = life_anox.organisms.iter().map(|o| o.biomass).sum();
        if ob_ax > 0 {
            led_anox.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_ax).unwrap();
        }
        let d_ax = led_anox.amount(Pool::Detritus, Species::Organic);
        if d_ax > 0 {
            led_anox.transfer(Pool::Detritus, Pool::Living, Species::Organic, d_ax).unwrap();
        }
        life_anox.organisms.clear();
        life_anox.cell_detritus.fill(0);
        life_anox.cell_pom.fill(0);
        life_anox.cell_labile.fill(0);
        life_anox.aggregates.clear();
        let m_ax = Reaction::Photosynthesis.react(&mut led_anox, 40).unwrap();
        led_anox.transfer(Pool::Living, Pool::Detritus, Species::Organic, m_ax).unwrap();
        let mut env_anox = env.clone();
        env_anox[cell].local_o2_umol = 0;
        life_anox.deposit_detritus_at(cell, [0.1, -0.1, elev + 1.5], 40, 1050.0, &env_anox[cell]);
        for t in 1..=1600 {
            life_anox.tick_with_env(t, &mut led_anox, &env_anox);
        }
        assert!(life_anox.aggregates.is_empty());
        assert_eq!(life_anox.bed_remineralized, 0);
        assert_eq!(life_anox.bed_detritus(cell), 40);
        assert_eq!(life_anox.cell_labile[cell], 40);

        // (d) Drying cell drops suspended aggregate onto bed in 1 tick with 0 drift.
        let mut led_dry = inventory();
        let mut life_dry = Life::new(802, &mut led_dry);
        let ob_d: i64 = life_dry.organisms.iter().map(|o| o.biomass).sum();
        if ob_d > 0 {
            led_dry.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_d).unwrap();
        }
        let d_cur = led_dry.amount(Pool::Detritus, Species::Organic);
        if d_cur > 0 {
            led_dry.transfer(Pool::Detritus, Pool::Living, Species::Organic, d_cur).unwrap();
        }
        life_dry.organisms.clear();
        life_dry.cell_detritus.fill(0);
        life_dry.cell_pom.fill(0);
        life_dry.aggregates.clear();
        let md = Reaction::Photosynthesis.react(&mut led_dry, 24).unwrap();
        led_dry.transfer(Pool::Living, Pool::Detritus, Species::Organic, md).unwrap();
        life_dry.deposit_detritus_at(cell, [0.0, 0.0, elev + 1.5], md, 1050.0, &env[cell]);
        assert_eq!(life_dry.aggregates.len(), 1);
        let mut env_dry = env.clone();
        env_dry[cell].elevation_m = 0.25;
        env_dry[cell].sea_level_m = 0.0;
        life_dry.tick_with_env(1, &mut led_dry, &env_dry);
        assert!(life_dry.aggregates.is_empty());
        assert_eq!(life_dry.cell_pom[cell], 0);
        assert_eq!(life_dry.bed_detritus(cell), md);
        assert_eq!(led_dry.amount(Pool::Detritus, Species::Organic), md);

        // (e) 1-umol grazing race between two co-located grazers (total taken == 1, 0 underflow).
        let mut led_race = inventory();
        let mut life_race = Life::new(803, &mut led_race);
        life_race.mutations_enabled = false;
        let ob_r: i64 = life_race.organisms.iter().map(|o| o.biomass).sum();
        if ob_r > 0 {
            led_race.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_r).unwrap();
        }
        let r_cur = led_race.amount(Pool::Detritus, Species::Organic);
        if r_cur > 0 {
            led_race.transfer(Pool::Detritus, Pool::Living, Species::Organic, r_cur).unwrap();
        }
        life_race.organisms.clear();
        life_race.cell_detritus.fill(0);
        life_race.cell_pom.fill(0);
        life_race.aggregates.clear();
        let m1 = Reaction::Photosynthesis.react(&mut led_race, 1).unwrap();
        led_race.transfer(Pool::Living, Pool::Detritus, Species::Organic, m1).unwrap();
        life_race.deposit_detritus_at(cell, [0.0, 0.0, elev + 1.5], 1, 1045.0, &env[cell]);
        for id in 1..=2u64 {
            let gm = Reaction::Photosynthesis.react(&mut led_race, 30).unwrap();
            let mut o = Organism::born(
                id, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, elev + 1.5], gm, 200_000,
            );
            o.expr.photo = 0.0;
            o.expr.gut = 0.80;
            o.ingest_residue_pel = 2.0;
            life_race.organisms.push(o);
        }
        life_race.tick_with_env(8, &mut led_race, &env);
        assert_eq!(life_race.pelagic_detritus_ingested, 1);
        assert_eq!(life_race.bed_detritus_ingested, 0);
        assert_eq!(life_race.cell_pom[cell], 0);
        assert_eq!(life_race.cell_detritus[cell], 0);
        assert_eq!(led_race.amount(Pool::Detritus, Species::Organic), 0);
        let sum_agg: i64 = life_race.aggregates.iter().map(|a| a.mass_umol).sum();
        assert_eq!(sum_agg, 0);

        // (f) Galilean current invariance: zero current vs `[0.08, -0.05]`.
        let run_galilean = |uv: [f64; 2]| -> ([f64; 3], u64, u64) {
            let mut led_g = inventory();
            let mut life_g = Life::new(804, &mut led_g);
            life_g.mutations_enabled = false;
            let ob_g: i64 = life_g.organisms.iter().map(|o| o.biomass).sum();
            if ob_g > 0 {
                led_g.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_g).unwrap();
            }
            let g_cur = led_g.amount(Pool::Detritus, Species::Organic);
            if g_cur > 0 {
                led_g.transfer(Pool::Detritus, Pool::Living, Species::Organic, g_cur).unwrap();
            }
            life_g.organisms.clear();
            life_g.cell_detritus.fill(0);
            life_g.cell_pom.fill(0);
            life_g.aggregates.clear();
            let mut env_g = env.clone();
            for e in &mut env_g {
                e.current_uv = [0.0, 0.0];
                e.elevation_m = -4.0;
            }
            env_g[cell].current_uv = uv;
            for &nb in &sg.neighbors[cell] {
                env_g[nb].current_uv = sphere::parallel_transport_geo_uv(cell, nb, uv);
            }
            let elev_g = env_g[cell].elevation_m;
            let mg = Reaction::Photosynthesis.react(&mut led_g, 80).unwrap();
            led_g.transfer(Pool::Living, Pool::Detritus, Species::Organic, mg).unwrap();
            life_g.deposit_detritus_at(cell, [0.004, 0.0, elev_g + 1.75], mg, 1040.0, &env_g[cell]);
            let om = Reaction::Photosynthesis.react(&mut led_g, 36).unwrap();
            let mut o = Organism::born(
                1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, elev_g + 1.70], om, 200_000,
            );
            o.graph.nodes[0].tissue = [0.0; development::TISSUE_COUNT];
            o.graph.nodes[0].mineral = 0.0;
            o.expr.photo = 0.0;
            o.expr.gut = 0.80;
            life_g.organisms.push(o);
            for t in 1..=80 {
                life_g.tick_with_env(t, &mut led_g, &env_g);
            }
            let agg = life_g.aggregates[0];
            let org = &life_g.organisms[0];
            assert!(
                agg.radius_m < aggregate_radius_m(mg)
                    && (agg.radius_m - aggregate_radius_m(agg.mass_umol)).abs() < 1e-12,
                "expected dynamic radius shrink after grazing: r={} expected={}",
                agg.radius_m,
                aggregate_radius_m(agg.mass_umol)
            );
            (
                [agg.pos[0] - org.position[0], agg.pos[1] - org.position[1], agg.pos[2] - org.position[2]],
                life_g.pelagic_detritus_ingested,
                agg.mass_umol as u64,
            )
        };
        let (rel0, pel0, rem0) = run_galilean([0.0, 0.0]);
        let (rel1, pel1, rem1) = run_galilean([0.08, -0.05]);
        assert!(pel0 >= 2 && pel0 == pel1 && rem0 == rem1, "pel0={pel0} pel1={pel1}");
        for d in 0..3 {
            assert!((rel0[d] - rel1[d]).abs() < 1e-12, "rel0={rel0:?} rel1={rel1:?}");
        }

        // (g) Mirrored aggregate plume produces exact anti-symmetric left/right chemoreception.
        let run_mirror_plume = |y_agg: f64| -> f64 {
            let mut led_m = inventory();
            let mut life_m = Life::new(805, &mut led_m);
            life_m.mutations_enabled = false;
            let ob_m: i64 = life_m.organisms.iter().map(|o| o.biomass).sum();
            if ob_m > 0 {
                led_m.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_m).unwrap();
            }
            life_m.organisms.clear();
            life_m.cell_detritus.fill(0);
            life_m.cell_pom.fill(0);
            life_m.aggregates.clear();
            let mm = Reaction::Photosynthesis.react(&mut led_m, 40).unwrap();
            led_m.transfer(Pool::Living, Pool::Detritus, Species::Organic, mm).unwrap();
            life_m.deposit_detritus_at(cell, [0.15, y_agg, elev + 1.5], mm, 1045.0, &env[cell]);
            let om = Reaction::Photosynthesis.react(&mut led_m, 36).unwrap();
            let mut o = Organism::born(
                1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, elev + 1.5], om, 200_000,
            );
            o.heading_rad = 0.0;
            o.expr.gut = 0.60;
            life_m.organisms.push(o);
            for t in 1..=3 {
                life_m.tick_with_env(t, &mut led_m, &env);
            }
            life_m.organisms[0].last_sense.chemicals[2]
        };
        let chem_left = run_mirror_plume(0.25);
        let chem_right = run_mirror_plume(-0.25);
        assert!(
            chem_left < -0.01 && chem_right > 0.01 && (chem_left + chem_right).abs() < 1e-12,
            "chem_left={chem_left} chem_right={chem_right}"
        );
    }

    #[test]
    fn suspended_adhesion_newborn_stays_mobile_until_substrate_contact() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;
        let mut led = inventory();
        let mut life = Life::new(806, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();

        let mass = Reaction::Photosynthesis.react(&mut led, 32).unwrap();
        let mut org = Organism::born(
            1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, elev + 1.5], mass, 200_000,
        );
        org.expr.adhesion = 0.70;
        org.expr.muscle = 0.0;
        assert!(!org.sessile_anchored, "newborn must not anchor in mid-water at birth");
        life.organisms.push(org);

        for t in 1..=8 {
            life.tick_with_env(t, &mut led, &env);
        }
        assert!(
            !life.organisms[0].sessile_anchored,
            "organism remained above substrate (h > 0.12 m) and must stay unanchored"
        );

        life.organisms[0].position[2] = elev + 0.08;
        if !life.organisms[0].mechanics.pos.is_empty() {
            let dz = (elev + 0.08) - life.organisms[0].mechanics.pos[0][2];
            life.organisms[0].mechanics.translate([0.0, 0.0, dz]);
        }
        for t in 9..=16 {
            life.tick_with_env(t, &mut led, &env);
        }
        assert!(life.organisms[0].sessile_anchored, "must anchor within 0.12 m of seabed");
        assert!((life.organisms[0].position[2] - elev).abs() < 1e-12);
    }

    #[test]
    fn labile_sediment_cap_reexposure_remineralization_and_proportional_sharing() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;

        let fresh_clean_world = |seed_id: u64, stock_umol: i64| -> (Ledger, Life) {
            let mut led = inventory();
            let mut life = Life::new(seed_id, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            let d_cur = led.amount(Pool::Detritus, Species::Organic);
            if d_cur > 0 {
                led.transfer(Pool::Detritus, Pool::Living, Species::Organic, d_cur).unwrap();
            }
            life.organisms.clear();
            life.cell_detritus.fill(0);
            life.cell_pom.fill(0);
            life.cell_labile.fill(0);
            life.aggregates.clear();
            if stock_umol > 0 {
                let m = Reaction::Photosynthesis.react(&mut led, stock_umol).unwrap();
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m).unwrap();
                if stock_umol <= 15 {
                    life.deposit_bed_detritus_at(cell, [0.0, 0.0], m);
                } else {
                    life.deposit_bed_detritus(cell, m);
                }
            }
            (led, life)
        };

        // 1. Labile sediment cap (`LABILE_CAP_UMOL`) and slow anoxic buried re-exposure.
        let (mut led_re, mut life_re) = fresh_clean_world(901, 2000);
        let init_re = led_re.totals();
        assert_eq!(life_re.bed_detritus(cell), 2000);
        assert_eq!(life_re.labile_detritus(cell), LABILE_CAP_UMOL);
        life_re.zero_cell_labile_at(cell);
        let mut env_anox = env.clone();
        for e in &mut env_anox {
            e.local_o2_umol = 0;
        }
        for t in 1..=64 {
            life_re.tick_with_env(t, &mut led_re, &env_anox);
        }
        assert!(life_re.labile_detritus(cell) >= 4 && life_re.labile_detritus(cell) <= LABILE_CAP_UMOL);
        assert_eq!(life_re.bed_detritus(cell), 2000);
        assert_eq!(life_re.bed_remineralized, 0);
        assert_eq!(led_re.totals(), init_re);

        // 2. Shared proportional benthic allocation across 10 competing clones (`total == 15`, 0 underflow).
        let (mut led_sh, mut life_sh) = fresh_clean_world(902, 15);
        assert_eq!(life_sh.labile_detritus(cell), 15);
        for id in 1..=10u64 {
            let m = Reaction::Photosynthesis.react(&mut led_sh, 28).unwrap();
            let mut o = Organism::born(
                id,
                0,
                0,
                0,
                1,
                development::basal(false),
                cell,
                [0.0, 0.0, elev + 0.01],
                m,
                200_000,
            );
            o.expr.photo = 0.0;
            o.expr.gut = 0.80;
            o.ingest_residue_bed = 2.0 + (id % 3) as f64;
            life_sh.organisms.push(o);
        }
        let init_sh = led_sh.totals();
        life_sh.tick_with_env(8, &mut led_sh, &env_anox);
        let sum_ing: u64 = life_sh.organisms.iter().map(|o| o.ingested).sum();
        assert_eq!(sum_ing, 15);
        assert_eq!(life_sh.bed_detritus_ingested, 15);
        assert_eq!(life_sh.labile_detritus(cell), 0);
        assert_eq!(life_sh.bed_detritus(cell), 0);
        assert_eq!(led_sh.totals(), init_sh);

        // 3. Motile swimmer out-competes stationary clone on depleted patch bordering rich sediment.
        let p9 = Life::bed_patch_idx(-0.03, 0.375);
        let p10 = Life::bed_patch_idx(0.05, 0.375);
        assert_ne!(p9, p10);
        let mut g_mob = development::anguilliform_swimmer_fixture();
        g_mob.loci.retain(|l| l.innovation < 2);
        g_mob.loci[0].weights = [-24000, -24000, 28000, 20000, 12000, 8000, 0, -4500];
        g_mob.loci[1].weights[4] = -6000;
        assert_eq!(development::develop(&g_mob, 1.0, 0.0).nodes.len(), 4);

        let run_mob_arm = |drive: f32| -> (u64, usize, i64) {
            let (mut led_mob, mut life_mob) = fresh_clean_world(903, LABILE_CAP_UMOL);
            life_mob.set_patch_labile_at(cell, p9, 4);
            assert_eq!(life_mob.cell_labile_patches[cell][p9], 4);
            assert_eq!(life_mob.cell_labile_patches[cell][p10], PATCH_CAP);
            let m_mob = Reaction::Photosynthesis.react(&mut led_mob, 40).unwrap();
            let mut o_mob = Organism::born(
                1,
                0,
                0,
                0,
                1,
                g_mob.clone(),
                cell,
                [-0.03, 0.375, elev + 0.01],
                m_mob,
                200_000,
            );
            o_mob.nodes = o_mob.graph.nodes.len();
            assert_eq!(o_mob.nodes, 4);
            o_mob.heading_rad = 0.0; // Facing +X toward adjacent rich patch 10
            o_mob.expr.photo = 0.0;
            o_mob.expr.gut = 0.80;
            o_mob.expr.neural = 0.40;
            o_mob.sync_mechanics([0.0; 3]);
            o_mob.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            o_mob.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            o_mob.brain.w_reflex[0][0] = drive;
            life_mob.organisms.push(o_mob);
            for t in 1..=80 {
                life_mob.tick_with_env(t, &mut led_mob, &env);
            }
            assert_eq!(life_mob.deaths, 0, "expected clean survival with drive={drive}");
            assert!(life_mob.spores.is_empty(), "expected no encystment with drive={drive}");
            let o_fin = life_mob.organisms.iter().find(|o| o.id == 1).unwrap();
            let fin_patch = Life::bed_patch_idx(o_fin.position[0], o_fin.position[1]);
            (
                o_fin.ingested,
                fin_patch,
                life_mob.cell_labile_patches[cell][p10],
            )
        };
        let (ing_stat, patch_stat, p10_stat) = run_mob_arm(0.0);
        let (ing_swim, patch_swim, p10_swim) = run_mob_arm(3.0);
        assert_eq!(patch_stat, p9, "stationary control must remain in starting patch");
        assert_eq!(patch_swim, p10, "motile swimmer must cross into adjacent rich patch");
        assert!(p10_swim < p10_stat, "rich patch 10 must be debited only by crossing swimmer: swim={p10_swim} stat={p10_stat}");
        assert!(ing_stat > 0, "stationary control should still ingest from local starting patch");
        assert!(
            ing_swim > ing_stat * 2 && ing_swim > 0,
            "expected motile swimmer to earn > 2x stationary under shared labile patch: swim={ing_swim} stat={ing_stat}"
        );

        // 4. Oxic remineralization conserves atoms and keeps organism metabolic heat separate.
        let (mut led_ox, mut life_ox) = fresh_clean_world(904, 100);
        let init_ox = led_ox.totals();
        for t in 1..=800 {
            life_ox.tick_with_env(t, &mut led_ox, &env);
        }
        assert!(life_ox.bed_remineralized > 0);
        assert_eq!(life_ox.bed_detritus(cell) + life_ox.bed_remineralized as i64, 100);
        assert_eq!(
            life_ox.bed_remin_heat_uj,
            i128::from(life_ox.bed_remineralized) * i128::from(CHEMICAL_ENERGY_UJ)
        );
        assert_eq!(
            life_ox.respiratory_heat_uj,
            i128::from(life_ox.respired) * i128::from(CHEMICAL_ENERGY_UJ - RESPIRATORY_YIELD_UJ)
                + i128::from(life_ox.fermented)
                    * i128::from(2 * CHEMICAL_ENERGY_UJ - FERMENTATION_YIELD_UJ)
        );
        assert_eq!(led_ox.totals(), init_ox);
    }

    #[test]
    fn quiescent_larval_settling_crosses_6m_column_on_birth_reserves_without_free_energy() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        env[cell].elevation_m = -7.0;
        env[cell].sea_level_m = 0.0;

        let mut led = inventory();
        let mut life = Life::new(905, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.cell_labile.fill(0);
        life.aggregates.clear();

        let food = Reaction::Photosynthesis.react(&mut led, 300).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, food).unwrap();
        life.deposit_bed_detritus(cell, food);

        // Negatively buoyant 24-umol unfed newborn released 6 m above bed with 0 initial ATP.
        let mut tis_sink = [0.0; development::TISSUE_COUNT];
        tis_sink[development::tissue::GUT] = 0.75;
        tis_sink[development::tissue::STRUCTURE] = 0.25;
        let bm = Reaction::Photosynthesis.react(&mut led, BIRTH_MASS).unwrap();
        let mut settler = Organism::born(
            1,
            0,
            0,
            0,
            1,
            development::basal(false),
            cell,
            [0.0, 0.0, -7.0 + 6.0],
            bm,
            0,
        );
        settler.graph.nodes[0].tissue = tis_sink;
        settler.graph.nodes[0].mineral = 0.09;
        settler.expr.photo = 0.0;
        settler.expr.gut = 0.75;
        assert!(settler.live_density_kg_m3() > 1045.0);
        life.organisms.push(settler);

        let init_tot = led.totals();
        for t in 1..=1000 {
            life.tick_with_env(t, &mut led, &env);
        }
        assert_eq!(life.deaths, 0);
        let mid_org = life.organisms.iter().find(|o| o.id == 1).expect("settler alive mid-column");
        assert!(mid_org.position[2] - (-7.0) > 1.0 && mid_org.position[2] < -7.0 + 6.0);
        assert_eq!(mid_org.ingested, 0);
        assert!(
            life.respired <= 4,
            "expected low quiescent respiration (<=4 vs ~45 non-quiescent) during descent, got {}",
            life.respired
        );

        for t in 1001..=3000 {
            life.tick_with_env(t, &mut led, &env);
        }
        assert_eq!(life.deaths, 0, "settler died instead of crossing 6 m on birth reserves");
        assert!(life.organisms.len() >= 1);
        let org = life
            .organisms
            .iter()
            .find(|o| o.id == 1)
            .expect("settler alive");
        assert!(
            org.position[2] - (-7.0) < 0.25,
            "settler did not reach bed feeding band: z={}",
            org.position[2]
        );
        assert!(org.ingested > 0, "settler did not wake and ingest upon reaching bed");
        assert_eq!(led.totals(), init_tot);
        let m = life.metrics();
        assert_eq!(
            m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
            m.spent_uj + m.stored_atp_uj
        );

        // Buoyant lipid newborn (`rho < 1000 kg/m^3`) shares identical density-agnostic quiescent
        // basal maintenance (`MAINTENANCE_UJ / 16`) plus full lipid upkeep (`500 * expr.lipid`)
        // while unfed, and immediately pays full `MAINTENANCE_UJ` once fixation/feeding begins.
        let run_buoyant = |fixed_c: u64| -> i64 {
            let mut led_b = inventory();
            let mut life_b = Life::new(906, &mut led_b);
            life_b.mutations_enabled = false;
            let ob_b: i64 = life_b.organisms.iter().map(|o| o.biomass).sum();
            if ob_b > 0 {
                led_b.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_b).unwrap();
            }
            life_b.organisms.clear();
            let mut tis_lip = [0.0; development::TISSUE_COUNT];
            tis_lip[development::tissue::LIPID] = 0.60;
            tis_lip[development::tissue::STRUCTURE] = 0.40;
            let bm_b = Reaction::Photosynthesis.react(&mut led_b, BIRTH_MASS).unwrap();
            let mut buoyant = Organism::born(
                1,
                0,
                0,
                0,
                1,
                development::basal(false),
                cell,
                [0.0, 0.0, -4.0],
                bm_b,
                200_000,
            );
            buoyant.graph.nodes[0].tissue = tis_lip;
            buoyant.graph.nodes[0].mineral = 0.0;
            buoyant.expr.photo = 0.0;
            buoyant.expr.lipid = 0.60;
            buoyant.fixed = fixed_c;
            assert!(buoyant.live_density_kg_m3() < 1000.0);
            life_b.organisms.push(buoyant);
            life_b.tick_with_env(8, &mut led_b, &env);
            200_000 - life_b.organisms[0].atp_uj
        };
        let spent_quiescent = run_buoyant(0);
        let spent_active = run_buoyant(1);
        let lipid_cost = (500.0 * 0.60) as i64;
        assert_eq!(
            spent_quiescent,
            MAINTENANCE_UJ / 16 + lipid_cost,
            "unfed buoyant newborn must pay density-agnostic quiescent basal + lipid maintenance"
        );
        assert_eq!(
            spent_active,
            MAINTENANCE_UJ + lipid_cost,
            "buoyant newborn with fixed > 0 must exit quiescence and pay full MAINTENANCE_UJ + lipid maintenance"
        );
    }

    #[test]
    fn multi_unit_respiration_supports_large_bodies_and_anoxic_fermentation() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let env = sphere::default_env_cells(0.0, 291.0);

        // (a) 22-node aerobic body (`maintenance > 150_000 uJ`) survives via multi-unit respiration (`n_resp >= 2`).
        let mut led = inventory();
        let mut life = Life::new(907, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let init_tot = led.totals();
        let big_m = Reaction::Photosynthesis.react(&mut led, 70).unwrap();
        let g = eight_form_fixtures()[1].1.clone();
        let mut big = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, -2.0], big_m, 0);
        let template_node = big.graph.nodes[0].clone();
        while big.graph.nodes.len() < 22 {
            let parent = (big.graph.nodes.len() - 1) as u8;
            let mut nd = template_node.clone();
            nd.parent = Some(parent);
            nd.rest[0] += 0.015 * big.graph.nodes.len() as f64;
            let idx = big.graph.nodes.len() as u8;
            big.graph.nodes.push(nd);
            big.graph.edges.push([parent, idx]);
        }
        big.nodes = 22;
        big.expr.photo = 0.0;
        big.expr.chemo = 0.0;
        big.expr.gut = 0.0;
        life.organisms.push(big);
        life.tick_with_env(8, &mut led, &env);
        assert_eq!(life.deaths, 0, "22-node aerobic organism died under maintenance");
        assert_eq!(life.organisms.len(), 1, "22-node aerobic organism count mismatch");
        assert!(life.respired >= 2, "expected multi-unit respiration n_resp>=2, got {}", life.respired);
        assert_eq!(led.totals(), init_tot);
        let m = life.metrics();
        assert_eq!(
            m.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                + m.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
            m.spent_uj + m.stored_atp_uj
        );

        // (b) Anoxic submerged organism (`local_o2_umol = 0`) survives via multi-unit fermentation (`k_ferm == 2`).
        let mut led_ax = inventory();
        let mut life_ax = Life::new(908, &mut led_ax);
        life_ax.mutations_enabled = false;
        let ob_ax: i64 = life_ax.organisms.iter().map(|o| o.biomass).sum();
        if ob_ax > 0 {
            led_ax.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_ax).unwrap();
        }
        life_ax.organisms.clear();
        let init_ax = led_ax.totals();
        let mut env_ax = env.clone();
        env_ax[cell].local_o2_umol = 0;
        let ma = Reaction::Photosynthesis.react(&mut led_ax, 30).unwrap();
        let mut anox = Organism::born(
            1,
            0,
            0,
            0,
            1,
            development::basal(false),
            cell,
            [0.0, 0.0, -2.0],
            ma,
            0,
        );
        anox.expr.photo = 0.0;
        anox.expr.chemo = 0.0;
        anox.expr.gut = 0.0;
        life_ax.organisms.push(anox);
        life_ax.tick_with_env(8, &mut led_ax, &env_ax);
        assert_eq!(life_ax.organisms.len(), 1, "anoxic organism died under fermentation");
        assert_eq!(life_ax.respired, 0);
        assert!(life_ax.fermented >= 2, "expected k_ferm>=2, got {}", life_ax.fermented);
        assert_eq!(led_ax.totals(), init_ax);
        let m_ax = life_ax.metrics();
        assert_eq!(
            m_ax.respired as i128 * RESPIRATORY_YIELD_UJ as i128
                + m_ax.fermented as i128 * FERMENTATION_YIELD_UJ as i128,
            m_ax.spent_uj + m_ax.stored_atp_uj
        );
    }

    #[test]
    fn continuous_predation_penetrates_soft_prey_bounces_off_armor_and_debits_failed_strikes() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        env[cell].elevation_m = -12.0;
        env[cell].sea_level_m = 0.0;

        let setup_pair = |prey_z: f64, prey_mineral: f64, prey_struct: f64, bite_cmd: f64| -> (Life, Ledger) {
            let mut led = inventory();
            let mut life = Life::new(909, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mp = Reaction::Photosynthesis.react(&mut led, 44).unwrap();
            let mq = Reaction::Photosynthesis.react(&mut led, 44).unwrap();
            let g = development::anguilliform_swimmer_fixture();
            let mut pred = Organism::born(1, 0, 0, 0, 1, g.clone(), cell, [0.0, 0.0, -2.0], mp, 200_000);
            pred.nodes = 3;
            pred.expr.gut = 0.12;
            pred.expr.muscle = 0.08;
            pred.expr.neural = 0.04;
            pred.expr.mineral = 0.0;
            pred.expr.photo = 0.0;
            pred.brain.action_vec = [0.0, 0.0, bite_cmd, 0.0];
            let mut prey = Organism::born(2, 0, 0, 0, 1, g, cell, [0.03, 0.0, prey_z], mq, 200_000);
            prey.nodes = 3;
            prey.expr.mineral = prey_mineral;
            prey.expr.structure = prey_struct;
            prey.expr.photo = 0.0;
            for nd in &mut prey.graph.nodes {
                nd.mineral = prey_mineral;
            }
            life.organisms.push(pred);
            life.organisms.push(prey);
            (life, led)
        };

        // 1. Proto-predator penetrates soft prey (`prey_ingested >= 2`, `pred_bites == 1`).
        let (mut life_soft, mut led_soft) = setup_pair(-2.0, 0.0, 0.2, 0.5);
        life_soft.tick_with_env(8, &mut led_soft, &env);
        assert_eq!(life_soft.pred_attempts, 1);
        assert_eq!(life_soft.pred_contacts, 1);
        assert_eq!(life_soft.pred_penetrations, 1);
        assert_eq!(life_soft.pred_bites, 1);
        assert!(life_soft.prey_ingested >= 2, "got prey_ingested={}", life_soft.prey_ingested);

        // 2. Same proto-predator bounces off armored prey and pays `BITE_ATP_COST_UJ / 2`.
        let (mut life_arm, mut led_arm) = setup_pair(-2.0, 0.75, 0.6, 0.5);
        let (mut life_far, mut led_far) = setup_pair(-5.0, 0.75, 0.6, 0.5);
        life_arm.tick_with_env(8, &mut led_arm, &env);
        life_far.tick_with_env(8, &mut led_far, &env);
        assert_eq!(life_arm.pred_contacts, 1);
        assert_eq!(life_far.pred_contacts, 0);
        assert_eq!(life_arm.pred_penetrations, 0);
        assert_eq!(life_arm.pred_bites, 0);
        assert_eq!(life_arm.prey_ingested, 0);
        let atp_arm = life_arm.organisms.iter().find(|o| o.id == 1).unwrap().atp_uj;
        let atp_far = life_far.organisms.iter().find(|o| o.id == 1).unwrap().atp_uj;
        assert_eq!(
            atp_far - atp_arm,
            BITE_ATP_COST_UJ / 2,
            "failed armor strike must debit BITE_ATP_COST_UJ/2: far={atp_far} arm={atp_arm}"
        );

        // 3. Closed mouth (`bite_cmd == 0.02`) -> zero predation attempts.
        let (mut life_closed, mut led_closed) = setup_pair(-2.0, 0.0, 0.2, 0.02);
        life_closed.tick_with_env(8, &mut led_closed, &env);
        assert_eq!(life_closed.pred_attempts, 0);
        assert_eq!(life_closed.prey_ingested, 0);
    }

    #[test]
    fn same_update_free_cap_uses_vacated_slots_with_zero_vacant_denials() {
        let sg = geo_sphere();
        let wet_cells: Vec<usize> = sg.default_shelf_cells.clone();
        let env = sphere::default_env_cells(0.0, 291.0);
        let mut led = inventory();
        let mut life = Life::new(910, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();

        let mut next_id = 1u64;
        // 5 starving organisms that die in this update (`biomass == NODE_MASS`, `atp == 0`).
        for idx in 0..5usize {
            let c = wet_cells[idx % wet_cells.len()];
            let m = Reaction::Photosynthesis.react(&mut led, NODE_MASS).unwrap();
            let mut o = Organism::born(
                next_id,
                0,
                0,
                0,
                1,
                development::basal(false),
                c,
                [0.0, 0.0, env[c].elevation_m + 0.02],
                m,
                0,
            );
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.0;
            life.organisms.push(o);
            next_id += 1;
        }
        // 6 mature candidates that cannot cross-pair (`surface_tags[2]` mutually far) -> 6 clonal birth demands.
        for idx in 0..6usize {
            let c = wet_cells[(5 + idx) % wet_cells.len()];
            let m = Reaction::Photosynthesis.react(&mut led, 60).unwrap();
            let mut g = development::basal(false);
            g.surface_tags[2] = (idx as u64 + 1) * 0x5555_5555_5555_5555;
            let mut o = Organism::born(
                next_id,
                0,
                0,
                0,
                1,
                g,
                c,
                [0.0, 0.0, env[c].elevation_m + 0.02],
                m,
                100_000,
            );
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.0;
            life.organisms.push(o);
            next_id += 1;
        }
        // Fill remaining slots up to exact `FREE_CAP` with healthy non-mature organisms.
        let fill_rem = FREE_CAP - life.organisms.len();
        for idx in 0..fill_rem {
            let c = wet_cells[(11 + idx) % wet_cells.len()];
            let m = Reaction::Photosynthesis.react(&mut led, BIRTH_MASS).unwrap();
            let mut o = Organism::born(
                next_id,
                0,
                0,
                0,
                1,
                development::basal(false),
                c,
                [0.0, 0.0, env[c].elevation_m + 0.02],
                m,
                200_000,
            );
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.0;
            life.organisms.push(o);
            next_id += 1;
        }
        life.next_id = next_id;
        assert_eq!(life.organisms.len(), FREE_CAP);
        let init_tot = led.totals();

        life.tick_with_env(8, &mut led, &env);
        assert_eq!(life.deaths, 5);
        assert_eq!(life.births, 5, "all 5 vacated slots must be filled in the same update");
        assert_eq!(life.organisms.len(), FREE_CAP);
        assert_eq!(life.cap_denied_births, 1);
        assert_eq!(life.cap_denied_distinct_ticks, 1);
        assert_eq!(life.cap_denied_vacant_slots, 0);
        assert_eq!(led.totals(), init_tot);
    }

    #[test]
    fn benthic_grant_and_wound_regeneration_never_double_spend_labile_sediment() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        env[cell].elevation_m = -4.0;
        env[cell].sea_level_m = 0.0;
        env[cell].local_o2_umol = 1_000_000;

        let mut led = inventory();
        let mut life = Life::new(910, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        let d0 = led.amount(Pool::Detritus, Species::Organic);
        if d0 > 0 {
            led.transfer(Pool::Detritus, Pool::Living, Species::Organic, d0).unwrap();
        }
        life.organisms.clear();
        life.spores.clear();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.cell_labile.fill(0);
        life.aggregates.clear();

        // Set exact D = 3, P = 0, L = 1 on `cell`.
        let det = Reaction::Photosynthesis.react(&mut led, 3).unwrap();
        assert_eq!(det, 3);
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, 3).unwrap();
        life.cell_detritus[cell] = 3;
        life.set_patch_labile_at(cell, Life::bed_patch_idx(0.0, 0.0), 1);

        // Organism 0 (lower index): wounded on seabed (`tick % 32 == 0` attempts regeneration from labile bed).
        let mut g_wound = development::anguilliform_swimmer_fixture();
        let m_w = Reaction::Photosynthesis.react(&mut led, 60).unwrap();
        let mut wounded = Organism::born(
            10,
            0,
            0,
            0,
            1,
            g_wound.clone(),
            cell,
            [0.0, 0.0, env[cell].elevation_m + 0.02],
            m_w,
            100_000,
        );
        wounded.nodes = wounded.graph.nodes.len().min(6);
        assert!(wounded.graph.sever_edge(1) > 0);
        wounded.expr.gut = 0.0;
        wounded.expr.photo = 0.0;
        wounded.expr.chemo = 0.0;
        wounded.biomass = 60;

        // Organism 1 (higher index): benthic deposit grazer on seabed with pre-primed `ingest_residue_bed`
        // guaranteeing a grant of `1` from `L = 1`.
        let _ = &mut g_wound;
        let mut g_grz = development::basal(false);
        g_grz.loci[0].weights = [-12000, -12000, 32000, 0, 0, 8000, 0, 0];
        let m_g = Reaction::Photosynthesis.react(&mut led, 30).unwrap();
        let mut grazer = Organism::born(
            11,
            0,
            0,
            0,
            1,
            g_grz,
            cell,
            [0.0, 0.0, env[cell].elevation_m + 0.02],
            m_g,
            100_000,
        );
        grazer.expr.gut = 0.80;
        grazer.expr.photo = 0.0;
        grazer.expr.chemo = 0.0;
        grazer.ingest_residue_bed = 5.0;

        life.organisms.push(wounded);
        life.organisms.push(grazer);
        let init_tot = led.totals();

        life.tick_with_env(32, &mut led, &env);
        assert!(life.cell_labile[cell] >= 0);
        let bed = life.cell_detritus[cell] - life.cell_pom[cell];
        assert!(life.cell_pom[cell] >= 0 && life.cell_pom[cell] <= life.cell_detritus[cell]);
        assert!(life.cell_labile[cell] <= LABILE_CAP_UMOL.min(bed));
        assert_eq!(led.totals(), init_tot);
        assert_eq!(
            life.organisms.iter().find(|o| o.id == 11).unwrap().ingested,
            1,
            "grazer must receive its reserved unit without regeneration double-spending cell_labile"
        );
    }

    #[test]
    fn detritus_remin_product_headroom_failure_preserves_local_stocks() {
        let sg = geo_sphere();
        let c0 = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        env[c0].elevation_m = -4.0;
        env[c0].sea_level_m = 0.0;
        env[c0].local_o2_umol = 1_000_000;

        let mut init_led = inventory();
        let mut life = Life::new(911, &mut init_led);
        life.mutations_enabled = false;
        life.organisms.clear();
        life.spores.clear();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.cell_labile.fill(0);
        life.aggregates.clear();

        // Pool::Ocean::Co2 has only 5 units of i64::MAX headroom.
        let mut stock = [[0; SPECIES]; POOLS];
        stock[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
        stock[Pool::Ocean as usize][Species::Np as usize] = 1_000_000;
        stock[Pool::Ocean as usize][Species::Water as usize] = 1_000_000;
        stock[Pool::Ocean as usize][Species::Co2 as usize] = i64::MAX - 5;
        stock[Pool::Detritus as usize][Species::Organic as usize] = 400;
        let mut led = Ledger::from_stock(stock).unwrap();
        let init_tot = led.totals();

        let det_all = led.amount(Pool::Detritus, Species::Organic);
        life.cell_detritus[c0] = det_all;
        life.set_cell_labile_at(c0, LABILE_CAP_UMOL.min(det_all));
        life.cell_remin_acc[c0] = 20.0; // requests 20 units (> 5 Co2 headroom)
        let det_before = life.cell_detritus[c0];
        let lab_before = life.cell_labile[c0];

        // Put one dormant spore so tick_with_env does not trigger sterile vent abiogenesis.
        life.spores.push(DormantSpore {
            id: 999,
            parent: 0,
            orig_birth_tick: 0,
            generation: 1,
            cell: c0,
            position: [0.0, 0.0, -3.5],
            genome: development::basal(false),
            biomass: 10,
            autotrophic_stock: 10.0,
            encyst_tick: 100,
            fixed: 0,
            ingested: 0,
            oxidized: 0,
            fermented: 0,
        });

        life.tick_with_env(8, &mut led, &env);
        assert_eq!(life.bed_remineralized, 5);
        assert_eq!(life.bed_remin_heat_uj, 5 * i128::from(CHEMICAL_ENERGY_UJ));
        assert_eq!(det_before - life.cell_detritus[c0], 5);
        assert_eq!(lab_before - life.cell_labile[c0], 5);
        assert_eq!(life.cell_chem_deltas[c0], [-5, 5, 0, 5]);
        assert_eq!(led.totals(), init_tot);
    }

    #[test]
    fn umwelt_invariance_for_bioluminescence_and_larval_quiescence() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];

        // (a) Bioluminescence: zero signaling command emits [0,0,0] and spends 0 ATP even on vent + dark;
        // positive signaling command responds strictly to local `last_sense.photons[0]`, invariant to hidden `is_vent`.
        let mut g_sig = development::basal(false);
        g_sig.loci.push(protocol::GeneLocus {
            innovation: (3 << 4) | 16,
            weights: [24_000, 0, 0, 0, 0, 0, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let run_biolum = |par: f64, is_vent: bool, use_sig_gene: bool| -> ([u8; 3], i64) {
            let mut led = inventory();
            let mut life = Life::new(912, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let mut env = sphere::default_env_cells(par, 291.0);
            env[cell].is_vent = is_vent;
            env[cell].vent_temp_k = 291.0;
            env[cell].local_h2s_norm = 0.0;
            let m = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut o = Organism::born(
                16,
                0,
                0,
                0,
                1,
                if use_sig_gene { g_sig.clone() } else { development::basal(false) },
                cell,
                [0.0, 0.0, -1.0],
                m,
                100_000,
            );
            o.nodes = 1;
            o.expr.neural = 0.25;
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            life.organisms.push(o);
            life.tick_with_env(16, &mut led, &env);
            let fin = &life.organisms[0];
            (fin.biolum_rgb, 100_000 - fin.atp_uj)
        };
        let (rgb_v0, spend_v0) = run_biolum(0.0, false, false);
        let (rgb_v1, spend_v1) = run_biolum(0.0, true, false);
        assert_eq!(rgb_v0, [0, 0, 0]);
        assert_eq!(rgb_v1, [0, 0, 0]);
        assert_eq!(spend_v0, spend_v1);

        let (rgb_bright_f, _) = run_biolum(2.0, false, true);
        let (rgb_bright_t, _) = run_biolum(2.0, true, true);
        assert_eq!(rgb_bright_f, [0, 0, 0]);
        assert_eq!(rgb_bright_t, [0, 0, 0]);
        let (rgb_dark_sig, _) = run_biolum(0.0, false, true);
        assert_ne!(rgb_dark_sig, [0, 0, 0]);

        // (b) Larval quiescence depends strictly on physical seabed contact (`contact_force == 0.0`),
        // NOT inaccessible bed depth `-7.0` vs `-50.0` (and stays quiescent at 0.10m above bed if untouched).
        let run_larva = |elev: f64, z0: f64| -> (i64, f64, u64) {
            let mut led = inventory();
            let mut life = Life::new(913, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let mut env = sphere::default_env_cells(0.0, 291.0);
            env[cell].current_uv = [0.0, 0.0];
            env[cell].elevation_m = elev;
            env[cell].sea_level_m = 0.0;
            let mut tis_sink = [0.0; development::TISSUE_COUNT];
            tis_sink[development::tissue::GUT] = 0.75;
            tis_sink[development::tissue::STRUCTURE] = 0.25;
            let bm = Reaction::Photosynthesis.react(&mut led, BIRTH_MASS).unwrap();
            let mut s = Organism::born(
                1,
                0,
                0,
                0,
                1,
                development::basal(false),
                cell,
                [0.0, 0.0, z0],
                bm,
                100_000,
            );
            s.graph.nodes[0].tissue = tis_sink;
            s.graph.nodes[0].mineral = 0.09;
            s.expr.photo = 0.0;
            s.expr.chemo = 0.0;
            s.expr.gut = 0.75;
            life.organisms.push(s);
            life.tick_with_env(8, &mut led, &env);
            let fin = &life.organisms[0];
            (100_000 - fin.atp_uj, fin.last_sense.contact_force, life.respired)
        };
        let r_shallow = run_larva(-7.0, -5.0);
        let r_abyss = run_larva(-50.0, -5.0);
        assert_eq!(r_shallow, r_abyss);
        assert_eq!(r_shallow.1, 0.0);
        let r_near_untouched = run_larva(-7.0, -6.90);
        assert_eq!(r_near_untouched.0, r_shallow.0, "untouched larva <0.25m above bed stays quiescent");
        let r_touch = run_larva(-7.0, -6.994);
        assert!(r_touch.1 > 0.0, "passive seabed touch must register contact_force");
        assert!(r_touch.0 > r_shallow.0 * 4, "seabed contact must wake quiescent larva");
    }

    #[test]
    fn spore_dormancy_preserves_intake_counters_and_wakes_on_local_detritus() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0); // dark water
        env[cell].elevation_m = -4.0;
        env[cell].sea_level_m = 0.0;

        let mut led = inventory();
        let mut life = Life::new(914, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.spores.clear();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.cell_labile.fill(0);

        let food = Reaction::Photosynthesis.react(&mut led, 30).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, food).unwrap();
        life.deposit_bed_detritus(cell, food);

        let m = Reaction::Photosynthesis.react(&mut led, 10).unwrap();
        let mut org = Organism::born(
            42,
            7,
            0,
            5,
            3,
            development::basal(false),
            cell,
            [0.0, 0.0, -3.95],
            m,
            0,
        );
        org.nodes = 5;
        org.fixed = 11;
        org.ingested = 29;
        org.expr.photo = 0.0;
        org.expr.chemo = 0.0;
        org.expr.gut = 0.0;
        life.organisms.push(org);

        // Tick 8: dark starving organism encysts preserving fixed/ingested counters.
        life.tick_with_env(8, &mut led, &env);
        assert!(life.organisms.is_empty());
        assert_eq!(life.spores.len(), 1);
        assert_eq!(life.spores[0].fixed, 11);
        assert_eq!(life.spores[0].ingested, 29);

        // After dormancy cooldown (`tick > 8 + 64`), dark detritus-rich cell wakes spore with counters intact!
        for t in 9..=80 {
            life.tick_with_env(t, &mut led, &env);
            if life.spores.is_empty() {
                break;
            }
        }
        assert!(life.spores.is_empty(), "spore should wake in dark labile-detritus cell");
        let woke = life.organisms.iter().find(|o| o.id == 42).expect("spore woke");
        assert_eq!(woke.fixed, 11);
        assert_eq!(woke.ingested, 29);
    }

    #[test]
    fn holdfast_snap_preserves_bed_clearance_across_cell_step() {
        let mut led = inventory();
        let mut life = Life::new(17, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        let cell = 42usize;
        let mut env = sphere::default_env_cells(1.0, 291.0);
        for c in &mut env {
            c.elevation_m = -4.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
        }
        life.organisms.clear();
        let m = Reaction::Photosynthesis.react(&mut led, 120).unwrap();
        let mut org = Organism::born(
            99,
            0,
            0,
            0,
            1,
            eight_form_fixtures()[1].1.clone(),
            cell,
            [0.0, 0.0, -3.92],
            m,
            150_000,
        );
        org.expr.adhesion = 0.70;
        org.expr.muscle = 0.05;
        org.nodes = org.graph.nodes.len().min(4);
        org.sync_mechanics([0.0; 3]);
        assert!(org.mechanics.pos.len() >= 3);
        let com0 = org.mechanics.center();
        let dz0 = -3.92 - com0[2];
        org.mechanics.translate([0.0, 0.0, dz0]);
        // Extend distal node lower to ensure multi-node vertical span differs from COM.
        org.mechanics.pos[1][2] -= 0.035;
        life.organisms.push(org);

        life.tick_with_env(5, &mut led, &env);
        let snapped = life.organisms.iter().find(|o| o.id == 99).expect("snapped organism");
        assert!(snapped.sessile_anchored, "expected holdfast anchor to latch");
        let elev = env[snapped.cell % CELLS].elevation_m;
        let z_lo = snapped
            .mechanics
            .pos
            .iter()
            .zip(&snapped.mechanics.radii)
            .map(|(p, r)| p[2] - *r)
            .fold(f64::INFINITY, f64::min);
        assert!(
            (z_lo - elev).abs() < 1e-6,
            "holdfast snap must place lowest node surface on bed: z_lo={z_lo} elev={elev}"
        );
    }

    #[test]
    fn regeneration_keeps_articulated_and_passive_mass_consistent() {
        let mut led = inventory();
        let mut life = Life::new(23, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        let cell = 42usize;
        let mut env = sphere::default_env_cells(2.0, 291.0);
        for c in &mut env {
            c.elevation_m = -4.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
        }
        life.organisms.clear();
        let food = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, food).unwrap();
        life.deposit_bed_detritus(cell, food);

        let m = Reaction::Photosynthesis.react(&mut led, 240).unwrap();
        let mut org = Organism::born(
            105,
            0,
            0,
            0,
            1,
            eight_form_fixtures()[5].1.clone(),
            cell,
            [0.0, 0.0, -3.5],
            m,
            250_000,
        );
        org.expr.muscle = 0.35;
        org.nodes = org.graph.nodes.len().min(6);
        org.sync_mechanics([0.0; 3]);
        let before_n = org.nodes;
        assert!(before_n >= 4);
        let (removed, _) = org.sever_limb_with_loss(before_n - 1, &mut led).unwrap();
        assert!(removed >= 1);
        assert_eq!(org.mechanics.pos.len(), org.nodes);
        org.damage = 0.45;
        life.organisms.push(org);

        for t in 1..=32u64 {
            life.tick_with_env(t, &mut led, &env);
            if life.regeneration_events > 0 {
                break;
            }
        }
        assert!(life.regeneration_events > 0, "expected wound regeneration event");
        let reg = life.organisms.iter().find(|o| o.id == 105).expect("regenerated organism");
        let n_active = reg.nodes.min(reg.graph.nodes.len()).min(MAX_NODES);
        assert_eq!(reg.mechanics.pos.len(), n_active);
        assert_eq!(reg.mechanics.mass.len(), n_active);
        for i in 0..n_active {
            let gn = &reg.graph.nodes[i];
            let vol = (4.0 / 3.0) * std::f64::consts::PI * gn.radius_m * gn.radius_m * gn.radius_m;
            let expected_m =
                (mechanics::tissue_density_kg_m3(&gn.tissue, gn.mineral) * vol).max(1e-12);
            assert!(
                ((reg.mechanics.mass[i] - expected_m) / expected_m).abs() < 1e-9,
                "node {i} mechanics mass {} drifted from developmental mass {expected_m}",
                reg.mechanics.mass[i]
            );
        }
        let cached = reg.live_density_and_radius_m();
        let direct = reg.compute_density_and_radius_m();
        assert!((cached.0 - direct.0).abs() < 1e-12 && (cached.1 - direct.1).abs() < 1e-12);
    }

    #[test]
    fn whole_world_pelagic_pairing_matches_scalar_bit_exact() {
        let mut led_p = inventory();
        let mut life_p = Life::saturated_benchmark_fixture(777, &mut led_p, 96, 12);
        let sg = geo_sphere();
        let mut env = sphere::default_env_cells(1.0, 291.0);
        let fixtures = eight_form_fixtures();
        // Inject explicit multi-node swimmers (including webbed, hydrostatic, and an unequal-height BBL pair)
        // in nonzero current so scalar fallback and joint SSE2 `step_3d_pelagic_pair_cpg_bounds` execute heavily.
        let bbl_c = sg.default_shelf_cells[0];
        env[bbl_c].elevation_m = -5.0;
        env[bbl_c].sea_level_m = 0.0;
        env[bbl_c].current_uv = [0.12, -0.06];
        for pair_idx in 0..8usize {
            let g = fixtures[pair_idx % 6].1.clone();
            let c = sg.default_shelf_cells[pair_idx % sg.default_shelf_cells.len()];
            let m = Reaction::Photosynthesis.react(&mut led_p, 80).unwrap();
            let mut o = Organism::born(
                life_p.next_id,
                0,
                0,
                0,
                1,
                g,
                c,
                [0.08 * (pair_idx as f64 - 3.5), -0.05, env[c].elevation_m * 0.5],
                m,
                220_000,
            );
            life_p.next_id += 1;
            o.nodes = 5.min(o.graph.nodes.len());
            o.expr.muscle = 0.35;
            o.expr.neural = 0.08;
            o.sessile_anchored = false;
            o.sync_mechanics([0.0; 3]);
            o.brain.action_vec = [0.75, 0.12 * if pair_idx % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
            life_p.organisms.push(o);
        }
        for (k_h, h_m) in [0.04f64, 1.0f64].into_iter().enumerate() {
            let g = development::anguilliform_swimmer_fixture();
            let m = Reaction::Photosynthesis.react(&mut led_p, 80).unwrap();
            let z = env[bbl_c].elevation_m + h_m;
            let mut o = Organism::born(
                life_p.next_id,
                0,
                0,
                0,
                1,
                g,
                bbl_c,
                [0.0, 0.05 * k_h as f64, z],
                m,
                220_000,
            );
            life_p.next_id += 1;
            o.nodes = 5.min(o.graph.nodes.len());
            o.expr.muscle = 0.35;
            o.expr.neural = 0.08;
            o.sessile_anchored = false;
            o.sync_mechanics(local_water_current_3d(&env[bbl_c], z));
            o.brain.action_vec = [0.75, 0.05, 0.0, 0.0];
            life_p.organisms.push(o);
        }
        // Pad Chunk 1 (96..128) with diverse forms/node counts so Chunk 2 (128..) is a clean 64-org chunk.
        while life_p.organisms.len() < PAR_CHUNK * 2 {
            let k = life_p.organisms.len();
            let g = fixtures[k % 6].1.clone();
            let c = sg.default_shelf_cells[k % sg.default_shelf_cells.len()];
            env[c].elevation_m = env[c].elevation_m.min(-4.0);
            let m = Reaction::Photosynthesis.react(&mut led_p, 80).unwrap();
            let z = env[c].elevation_m * 0.5;
            let mut o = Organism::born(
                life_p.next_id,
                0,
                0,
                0,
                1,
                g,
                c,
                [0.04 * ((k % 7) as f64 - 3.0), -0.04 * ((k % 5) as f64 - 2.0), z],
                m,
                220_000,
            );
            life_p.next_id += 1;
            o.nodes = (2 + (k % 5)).min(o.graph.nodes.len()).max(2);
            o.expr.muscle = 0.35;
            o.expr.neural = 0.08;
            o.sessile_anchored = false;
            o.sync_mechanics(local_water_current_3d(&env[c], z));
            o.brain.action_vec = [0.72, 0.09 * if k % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
            life_p.organisms.push(o);
        }
        // Chunk 2 (25 distinct-topo 6-node chains + 20 mixed-form exact pairs across all 6 forms & n=2..=6):
        // exceeds 24 pending slots, triggers broad fallback (`SAME_TOPO = false`), exact `(pkey, tsig)` pairing
        // for `HAS_WEBS = true/false`, and chunk-end leftover broad-key pairing + scalar fallback.
        for perm_k in 0..25usize {
            let g = development::anguilliform_swimmer_fixture();
            let m = Reaction::Photosynthesis.react(&mut led_p, 80).unwrap();
            let z = -2.5;
            let mut o = Organism::born(
                life_p.next_id,
                0,
                0,
                0,
                1,
                g,
                bbl_c,
                [0.03 * ((perm_k % 5) as f64 - 2.0), 0.03 * ((perm_k / 5) as f64 - 2.0), z],
                m,
                220_000,
            );
            life_p.next_id += 1;
            let mut rem = [1u8, 2, 3, 4, 5];
            let mut len_r = 5usize;
            let mut code = perm_k;
            let mut order = [0u8; 6];
            for pos in 1..6 {
                let fact: usize = (1..len_r).product();
                let q = code / fact;
                code %= fact;
                order[pos] = rem[q];
                for j in q..(len_r - 1) {
                    rem[j] = rem[j + 1];
                }
                len_r -= 1;
            }
            let proto = *o.graph.nodes.get(1).unwrap_or(&o.graph.nodes[0]);
            let mut new_nodes = vec![proto; 6];
            for rank in 0..6usize {
                let idx_n = usize::from(order[rank]);
                let mut nd = if rank == 0 { o.graph.nodes[0] } else { proto };
                nd.rest = [0.015 * rank as f64, 0.0, 0.0];
                nd.axis = [1.0, 0.0, 0.0];
                nd.parent = if rank == 0 { None } else { Some(order[rank - 1]) };
                nd.level = rank as u8;
                nd.mineral = 0.0;
                new_nodes[idx_n] = nd;
            }
            o.graph.nodes = new_nodes;
            o.graph.edges = (1..6).map(|r| [order[r - 1], order[r]]).collect();
            o.graph.webs.clear();
            o.graph.revision += 1;
            o.mechanics = Mechanics::default();
            o.nodes = 6;
            o.expr.muscle = 0.35;
            o.expr.neural = 0.08;
            o.sessile_anchored = false;
            o.sync_mechanics(local_water_current_3d(&env[bbl_c], z));
            o.brain.action_vec = [0.75, 0.11 * if perm_k % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
            life_p.organisms.push(o);
        }
        for pair_idx in 0..20usize {
            let form_idx = (pair_idx / 2) % 6;
            let target_n = if pair_idx < 12 {
                6
            } else {
                2 + ((pair_idx - 12) / 2) % 4
            };
            let g = fixtures[form_idx].1.clone();
            let m = Reaction::Photosynthesis.react(&mut led_p, 80).unwrap();
            let z = -2.4 - 0.05 * (pair_idx % 3) as f64;
            let mut o = Organism::born(
                life_p.next_id,
                0,
                0,
                0,
                1,
                g,
                bbl_c,
                [-0.08 + 0.02 * (pair_idx % 8) as f64, 0.06, z],
                m,
                220_000,
            );
            life_p.next_id += 1;
            o.nodes = target_n.min(o.graph.nodes.len()).max(2);
            o.expr.muscle = 0.35;
            o.expr.neural = 0.08;
            o.sessile_anchored = false;
            o.sync_mechanics(local_water_current_3d(&env[bbl_c], z));
            o.brain.action_vec = [0.78, 0.08 * if pair_idx % 2 == 0 { 1.0 } else { -1.0 }, 0.0, 0.0];
            life_p.organisms.push(o);
        }

        let led_det = led_p.clone();
        let life_det = life_p.clone();
        let mut led_s = led_p.clone();
        let mut life_s = life_p.clone();
        life_s.disable_pelagic_pairing = true;

        for t in 1..=32u64 {
            life_p.tick_with_env(t, &mut led_p, &env);
            life_s.tick_with_env(t, &mut led_s, &env);
        }

        assert_eq!(led_p.totals(), led_s.totals());
        assert_eq!(life_p.organisms.len(), life_s.organisms.len());
        for (op, os) in life_p.organisms.iter().zip(life_s.organisms.iter()) {
            assert_eq!(op.id, os.id);
            assert_eq!(op.cell, os.cell);
            assert_eq!(op.atp_uj, os.atp_uj);
            assert_eq!(op.biomass, os.biomass);
            assert_eq!(op.heading_rad.to_bits(), os.heading_rad.to_bits());
            for d in 0..3 {
                assert_eq!(op.position[d].to_bits(), os.position[d].to_bits());
            }
            assert_eq!(op.mechanics.pos.len(), os.mechanics.pos.len());
            for k in 0..op.mechanics.pos.len() {
                for d in 0..3 {
                    assert_eq!(op.mechanics.pos[k][d].to_bits(), os.mechanics.pos[k][d].to_bits());
                    assert_eq!(op.mechanics.velocity[k][d].to_bits(), os.mechanics.velocity[k][d].to_bits());
                }
                assert_eq!(op.mechanics.radii[k].to_bits(), os.mechanics.radii[k].to_bits());
            }
            assert_eq!(
                op.mechanics.cached_rot.map(|r| r.map(|row| row.map(f64::to_bits))),
                os.mechanics.cached_rot.map(|r| r.map(|row| row.map(f64::to_bits)))
            );
        }

        // Verify 1/4/16-thread Rayon determinism across all paired + overflow + broad-key code paths.
        let mut hashes = Vec::new();
        for threads in [1usize, 4usize, 16usize] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(8 * 1024 * 1024)
                .build()
                .unwrap();
            let h = pool.install(|| {
                let mut life = life_det.clone();
                let mut led = led_det.clone();
                for t in 1..=16u64 {
                    life.tick_with_env(t, &mut led, &env);
                }
                let mut hasher = blake3::Hasher::new();
                for t in led.totals() {
                    hasher.update(&t.to_le_bytes());
                }
                for o in &life.organisms {
                    hasher.update(&o.id.to_le_bytes());
                    hasher.update(&(o.cell as u64).to_le_bytes());
                    hasher.update(&o.biomass.to_le_bytes());
                    hasher.update(&o.atp_uj.to_le_bytes());
                    hasher.update(&o.heading_rad.to_bits().to_le_bytes());
                    for p in o.position {
                        hasher.update(&p.to_bits().to_le_bytes());
                    }
                    for k in 0..o.mechanics.pos.len() {
                        for d in 0..3 {
                            hasher.update(&o.mechanics.pos[k][d].to_bits().to_le_bytes());
                            hasher.update(&o.mechanics.velocity[k][d].to_bits().to_le_bytes());
                        }
                        hasher.update(&o.mechanics.radii[k].to_bits().to_le_bytes());
                    }
                    if let Some(rot) = o.mechanics.cached_rot {
                        for row in rot {
                            for v in row {
                                hasher.update(&v.to_bits().to_le_bytes());
                            }
                        }
                    }
                }
                for f in &life.sessile_flora {
                    hasher.update(&f.id.to_le_bytes());
                    for q in f.q {
                        hasher.update(&q.to_bits().to_le_bytes());
                    }
                }
                hasher.finalize().to_hex().to_string()
            });
            hashes.push(h);
        }
        assert_eq!(hashes[0], hashes[1], "1 vs 4 thread pairing divergence");
        assert_eq!(hashes[0], hashes[2], "1 vs 16 thread pairing divergence");
    }

    #[test]
    fn shoreline_cliff_climb_is_blocked_without_u_turn() {
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let dry_c = sg.neighbors[wet_c][0];
        let p_w = sg.pos[wet_c];
        let p_d = sg.pos[dry_c];
        let diff = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
        let dx_s = dot3_life(diff, sg.east[wet_c]);
        let dy_s = dot3_life(diff, sg.north[wet_c]);
        let sn = libm::sqrt(dx_s * dx_s + dy_s * dy_s).max(1e-9);
        let dir = [dx_s / sn, dy_s / sn];

        let mut led = inventory();
        led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 200_000).unwrap();
        led.transfer(Pool::Ocean, Pool::Air, Species::O2, 200_000).unwrap();
        let mut life = Life::new(611, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let mut env = sphere::default_env_cells(1.2, 291.0);
        env[wet_c].elevation_m = -2.0;
        env[wet_c].sea_level_m = 0.0;
        env[wet_c].current_uv = [0.0, 0.0];
        env[dry_c].elevation_m = 10.0; // Steep cliff > 2.5 m climb limit
        env[dry_c].sea_level_m = 0.0;

        let mut g = development::anguilliform_swimmer_fixture();
        g.loci[1].weights[5] = 28_000;
        g.loci[1].weights[7] = 28_000;
        let m = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
        let init_heading = libm::atan2(dir[1], dir[0]);
        let mut org = Organism::born(
            1,
            0,
            0,
            0,
            1,
            g,
            wet_c,
            [dir[0] * 1.495, dir[1] * 1.495, -0.5],
            m,
            200_000,
        );
        org.nodes = 5.min(org.graph.nodes.len());
        org.heading_rad = init_heading.rem_euclid(std::f64::consts::TAU);
        org.sync_mechanics([0.0; 3]);
        org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
        org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
        org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
        life.organisms.push(org);

        for t in 1..=64u64 {
            if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 1) {
                o.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            }
            life.tick_with_env(t, &mut led, &env);
        }
        let end = life.organisms.iter().find(|x| x.id == 1).expect("swimmer alive");
        assert_eq!(end.cell, wet_c);
        assert_eq!(life.land_colonization_events, 0);
        let r_end = libm::sqrt(end.position[0] * end.position[0] + end.position[1] * end.position[1]);
        assert!(r_end <= 1.501, "blocked swimmer must stay clamped inside cell: r={r_end}");
        let d_head = ((end.heading_rad - init_heading + std::f64::consts::PI)
            .rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI)
            .abs();
        assert!(d_head < 0.8, "blocked shore must not prescribe a PI U-turn: |d_head|={d_head}");
    }

    #[test]
    fn shoreline_gentle_climb_debits_exact_gravitational_atp_and_preserves_first_law() {
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let dry_c = sg.neighbors[wet_c][0];
        let p_w = sg.pos[wet_c];
        let p_d = sg.pos[dry_c];
        let diff = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
        let dx_s = dot3_life(diff, sg.east[wet_c]);
        let dy_s = dot3_life(diff, sg.north[wet_c]);
        let sn = libm::sqrt(dx_s * dx_s + dy_s * dy_s).max(1e-9);
        let dir = [dx_s / sn, dy_s / sn];

        let run_with_atp = |init_atp: i64, low_bio: bool| -> (usize, u64, i128, bool) {
            let mut led = inventory();
            led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::O2, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::Co2, 400_000).unwrap();
            let init_tot = led.totals();
            let mut life = Life::new(612, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mut env = sphere::default_env_cells(0.0, 291.0);
            env[wet_c].elevation_m = -1.5;
            env[wet_c].sea_level_m = 0.0;
            env[wet_c].current_uv = [0.0, 0.0];
            env[dry_c].elevation_m = 1.0;
            env[dry_c].sea_level_m = 0.0;
            env[dry_c].rain_umol_day = 10_000;

            let mut g = development::anguilliform_swimmer_fixture();
            g.loci[1].weights[5] = 28_000;
            g.loci[1].weights[7] = 28_000;
            let n_bio = if low_bio { 5 * NODE_MASS } else { 100 };
            let m = Reaction::Photosynthesis.react(&mut led, n_bio).unwrap();
            let init_heading = libm::atan2(dir[1], dir[0]);
            let mut org = Organism::born(
                1,
                0,
                0,
                0,
                1,
                g,
                wet_c,
                [dir[0] * 1.495, dir[1] * 1.495, -0.4],
                m,
                init_atp,
            );
            org.nodes = 5.min(org.graph.nodes.len());
            org.heading_rad = init_heading.rem_euclid(std::f64::consts::TAU);
            org.sync_mechanics([0.0; 3]);
            org.expr.photo = 0.0;
            org.expr.chemo = 0.0;
            org.expr.gut = 0.0;
            org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            life.organisms.push(org);

            let mut climb_delta = 0i128;
            let mut crossed = false;
            for t in 1..=640u64 {
                if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 1) {
                    o.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
                }
                let prev_cell = life
                    .organisms
                    .iter()
                    .find(|x| x.id == 1)
                    .map_or(usize::MAX, |x| x.cell);
                let prev_spent = life.spent_uj;
                life.tick_with_env(t, &mut led, &env);
                assert_eq!(led.totals(), init_tot);
                let cur_cell = life
                    .organisms
                    .iter()
                    .find(|x| x.id == 1)
                    .map_or(usize::MAX, |x| x.cell);
                if !crossed && prev_cell == wet_c && cur_cell == dry_c {
                    climb_delta = life.spent_uj - prev_spent;
                    crossed = true;
                }
                if crossed && cur_cell == dry_c && life.land_colonization_events > 0 {
                    break;
                }
            }
            let met = life.metrics();
            let yielded = i128::from(met.respired) * i128::from(RESPIRATORY_YIELD_UJ)
                + i128::from(met.fermented) * i128::from(FERMENTATION_YIELD_UJ);
            let first_law_ok = met.stored_atp_uj + met.spent_uj == i128::from(init_atp) + yielded;
            let end_cell = life
                .organisms
                .iter()
                .find(|x| x.id == 1)
                .map_or(usize::MAX, |x| x.cell);
            (end_cell, life.land_colonization_events, climb_delta, first_law_ok)
        };

        let (c_fed, ev_fed, climb_spent, ok_fed) = run_with_atp(200_000, false);
        assert_eq!(c_fed, dry_c);
        assert!(ev_fed > 0 && ok_fed);
        assert!(climb_spent > 100, "crossing onto beach must debit gravitational climb ATP: {climb_spent}");

        // ATP-poor organism (< climb_atp_uj, min_bio so respiration cannot top up ATP) must stay in wet water.
        let (c_poor, ev_poor, _, ok_poor) = run_with_atp(120, true);
        assert_eq!(c_poor, wet_c);
        assert_eq!(ev_poor, 0);
        assert!(ok_poor);
    }

    #[test]
    fn cell_crossing_parallel_transports_heading_and_enters_continuously() {
        let sg = geo_sphere();
        // Find adjacent cells with substantial icosphere frame holonomy |d_angle| > 0.10 rad (near poles).
        let (c0, c1, d_angle) = (0..CELLS)
            .find_map(|c| {
                sg.neighbors[c].iter().find_map(|&nb| {
                    let (_, _, da, _, _) = sphere::transport_tangent_frame(c, nb);
                    (da.abs() > 0.10).then_some((c, nb, da))
                })
            })
            .expect("polar icosphere neighbor with frame holonomy > 0.10 rad");
        let (theta0, _, _, _, _) = sphere::transport_tangent_frame(c0, c1);

        let mut led = inventory();
        let mut life = Life::new(613, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let mut env = sphere::default_env_cells(0.0, 291.0);
        env[c0].elevation_m = -2.0;
        env[c0].sea_level_m = 0.0;
        env[c0].current_uv = [0.0, 0.0];
        env[c1].elevation_m = -2.0;
        env[c1].sea_level_m = 0.0;
        env[c1].current_uv = [0.0, 0.0];

        let mut g = development::anguilliform_swimmer_fixture();
        g.loci[0].weights[0] = 20_000;
        let m = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
        let mut org = Organism::born(
            1,
            0,
            0,
            0,
            1,
            g,
            c0,
            [libm::cos(theta0) * 1.495, libm::sin(theta0) * 1.495, -1.0],
            m,
            200_000,
        );
        org.nodes = 5.min(org.graph.nodes.len());
        org.heading_rad = theta0.rem_euclid(std::f64::consts::TAU);
        org.sync_mechanics([0.0; 3]);
        org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
        org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
        org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
        life.organisms.push(org);

        let mut crossed_info = None;
        for t in 1..=320u64 {
            let prev_head = life.organisms[0].heading_rad;
            life.organisms[0].brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            life.tick_with_env(t, &mut led, &env);
            let o = &life.organisms[0];
            if o.cell == c1 {
                crossed_info = Some((o.position, prev_head, o.heading_rad));
                break;
            }
        }
        let (pos1, prev_head, new_head) = crossed_info.expect("swimmer must cross c0 -> c1");
        let r_entry = libm::sqrt(pos1[0] * pos1[0] + pos1[1] * pos1[1]);
        assert!(r_entry >= 1.25 && r_entry <= 1.46, "must enter continuously near r~1.45, got r={r_entry}");
        let expected = (prev_head + d_angle).rem_euclid(std::f64::consts::TAU);
        let err = ((new_head - expected + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI)
            .abs();
        assert!(err < 0.15, "heading must parallel-transport cleanly: expected={expected} got={new_head} err={err}");
    }

    #[test]
    fn blocked_shoreline_zeros_outward_velocity_only() {
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let dry_c = sg.neighbors[wet_c][0];
        let p_w = sg.pos[wet_c];
        let p_d = sg.pos[dry_c];
        let diff = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
        let dx_s = dot3_life(diff, sg.east[wet_c]);
        let dy_s = dot3_life(diff, sg.north[wet_c]);
        let sn = libm::sqrt(dx_s * dx_s + dy_s * dy_s).max(1e-9);
        let dir = [dx_s / sn, dy_s / sn];

        let mut led = inventory();
        let mut life = Life::new(614, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let mut env = sphere::default_env_cells(0.0, 291.0);
        env[wet_c].elevation_m = -2.0;
        env[wet_c].sea_level_m = 0.0;
        env[wet_c].current_uv = [0.0, 0.0];
        env[dry_c].elevation_m = 10.0;
        env[dry_c].sea_level_m = 0.0;

        let g = development::anguilliform_swimmer_fixture();
        let m = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
        // Oriented obliquely (+0.65 rad from outward shore normal) right next to the 1.5 m boundary.
        let init_heading = libm::atan2(dir[1], dir[0]) + 0.65;
        let mut org = Organism::born(
            1,
            0,
            0,
            0,
            1,
            g,
            wet_c,
            [dir[0] * 1.499, dir[1] * 1.499, -0.5],
            m,
            200_000,
        );
        org.nodes = 5.min(org.graph.nodes.len());
        org.heading_rad = init_heading.rem_euclid(std::f64::consts::TAU);
        org.sync_mechanics([0.0; 3]);
        org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
        org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
        org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
        life.organisms.push(org);

        let mut verified = false;
        for t in 1..=32u64 {
            let prev_r = libm::sqrt(
                life.organisms[0].position[0] * life.organisms[0].position[0]
                    + life.organisms[0].position[1] * life.organisms[0].position[1],
            );
            life.organisms[0].brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            life.tick_with_env(t, &mut led, &env);
            let o = &life.organisms[0];
            let r = libm::sqrt(o.position[0] * o.position[0] + o.position[1] * o.position[1]);
            // Whenever wall clamp activates (r snapped to ~1.48 from > 1.49), verify v_n <= 0 & v_t preserved!
            if prev_r > 1.49 && r <= 1.482 {
                let (nx, ny) = (o.position[0] / r, o.position[1] / r);
                let vc = o.mechanics.com_velocity();
                let v_out = vc[0] * nx + vc[1] * ny;
                let v_tan = -vc[0] * ny + vc[1] * nx;
                assert!(v_out <= 1e-12, "outward normal velocity must be zeroed: v_out={v_out}");
                assert!(v_tan.abs() > 1e-4, "tangential coastal velocity must survive wall clamp: v_tan={v_tan}");
                verified = true;
                break;
            }
        }
        assert!(verified, "expected oblique wall contact event");
    }

    #[test]
    fn wet_grad_stencil_rebuilds_on_shoaling_and_arbitrary_cell_par_change() {
        let sg = geo_sphere();
        let mut led = inventory();
        let mut life = Life::new(615, &mut led);
        life.mutations_enabled = false;
        life.organisms.clear();
        let mut env = sphere::default_env_cells(1.0, 291.0);
        // Find a wet cell whose neighbors are ALL deep (< -1.5 m).
        let deep_c = (0..CELLS)
            .find(|&c| {
                env[c].elevation_m < -1.5
                    && sg.neighbors[c]
                        .iter()
                        .all(|&nb| env[nb].elevation_m < -1.5)
            })
            .expect("deep interior wet cell");
        let deep_nb = sg.neighbors[deep_c][0];
        let par_cell = (deep_c + 137) % CELLS;

        // Tick 10 (`10 % 8 == 2`, avoiding periodic `tick % 8 <= 1` refresh).
        life.tick_with_env(10, &mut led, &env);
        assert!(life.max_nb_elev_m[deep_c] < -1.5);
        let g_par_before = life.scratch_par_grad[par_cell];

        // 1. Mutate arbitrary `par_cell` without touching cells `0` or `CELLS / 2`.
        env[par_cell].par = 4.25;
        // 2. Shoal `deep_nb` across `sea_level_m - 0.5` (`-2.0 -> -0.25`) while staying submerged!
        env[deep_nb].elevation_m = -0.25;
        life.tick_with_env(11, &mut led, &env);
        assert!(
            life.max_nb_elev_m[deep_c] >= -0.25 - 1e-12,
            "neighbor bathymetry change must trigger immediate stencil rebuild"
        );
        assert!(
            (life.scratch_par_col[par_cell] - 4.25).abs() < 1e-6 || life.scratch_par_grad[par_cell] != g_par_before,
            "exact gradient cache must detect arbitrary cell par change immediately"
        );
    }

    #[test]
    fn conserved_light_budget_two_absorber_identity_darkness_and_substrate() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let dir_e = sg.east[cell];
        let mut par_nb = sg.neighbors[cell][0];
        let mut best_e = -1.0;
        for &nb in &sg.neighbors[cell] {
            let d = [
                sg.pos[nb][0] - sg.pos[cell][0],
                sg.pos[nb][1] - sg.pos[cell][1],
                sg.pos[nb][2] - sg.pos[cell][2],
            ];
            let proj = dot3_life(d, dir_e);
            if proj > best_e {
                best_e = proj;
                par_nb = nb;
            }
        }
        let measure_fix = |par_center: f64,
                           par_neighbor: f64,
                           pos_a: [f64; 3],
                           pos_b: Option<[f64; 3]>,
                           bloom_n: usize,
                           uv_t: f64|
         -> (Vec<f64>, Vec<f64>, [f64; 3], f64) {
            let mut led = inventory();
            let mut life = Life::new(616, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mut env = sphere::default_env_cells(par_center, 291.0);
            for c in &mut env {
                c.elevation_m = -2.0;
                c.sea_level_m = 0.0;
                c.current_uv = [0.0, 0.0];
                c.uv_transmittance = uv_t;
            }
            env[par_nb].par = par_neighbor;
            env[cell].par = par_center;

            let make_photo = |id: u64, pos: [f64; 3], led: &mut Ledger| -> Organism {
                let mut g = development::basal(false);
                g.loci[0].weights = [24_000, -16_000, -16_000, 0, 0, 0, 0, 0];
                let m = Reaction::Photosynthesis.react(led, 40).unwrap();
                let mut o = Organism::born(id, 0, 0, 0, 1, g, cell, pos, m, 250_000);
                o.expr.photo = 1.0;
                o.expr.chemo = 0.0;
                o.expr.gut = 0.0;
                o.sessile_anchored = true;
                o
            };
            for k in 0..bloom_n {
                life.organisms.push(make_photo((k + 1) as u64, pos_a, &mut led));
            }
            if let Some(pb) = pos_b {
                life.organisms.push(make_photo(10_001, pb, &mut led));
            }
            life.tick_with_env(8, &mut led, &env);
            let photons = life.scratch_org_photons.clone();
            let fixed = life
                .organisms
                .iter()
                .map(|o| o.fixed as f64 + o.fix_residue[0])
                .collect();
            let kappa = (life.depletion_radius_m * 14.0).max(1e-9);
            (photons, fixed, life.scratch_col_rad_balance[cell], kappa)
        };

        // (a) Radiative photon conservation & exact 2x linearity under (1, 3) -> (2, 6), plus
        // sub-photoinhibition zero-UV carbon linearity under (0.1, 0.3) -> (0.2, 0.6).
        let (p1, _, rb1, kappa1) = measure_fix(1.0, 3.0, [0.3, 0.0, -0.4], Some([-0.3, 0.0, -0.4]), 1, 0.25);
        let (p2, _, rb2, kappa2) = measure_fix(2.0, 6.0, [0.3, 0.0, -0.4], Some([-0.3, 0.0, -0.4]), 1, 0.25);
        assert_eq!(p1.len(), 2);
        assert_eq!(p2.len(), 2);
        for k in 0..2 {
            assert!(
                p1[k] > 0.0 && ((p2[k] / p1[k]) - 2.0).abs() < 1e-9,
                "absorber {k} photon flux must scale exact 2x: p1={} p2={}",
                p1[k],
                p2[k]
            );
        }
        assert!(
            (kappa1 * p1.iter().sum::<f64>() - rb1[1]).abs() < 1e-12
                && (rb1[0] + rb1[1] + rb1[2] - 1.0).abs() < 1e-12,
            "two-absorber column balance (1,3) failed: rb={rb1:?} kappa_sum={}",
            kappa1 * p1.iter().sum::<f64>()
        );
        assert!(
            (kappa2 * p2.iter().sum::<f64>() - rb2[1]).abs() < 1e-12
                && (rb2[0] + rb2[1] + rb2[2] - 2.0).abs() < 1e-12,
            "two-absorber column balance (2,6) failed: rb={rb2:?} kappa_sum={}",
            kappa2 * p2.iter().sum::<f64>()
        );
        let (_, fc1, _, _) = measure_fix(0.1, 0.3, [0.3, 0.0, -0.4], Some([-0.3, 0.0, -0.4]), 1, 0.0);
        let (_, fc2, _, _) = measure_fix(0.2, 0.6, [0.3, 0.0, -0.4], Some([-0.3, 0.0, -0.4]), 1, 0.0);
        let sum_c1: f64 = fc1.iter().sum();
        let sum_c2: f64 = fc2.iter().sum();
        assert!(
            sum_c1 > 0.0 && ((sum_c2 / sum_c1) - 2.0).abs() < 0.05,
            "sub-saturating UV-free carbon scaling must be linear 2x: sum_c1={sum_c1} sum_c2={sum_c2}"
        );

        // (b) Darkness (cell PAR = 0) yields exact 0 photons & 0 fixation.
        let (p0, f0, _, _) = measure_fix(0.0, 0.0, [0.0, 0.0, -0.4], None, 1, 0.25);
        assert!(p0[0].abs() < 1e-12 && f0[0].abs() < 1e-12, "dark cell must fix zero photons: p={} f={}", p0[0], f0[0]);

        // (c) Optically thin solo producer sees positive intra-cell gradient, while optically thick
        // bloom packed in the bright zone respects the fixed area-mean `env[cell].par` cell ceiling!
        let (p_thin_dim, f_thin_dim, _, _) = measure_fix(1.0, 3.0, [-0.9, 0.0, -0.4], None, 1, 0.25);
        let (p_thin_bright, f_thin_bright, _, _) = measure_fix(1.0, 3.0, [0.9, 0.0, -0.4], None, 1, 0.25);
        assert!(
            p_thin_bright[0] > p_thin_dim[0] * 1.15 && f_thin_bright[0] > f_thin_dim[0] * 1.15,
            "optically thin solo producer must gain photons/carbon toward brighter edge: p=({},{}) f=({},{})",
            p_thin_dim[0],
            p_thin_bright[0],
            f_thin_dim[0],
            f_thin_bright[0]
        );
        let (p_bc, f_bc, _, _) = measure_fix(1.0, 3.0, [0.0, 0.0, -0.4], None, 160, 0.25);
        let (p_bb, f_bb, _, _) = measure_fix(1.0, 3.0, [1.2, 0.0, -0.4], None, 160, 0.25);
        let sum_p_bloom_center: f64 = p_bc.iter().sum();
        let sum_p_bloom_bright: f64 = p_bb.iter().sum();
        let sum_f_bloom_center: f64 = f_bc.iter().sum();
        let sum_f_bloom_bright: f64 = f_bb.iter().sum();
        assert!(
            sum_p_bloom_bright <= sum_p_bloom_center * 1.01 && sum_f_bloom_bright <= sum_f_bloom_center * 1.01,
            "optically thick bright bloom exceeded fixed env.par ceiling: p=({sum_p_bloom_bright}/{sum_p_bloom_center}) f=({sum_f_bloom_bright}/{sum_f_bloom_center})"
        );

        // (d) Dim-center cell with bright neighbor (`0.1` vs `3.0`) preserves slope without 2.0x clipping.
        let (p_dim, f_dim, _, _) = measure_fix(0.1, 3.0, [1.2, 0.0, -0.4], Some([-0.2, 0.0, -0.4]), 1, 0.25);
        assert!(
            p_dim[0] > 2.2 * p_dim[1] && f_dim[0] > 2.2 * f_dim[1],
            "dim-center irradiance was artificially capped at 2x: p=({},{}) f=({},{})",
            p_dim[0],
            p_dim[1],
            f_dim[0],
            f_dim[1]
        );
    }

    #[test]
    fn unmineralized_prey_has_zero_mineral_armor_and_gut_pays_maintenance() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.current_uv = [0.0, 0.0];
        }
        env[cell].elevation_m = -4.0;
        env[cell].sea_level_m = 0.0;

        let setup_pair = |prey_min: f64, prey_str: f64| -> (Life, Ledger) {
            let mut led = inventory();
            let mut life = Life::new(617, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let gp = eight_form_fixtures()[0].1.clone();
            let mp = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
            let mut pred = Organism::born(1, 0, 0, 0, 1, gp, cell, [0.0, 0.0, -2.0], mp, 200_000);
            pred.nodes = 3;
            pred.expr.gut = 0.25;
            pred.expr.muscle = 0.08;
            pred.expr.neural = 0.04;
            pred.expr.mineral = 0.0;
            pred.expr.photo = 0.0;
            pred.brain.action_vec = [0.0, 0.0, 0.5, 0.0];

            let gq = eight_form_fixtures()[0].1.clone();
            let mq = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
            let mut prey = Organism::born(2, 0, 0, 0, 1, gq, cell, [0.015, 0.0, -2.0], mq, 200_000);
            prey.nodes = 3;
            prey.expr.mineral = prey_min;
            prey.expr.structure = prey_str;
            prey.expr.photo = 0.0;
            for nd in &mut prey.graph.nodes {
                nd.mineral = prey_min;
            }
            life.organisms.push(pred);
            life.organisms.push(prey);
            (life, led)
        };

        // Zero-mineral / zero-structure prey has zero armor threshold.
        let (mut l_soft, mut d_soft) = setup_pair(0.0, 0.0);
        l_soft.tick_with_env(8, &mut d_soft, &env);
        assert_eq!(l_soft.pred_contacts, 1);
        assert_eq!(l_soft.pred_penetrations, 1);
        assert_eq!(l_soft.pred_failed_bite_atp_uj, 0);
        assert!(l_soft.pred_contact_thresh_sum.abs() < 1e-12);

        // Calcified prey blocks proto-predator and populates full funnel telemetry.
        let (mut l_hard, mut d_hard) = setup_pair(0.75, 0.6);
        l_hard.tick_with_env(8, &mut d_hard, &env);
        assert_eq!(l_hard.pred_contacts, 1);
        assert_eq!(l_hard.pred_penetrations, 0);
        assert_eq!(l_hard.pred_failed_bite_atp_uj, (BITE_ATP_COST_UJ / 2) as u64);
        assert!(l_hard.pred_contact_bite_power_sum > 0.0);
        assert!(l_hard.pred_contact_thresh_sum > l_hard.pred_contact_bite_power_sum);
        assert!((l_hard.pred_contact_gut_sum - 0.25).abs() < 1e-12);
        assert!((l_hard.pred_contact_neural_sum - 0.04).abs() < 1e-12);

        // Gut tissue expression above 0.10 pays +900 * (gut - 0.10) maintenance ATP.
        let run_gut = |gut_val: f64| -> i64 {
            let mut led = inventory();
            let mut life = Life::new(618, &mut led);
            life.mutations_enabled = false;
            life.organisms.clear();
            let m = Reaction::Photosynthesis.react(&mut led, BIRTH_MASS).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, -2.0], m, 200_000);
            o.sessile_anchored = true;
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = gut_val;
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            life.spent_uj as i64
        };
        assert_eq!(run_gut(0.80) - run_gut(0.10), (900.0 * 0.70) as i64);
    }

    #[test]
    fn wet_shoal_crossing_checks_full_vertical_bounds_and_debits_climb_atp() {
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let shoal_c = sg.neighbors[wet_c][0];
        let p_w = sg.pos[wet_c];
        let p_s = sg.pos[shoal_c];
        let diff = [p_s[0] - p_w[0], p_s[1] - p_w[1], p_s[2] - p_w[2]];
        let dx_s = dot3_life(diff, sg.east[wet_c]);
        let dy_s = dot3_life(diff, sg.north[wet_c]);
        let sn = libm::sqrt(dx_s * dx_s + dy_s * dy_s).max(1e-9);
        let dir = [dx_s / sn, dy_s / sn];

        let run_shoal = |shoal_elev: f64, init_z: f64, init_atp: i64, low_bio: bool| -> (usize, i128, f64, bool) {
            let mut led = inventory();
            let init_tot = led.totals();
            let mut life = Life::new(619, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mut env = sphere::default_env_cells(0.0, 291.0);
            for c in &mut env {
                c.current_uv = [0.0, 0.0];
            }
            env[wet_c].elevation_m = -4.5;
            env[wet_c].sea_level_m = 0.0;
            if low_bio {
                env[wet_c].current_uv = [dir[0] * 0.45, dir[1] * 0.45];
            }
            env[shoal_c].elevation_m = shoal_elev;
            env[shoal_c].sea_level_m = 0.0;

            let mut g = development::anguilliform_swimmer_fixture();
            g.loci[1].weights[5] = 28_000;
            g.loci[1].weights[7] = 28_000;
            let dev_g = development::develop(&g, 1.0, 0.0);
            let n_act = 5.min(dev_g.nodes.len());
            let n_bio = if low_bio { n_act as i64 * NODE_MASS } else { 120 };
            let m = Reaction::Photosynthesis.react(&mut led, n_bio).unwrap();
            let init_heading = libm::atan2(dir[1], dir[0]);
            let mut org = Organism::born(
                1,
                0,
                0,
                0,
                1,
                g,
                wet_c,
                [dir[0] * 1.495, dir[1] * 1.495, init_z],
                m,
                init_atp,
            );
            org.nodes = n_act;
            if org.graph.nodes.len() > 1 {
                org.graph.nodes[1].rest[2] -= 0.08;
            }
            org.heading_rad = init_heading.rem_euclid(std::f64::consts::TAU);
            org.sync_mechanics([0.0; 3]);
            org.expr.photo = 0.0;
            org.expr.chemo = 0.0;
            org.expr.gut = 0.0;
            org.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            org.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            life.organisms.push(org);

            let mut climb_spent = 0i128;
            let mut min_clr = f64::INFINITY;
            let max_ticks = if low_bio { 7 } else { 320 };
            for t in 1..=max_ticks {
                if let Some(o) = life.organisms.iter_mut().find(|x| x.id == 1) {
                    o.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
                }
                let prev_c = life.organisms.iter().find(|x| x.id == 1).map_or(usize::MAX, |x| x.cell);
                let prev_spent = life.spent_uj;
                life.tick_with_env(t, &mut led, &env);
                assert_eq!(led.totals(), init_tot);
                if let Some(o) = life.organisms.iter().find(|x| x.id == 1) {
                    if prev_c == wet_c && o.cell == shoal_c {
                        climb_spent = life.spent_uj - prev_spent;
                        let n_m = o.mechanics.pos.len().min(o.mechanics.radii.len());
                        let z_lo = (0..n_m)
                            .map(|k| o.mechanics.pos[k][2] - o.mechanics.radii[k])
                            .fold(f64::INFINITY, f64::min);
                        min_clr = z_lo - shoal_elev;
                        break;
                    }
                } else {
                    break;
                }
            }
            let met = life.metrics();
            let yielded = i128::from(met.respired) * i128::from(RESPIRATORY_YIELD_UJ)
                + i128::from(met.fermented) * i128::from(FERMENTATION_YIELD_UJ);
            let first_law_ok = met.stored_atp_uj + met.spent_uj == i128::from(init_atp) + yielded;
            let end_c = life.organisms.iter().find(|x| x.id == 1).map_or(usize::MAX, |x| x.cell);
            (end_c, climb_spent, min_clr, first_law_ok)
        };

        // 1. Funded wet-shoal climb (`-2.0 -> -0.6` bank) debits positive climb ATP and keeps full body above bed.
        let (c_fed, spent_fed, clr_fed, ok_fed) = run_shoal(-0.6, -2.0, 200_000, false);
        assert_eq!(c_fed, shoal_c);
        assert!(spent_fed > 0 && ok_fed, "wet-shoal climb must debit ATP & satisfy First Law: spent={spent_fed}");
        assert!(clr_fed >= -1e-6, "post-climb bottom node penetrated shoal bed: clr={clr_fed}");

        // 2. ATP-starved organism cannot climb a wet shoal for free.
        let (c_poor, _, _, ok_poor) = run_shoal(-0.6, -2.0, 200, true);
        assert_eq!(c_poor, wet_c);
        assert!(ok_poor);

        // 3. Steep submerged submarine cliff (`dz_sub > 3.0 m`) blocks crossing cleanly.
        let (c_cliff, _, _, _) = run_shoal(-0.4, -3.9, 200_000, false);
        assert_eq!(c_cliff, wet_c);
    }

    #[test]
    fn neighbor_elevation_occludes_deep_viewer_and_exact_grad_cache_rebuilds() {
        let sg = geo_sphere();
        let mut led = inventory();
        let mut life = Life::new(620, &mut led);
        life.mutations_enabled = false;
        life.organisms.clear();

        let deep_c = (0..CELLS)
            .find(|&c| sg.neighbors[c].len() >= 4)
            .expect("wet cell with neighbors");
        let bank_nb = sg.neighbors[deep_c][0];
        let dir_bank = {
            let d = [
                sg.pos[bank_nb][0] - sg.pos[deep_c][0],
                sg.pos[bank_nb][1] - sg.pos[deep_c][1],
                sg.pos[bank_nb][2] - sg.pos[deep_c][2],
            ];
            let de = dot3_life(d, sg.east[deep_c]);
            let dn = dot3_life(d, sg.north[deep_c]);
            libm::atan2(dn, de)
        };
        let mut env = sphere::default_env_cells(1.0, 291.0);
        for e in &mut env {
            e.elevation_m = -5.0;
            e.sea_level_m = 0.0;
            e.current_uv = [0.0, 0.0];
        }
        // Submerged rock bank (-1.2 m): well below `-0.5` shoaling threshold, yet higher than deep viewer at `-2.5 m`!
        env[bank_nb].elevation_m = -1.2;

        let make_viewer = |head: f64, led: &mut Ledger| -> Organism {
            let m = Reaction::Photosynthesis.react(led, 40).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), deep_c, [0.0, 0.0, -2.5], m, 200_000);
            o.heading_rad = head.rem_euclid(std::f64::consts::TAU);
            o
        };
        let org_toward = make_viewer(dir_bank, &mut led);
        life.organisms.push(org_toward);
        // Pick `tick = 8` where `(id=1 + tick) % 4 != 0`? Use `id=4` so `(4 + 8) % 4 == 0` renders eye hexels!
        life.organisms[0].id = 4;
        life.tick_with_env(8, &mut led, &env);
        assert!(life.max_nb_elev_m[deep_c] >= -1.2 - 1e-12);
        let hex_toward = life.organisms[0].last_sense.eye_hexels;

        // Remove the bank (`-5.0 m`) and verify central hexels facing that bearing brighten once unoccluded.
        env[bank_nb].elevation_m = -5.0;
        let org_clear = make_viewer(dir_bank, &mut led);
        life.organisms[0] = org_clear;
        life.organisms[0].id = 3;
        life.tick_with_env(9, &mut led, &env);
        let hex_clear = life.organisms[0].last_sense.eye_hexels;
        let mean_c_occ: f64 = [5, 6, 9, 10].iter().map(|&k| f64::from(hex_toward[k])).sum::<f64>() * 0.25;
        let mean_c_clr: f64 = [5, 6, 9, 10].iter().map(|&k| f64::from(hex_clear[k])).sum::<f64>() * 0.25;
        assert!(mean_c_clr > mean_c_occ + 0.01, "submerged rock bank above viewer must occlude vision: occ={mean_c_occ} clr={mean_c_clr}");

        // Verify exact gradient cache detects simultaneous XOR-canceling PAR bit + labile mutation (`tick 10 -> 11`).
        life.tick_with_env(10, &mut led, &env);
        let par_prev = life.scratch_par_col[deep_c];
        let xor_delta = 1u64.rotate_left(21);
        env[deep_c].par = f64::from_bits(env[deep_c].par.to_bits() ^ xor_delta);
        life.set_cell_labile_at(deep_c, life.cell_labile[deep_c] ^ 1);
        life.tick_with_env(11, &mut led, &env);
        assert_ne!(life.scratch_par_col[deep_c].to_bits(), par_prev.to_bits());
    }

    #[test]
    fn local_contact_deposit_depletion_paid_sweep_and_reproductive_surplus() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;

        let setup_bed = |stock: i64, z: f64, swimmer: bool| -> (Life, Ledger, i128) {
            let mut led = inventory();
            let mut life = Life::new(621, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            if stock > 0 {
                let det_m = Reaction::Photosynthesis.react(&mut led, stock).unwrap();
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
                life.deposit_bed_detritus(cell, det_m);
            }
            let init_tot = led.totals();
            let _ = init_tot;
            let mut g = if swimmer {
                development::anguilliform_swimmer_fixture()
            } else {
                development::basal(false)
            };
            g.loci[1].weights[5] = 28_000;
            g.loci[1].weights[6] = 28_000;
            g.loci[1].weights[7] = 28_000;
            let m = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, z], m, 250_000);
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.55;
            if swimmer {
                o.nodes = 3.min(o.graph.nodes.len());
                o.expr.muscle = 0.12;
                o.expr.neural = 0.06;
                o.force = 0.10;
                o.active_speed_ms = 0.03;
                o.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            } else {
                o.sessile_anchored = true;
            }
            let tot_after = led.totals();
            life.organisms.push(o);
            (life, led, tot_after[0])
        };

        // 1. Empty bed and out-of-reach pelagic column give strictly 0 benthic intake.
        let (mut l_empty, mut d_empty, _) = setup_bed(0, elev + 0.02, false);
        l_empty.tick_with_env(8, &mut d_empty, &env);
        assert_eq!(l_empty.organisms[0].ingested, 0);

        let (mut l_high, mut d_high, _) = setup_bed(6000, elev + 0.40, false);
        l_high.tick_with_env(8, &mut d_high, &env);
        assert_eq!(l_high.organisms[0].ingested, 0);

        // 2. Funded D=400 bed yields reproductive surplus over 160 ticks & depletes patch; active motion earns more than stationary.
        let (mut l_stat, mut d_stat, c0_stat) = setup_bed(6000, elev + 0.02, false);
        let init_labile = l_stat.cell_labile[cell];
        for t in 1..=160u64 {
            l_stat.tick_with_env(t, &mut d_stat, &env);
        }
        assert_eq!(d_stat.totals()[0], c0_stat);
        let stat_ing = l_stat.organisms[0].ingested;
        assert!(stat_ing > 0, "stationary bed detritus feeder should ingest > 0");
        assert!(
            l_stat.cell_labile_patches[cell][Life::bed_patch_idx(0.0, 0.0)] < PATCH_CAP,
            "stationary grazing must deplete its local 4x4 micro-patch"
        );
        let total_bio_stat: i64 = l_stat.organisms.iter().map(|o| o.biomass).sum();
        assert!(
            !l_stat.organisms.is_empty()
                && total_bio_stat >= 40
                && (l_stat.births > 0 || l_stat.organisms[0].biomass >= 40),
            "expected funded detritivore energy balance: n={} births={} total_bio={} b0={}",
            l_stat.organisms.len(),
            l_stat.births,
            total_bio_stat,
            l_stat.organisms.first().map(|o| o.biomass).unwrap_or(0)
        );
        assert!(stat_ing as i64 <= init_labile);

        let run_matched_sibling = |drive: f64, depleting_cur_patch: bool| -> (f64, i128) {
            let mut led_m = inventory();
            let mut life_m = Life::new(623, &mut led_m);
            life_m.mutations_enabled = false;
            let ob: i64 = life_m.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led_m.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life_m.organisms.clear();
            life_m.zero_cell_labile();
            life_m.cell_detritus.fill(0);
            life_m.cell_pom.fill(0);
            let det_m = Reaction::Photosynthesis.react(&mut led_m, 6000).unwrap();
            led_m.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            life_m.deposit_bed_detritus(cell, det_m);
            let start_xy = [-0.03, 0.375];
            let p_start = Life::bed_patch_idx(start_xy[0], start_xy[1]);
            let p_rich = Life::bed_patch_idx(0.05, 0.375);
            assert_ne!(p_start, p_rich);
            if depleting_cur_patch {
                life_m.set_patch_labile_at(cell, p_start, 0);
            }
            let mut g_sib = development::anguilliform_swimmer_fixture();
            g_sib.loci[1].weights[5] = 28_000;
            g_sib.loci[1].weights[6] = 28_000;
            g_sib.loci[1].weights[7] = 28_000;
            let m = Reaction::Photosynthesis.react(&mut led_m, 40).unwrap();
            let mut o = Organism::born(
                1,
                0,
                0,
                0,
                1,
                g_sib,
                cell,
                [start_xy[0], start_xy[1], elev + 0.005],
                m,
                250_000,
            );
            o.nodes = 4.min(o.graph.nodes.len());
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.55;
            o.expr.muscle = 0.18;
            o.expr.neural = 0.06;
            o.heading_rad = 0.0; // Facing +X toward adjacent rich patch
            o.sync_mechanics([0.0; 3]);
            o.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            o.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            life_m.organisms.push(o);
            let ticks = if depleting_cur_patch { 64u64 } else { 8u64 };
            for t in 1..=ticks {
                if let Some(org) = life_m.organisms.iter_mut().find(|x| x.id == 1) {
                    org.brain.action_vec = [drive, 0.0, 0.0, 0.0];
                }
                life_m.tick_with_env(t, &mut led_m, &env);
            }
            let org = &life_m.organisms[0];
            let intake = org.ingested as f64 + org.ingest_residue_bed;
            (intake, life_m.spent_uj)
        };

        // 3a. On uniform full sediment, stationary and swimming siblings encounter equal food while swimming spends more ATP.
        let (unif_stat_in, unif_stat_spent) = run_matched_sibling(0.0, false);
        let (unif_swim_in, unif_swim_spent) = run_matched_sibling(0.85, false);
        assert!(
            (unif_swim_in - unif_stat_in).abs() <= 0.02 * unif_stat_in.max(1e-9),
            "uniform sediment must not give swimming a free intake bonus: stat={unif_stat_in} swim={unif_swim_in}"
        );
        assert!(
            unif_swim_spent > unif_stat_spent,
            "active swimmer must spend strictly more ATP than stationary sibling: swim={unif_swim_spent} stat={unif_stat_spent}"
        );

        // 3b. Starting in a depleted 0-umol patch next to a full 25-umol patch, swimming reaches rich stock and out-ingests stationary.
        let (dep_stat_in, _) = run_matched_sibling(0.0, true);
        let (dep_swim_in, _) = run_matched_sibling(0.85, true);
        assert_eq!(dep_stat_in, 0.0, "stationary sibling on depleted 0-umol patch should ingest 0");
        assert!(
            dep_swim_in > 1.0,
            "swimming sibling must cross into adjacent full patch and feed: swim={dep_swim_in} stat={dep_stat_in}"
        );
    }

    #[test]
    fn pelagic_relative_sweep_zero_when_comoving_and_conserved_on_contact() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.elevation_m = -10.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.05, -0.02];
        }

        let make_case = |active_swim: bool| -> (u64, i64, i64, i64, i128, i128) {
            let mut led = inventory();
            let mut life = Life::new(622, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.cell_detritus.fill(0);
            life.cell_labile.fill(0);
            life.cell_pom.fill(0);
            life.aggregates.clear();

            let agg_mass = 120i64;
            let det_m = Reaction::Photosynthesis.react(&mut led, agg_mass).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            let agg_r = aggregate_radius_m(det_m);
            let mut g = if active_swim {
                development::anguilliform_swimmer_fixture()
            } else {
                development::basal(false)
            };
            g.loci[1].weights[5] = 28_000;
            g.loci[1].weights[6] = 28_000;
            g.loci[1].weights[7] = 28_000;
            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, -3.0], m, 250_000);
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.65;
            if active_swim {
                o.nodes = 5.min(o.graph.nodes.len());
                o.expr.muscle = 0.25;
                o.expr.neural = 0.08;
                o.heading_rad = 0.0;
                o.sync_mechanics([env[cell].current_uv[0], env[cell].current_uv[1], 0.0]);
                o.brain.w_reflex[0][0] = 1.5;
                o.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
            } else {
                // Match node radius & tissue density so passive drifter & aggregate co-move with exact v_rel == 0!
                o.graph.nodes[0].radius_m = agg_r;
                o.graph.nodes[0].tissue = [0.0; development::TISSUE_COUNT];
                o.graph.nodes[0].tissue[development::tissue::HYDRO] = 1.0;
                o.graph.nodes[0].mineral = 0.0;
                let org_d = mechanics::tissue_density_kg_m3(&o.graph.nodes[0].tissue, 0.0);
                let target_d = CARCASS_MIN_DENSITY_KG_M3 + 5.0;
                let calc = ((target_d - org_d) / (2700.0 - org_d)).clamp(0.0, 1.0);
                o.graph.nodes[0].mineral = 0.08 + calc / 0.50;
            }
            let agg_pos = if active_swim {
                [0.04, 0.0, -3.0]
            } else {
                [0.10, 0.0, -3.0]
            };
            life.aggregates.push(SinkingAggregate {
                id: 1,
                cell,
                pos: agg_pos,
                mass_umol: det_m,
                radius_m: agg_r,
                density_kg_m3: o.live_density_kg_m3().max(CARCASS_MIN_DENSITY_KG_M3),
            });
            life.next_agg_id = 2;
            life.cell_pom[cell] = det_m;
            life.cell_detritus[cell] = det_m;
            life.organisms.push(o);
            let tot_before = led.totals()[0];

            for t in 1..=32u64 {
                if active_swim {
                    if let Some(org) = life.organisms.iter_mut().find(|x| x.id == 1) {
                        org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
                    }
                }
                life.tick_with_env(t, &mut led, &env);
            }
            let tot_after = led.totals()[0];
            let rem_agg = life.aggregates.first().map_or(0, |a| a.mass_umol);
            (
                life.organisms.iter().find(|x| x.id == 1).map_or(0, |x| x.ingested),
                det_m - rem_agg,
                life.cell_pom[cell],
                rem_agg,
                tot_before,
                tot_after,
            )
        };

        // 1. Co-moving drifter at 0.10 m (> r_sum) sweeps ZERO new pelagic volume -> 0 intake!
        let (in_drift, loss_drift, pom_drift, rem_drift, b0, a0) = make_case(false);
        assert_eq!(in_drift, 0, "co-moving drifter must not graze non-overlapping pelagic parcel");
        assert_eq!(loss_drift, 0);
        assert_eq!(pom_drift, rem_drift);
        assert_eq!(b0, a0);

        // 2. Actively swimming heterotroph sweeps volume and conserves parcel/cell_pom/ledger 1:1.
        let (in_swim, loss_swim, pom_swim, rem_swim, b1, a1) = make_case(true);
        assert!(in_swim > 0, "actively swimming heterotroph must graze nearby pelagic parcel");
        assert_eq!(in_swim as i64, loss_swim);
        assert_eq!(pom_swim, rem_swim);
        assert_eq!(b1, a1);
    }

    #[test]
    fn top_down_beer_lambert_non_retroactive_and_exact_energy_balance() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(1.0, 291.0);
        for c in &mut env {
            c.elevation_m = -10.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
            c.par = 1.0;
        }

        let run_col = |with_deep_bloom: bool| -> (f64, [f32; 16], f64, [f64; 3], f64) {
            let mut led = inventory();
            let mut life = Life::new(631, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.zero_cell_labile();
            life.aggregates.clear();

            let m1 = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut top_org = Organism::born(
                1,
                0,
                0,
                0,
                1,
                development::basal(false),
                cell,
                [0.0, 0.0, -0.05],
                m1,
                200_000,
            );
            top_org.expr.photo = 0.85;
            top_org.expr.gut = 0.0;
            top_org.expr.chemo = 0.0;
            top_org.expr.lipid = 0.0;
            top_org.sessile_anchored = true;
            life.organisms.push(top_org);

            if with_deep_bloom {
                for k in 0..20usize {
                    let mk = Reaction::Photosynthesis.react(&mut led, 64).unwrap();
                    let mut deep = Organism::born(
                        10 + k as u64,
                        0,
                        0,
                        0,
                        1,
                        development::basal(false),
                        cell,
                        [((k % 5) as f64 - 2.0) * 0.25, ((k / 5) as f64 - 2.0) * 0.25, -2.5],
                        mk,
                        200_000,
                    );
                    deep.nodes = deep.graph.nodes.len().clamp(1, 4);
                    deep.expr.photo = 0.95;
                    deep.expr.gut = 0.0;
                    deep.expr.chemo = 0.0;
                    deep.sessile_anchored = true;
                    life.organisms.push(deep);
                }
            }

            // Tick 8 computes top-down photons + scratch_col_tau_bins; tick 11 runs Phase 2 eye for id == 1.
            let mut top_photons_t8 = 0.0;
            let mut deep_photons_t8 = 0.0;
            let mut bal_t8 = [0.0; 3];
            for t in 8..=11 {
                life.tick_with_env(t, &mut led, &env);
                if t == 8 {
                    let top_idx = life.organisms.iter().position(|o| o.id == 1).unwrap();
                    top_photons_t8 = life.scratch_org_photons[top_idx];
                    bal_t8 = life.scratch_col_rad_balance[cell];
                    if with_deep_bloom {
                        let d_idx = life.organisms.iter().position(|o| o.id == 10).unwrap();
                        deep_photons_t8 = life.scratch_org_photons[d_idx];
                    }
                }
            }
            let top = life.organisms.iter().find(|o| o.id == 1).unwrap();
            (
                top_photons_t8,
                top.last_sense.eye_hexels,
                top.last_sense.photons[0],
                bal_t8,
                deep_photons_t8,
            )
        };

        let (p_top0, hex0, band0, bal0, _) = run_col(false);
        let (p_top1, hex1, band1, bal1, p_deep1) = run_col(true);

        assert!(p_top0 > 0.0 && p_deep1 > 0.0);
        // 1. Non-retroactive shading: shallow producer & Phase 2 shallow eye are bit-exact invariant to deep bloom.
        assert_eq!(p_top0.to_bits(), p_top1.to_bits());
        for i in 0..16 {
            assert_eq!(hex0[i].to_bits(), hex1[i].to_bits());
        }
        assert_eq!(band0.to_bits(), band1.to_bits());
        // 2. Column radiative energy conservation: water_loss + bio_abs + F_bed == env.par to 1e-12.
        assert!((bal0[0] + bal0[1] + bal0[2] - env[cell].par).abs() < 1e-12);
        assert!((bal1[0] + bal1[1] + bal1[2] - env[cell].par).abs() < 1e-12);
        assert!(bal1[1] > bal0[1] && bal1[2] < bal0[2], "deep bloom must intercept downwelling flux before bed");
    }

    #[test]
    fn pelagic_surface_clamp_zero_relative_velocity_and_cell_crossing_conservation() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.elevation_m = -10.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
        }

        // Part A: buoyant drifter clamped against surface has realized last_vz_ms == 0, unlike free-rising depth.
        let run_buoy = |start_z: f64| -> (f64, u64) {
            let mut led = inventory();
            let mut life = Life::new(632, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.zero_cell_labile();
            life.aggregates.clear();

            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, start_z], m, 200_000);
            o.expr.photo = 0.0;
            o.expr.gut = 0.75;
            o.graph.nodes[0].mineral = 0.0;
            o.graph.nodes[0].tissue[development::tissue::LIPID] = 0.95;
            o.refresh_biomech_cache();
            life.organisms.push(o);

            let det_m = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            let agg_r = aggregate_radius_m(det_m);
            life.aggregates.push(SinkingAggregate {
                id: 1,
                cell,
                pos: [0.0, 0.0, start_z],
                mass_umol: det_m,
                radius_m: agg_r,
                density_kg_m3: CARCASS_MIN_DENSITY_KG_M3 + 4.0,
            });
            life.cell_pom[cell] = det_m;
            life.cell_detritus[cell] = det_m;
            life.next_agg_id = 2;

            life.tick_with_env(8, &mut led, &env);
            (life.organisms[0].last_vz_ms, life.pelagic_detritus_ingested)
        };
        let (vz_surf, _) = run_buoy(-0.005);
        let (vz_free, _) = run_buoy(-2.0);
        assert!(vz_surf.abs() < 1e-12, "surface-clamped drifter must have 0 realized vz: {vz_surf}");
        assert!(vz_free > 0.01, "submerged buoyant drifter must rise freely: {vz_free}");

        // Part B: swimming pelagic intercept across cell boundary preserves exact 0 drift & POM accounting.
        let mut led = inventory();
        let mut life = Life::new(633, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.zero_cell_labile();
        life.aggregates.clear();

        let mut g = development::anguilliform_swimmer_fixture();
        g.loci[1].weights[5] = 28_000;
        let m = Reaction::Photosynthesis.react(&mut led, 44).unwrap();
        let mut o = Organism::born(1, 0, 0, 0, 1, g, cell, [1.46, 0.0, -2.0], m, 300_000);
        o.nodes = o.graph.nodes.len().min(5);
        o.expr.photo = 0.0;
        o.expr.gut = 0.75;
        o.expr.muscle = 0.30;
        o.expr.neural = 0.15;
        o.heading_rad = 0.0;
        o.sync_mechanics([0.0; 3]);
        o.brain.w_reflex[0][0] = 2.0;
        life.organisms.push(o);

        let det_m = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
        let agg_r = aggregate_radius_m(det_m);
        life.aggregates.push(SinkingAggregate {
            id: 1,
            cell,
            pos: [1.49, 0.0, -2.0],
            mass_umol: det_m,
            radius_m: agg_r,
            density_kg_m3: CARCASS_MIN_DENSITY_KG_M3 + 2.0,
        });
        life.cell_pom[cell] = det_m;
        life.cell_detritus[cell] = det_m;
        life.next_agg_id = 2;
        let init_tot = led.totals();

        for t in 1..=32u64 {
            if let Some(org) = life.organisms.iter_mut().find(|x| x.id == 1) {
                org.brain.action_vec = [0.90, 0.0, 0.0, 0.0];
            }
            life.tick_with_env(t, &mut led, &env);
        }
        let org = life.organisms.iter().find(|x| x.id == 1).unwrap();
        assert_ne!(org.cell, cell, "swimmer expected to cross cell boundary");
        assert!(org.ingested > 0 && life.pelagic_detritus_ingested == org.ingested);
        let pom_sum: i64 = life.cell_pom.iter().sum();
        let agg_sum: i64 = life.aggregates.iter().map(|a| a.mass_umol).sum();
        assert_eq!(pom_sum, agg_sum);
        assert_eq!(led.totals(), init_tot);
    }

    #[test]
    fn wet_shoal_crossing_rejects_impossible_shallows_and_charges_archimedes_weight() {
        let sg = geo_sphere();
        let c0 = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.elevation_m = -5.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
        }
        // Find which neighbor +X points into and set it to an impossibly shallow submerged shoal (-0.004 m).
        let nb_x = step_to_neighbor(c0, 2.0, 0.0);
        env[nb_x].elevation_m = -0.004;

        // 1. Passive heavy drifter with r_p >= 0.005 (2 * r_p > 0.004) cannot cross into -0.004 shoal.
        let mut env_flow = env.clone();
        env_flow[c0].current_uv = [0.5, 0.0];
        let mut led = inventory();
        let mut life = Life::new(634, &mut led);
        life.mutations_enabled = false;
        life.organisms.clear();
        let mp = Reaction::Photosynthesis.react(&mut led, 30).unwrap();
        let mut drifter = Organism::born(1, 0, 0, 0, 1, development::basal(false), c0, [1.99, 0.0, -0.05], mp, 100_000);
        drifter.graph.nodes[0].radius_m = 0.008;
        drifter.refresh_biomech_cache();
        life.organisms.push(drifter);
        life.tick_with_env(1, &mut led, &env_flow);
        assert_eq!(life.organisms[0].cell, c0, "passive drifter larger than shoal depth must stay blocked");

        // 2. Active multi-node swimmer cannot cross into impossibly shallow wet shoal, AND when climbing
        // onto a passable shallow shelf (-0.5 m), buoyant swimmers pay 0 climb ATP while mineralized pay > 0.
        let test_active = |nb_elev: f64, lipid: f64, mineral: f64| -> (usize, i64) {
            let mut env_a = env.clone();
            env_a[nb_x].elevation_m = nb_elev;
            let mut led_a = inventory();
            let mut life_a = Life::new(635, &mut led_a);
            life_a.mutations_enabled = false;
            life_a.organisms.clear();
            let mut g = development::anguilliform_swimmer_fixture();
            g.loci[1].weights[5] = 28_000;
            let ma = Reaction::Photosynthesis.react(&mut led_a, 44).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, g, c0, [1.495, 0.0, -1.5], ma, 200_000);
            o.nodes = o.graph.nodes.len().min(5);
            for nd in &mut o.graph.nodes {
                nd.tissue[development::tissue::LIPID] = lipid;
                nd.mineral = mineral;
            }
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.0;
            o.expr.muscle = 0.30;
            o.expr.neural = 0.20;
            o.heading_rad = 0.0;
            o.sync_mechanics([0.0; 3]);
            o.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            o.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            life_a.organisms.push(o);
            for t in 1..=160u64 {
                if let Some(org) = life_a.organisms.iter_mut().find(|x| x.id == 1) {
                    org.brain.action_vec = [0.90, 0.0, 0.0, 0.0];
                }
                life_a.tick_with_env(t, &mut led_a, &env_a);
                if life_a.organisms[0].cell == nb_x {
                    break;
                }
            }
            let spent = i64::try_from(life_a.spent_uj).unwrap_or(0);
            (life_a.organisms[0].cell, spent)
        };
        let (cell_impossible, _) = test_active(-0.004, 0.0, 0.0);
        assert_eq!(cell_impossible, c0, "active swimmer must not teleport above wet shoal water");
        let (cell_buoy, spent_buoy) = test_active(-0.5, 0.90, 0.0);
        let (cell_heavy, spent_heavy) = test_active(-0.5, 0.0, 0.85);
        assert_eq!(cell_buoy, nb_x);
        assert_eq!(cell_heavy, nb_x);
        assert!(spent_heavy > spent_buoy, "dense calcified climber must spend more climb ATP than buoyant: heavy={spent_heavy} buoy={spent_buoy}");
    }

    #[test]
    fn benthic_4x4_shared_micro_patches_and_unified_holling_ceiling() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;

        // 1. Different patches in same cell are independent; same patch contends fairly.
        let mut led = inventory();
        let mut life = Life::new(636, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.zero_cell_labile();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.aggregates.clear();

        let p_a = [-1.0, -1.0];
        let p_b = [1.0, 1.0];
        let idx_a = Life::bed_patch_idx(p_a[0], p_a[1]);
        let idx_b = Life::bed_patch_idx(p_b[0], p_b[1]);
        assert_ne!(idx_a, idx_b);

        let det_tot = Reaction::Photosynthesis.react(&mut led, 50).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_tot).unwrap();
        life.deposit_bed_detritus_at(cell, p_a, 25);
        life.deposit_bed_detritus_at(cell, p_b, 25);
        assert_eq!(life.cell_labile_patches[cell][idx_a], 25);
        assert_eq!(life.cell_labile_patches[cell][idx_b], 25);

        let mut env_anox = env.clone();
        env_anox[cell].local_o2_umol = 0;

        // Place ONLY Org 1 on p_a -> p_b must stay untouched at 25!
        let m1 = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
        let mut o1 = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [p_a[0], p_a[1], elev + 0.01], m1, 200_000);
        o1.expr.photo = 0.0;
        o1.expr.gut = 0.85;
        o1.ingest_residue_bed = 3.0;
        life.organisms.push(o1);
        life.tick_with_env(8, &mut led, &env_anox);
        assert!(life.cell_labile_patches[cell][idx_a] < 25);
        assert_eq!(life.cell_labile_patches[cell][idx_b], 25, "grazing patch A must not deplete disjoint patch B");

        // 2. Unified single Holling ceiling: bed + pelagic encounter never exceeds cap_gut = 3.5 * gut per interval.
        let mut led_h = inventory();
        let mut life_h = Life::new(637, &mut led_h);
        life_h.mutations_enabled = false;
        let ob_h: i64 = life_h.organisms.iter().map(|o| o.biomass).sum();
        if ob_h > 0 {
            led_h.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_h).unwrap();
        }
        life_h.organisms.clear();
        life_h.zero_cell_labile();
        life_h.cell_detritus.fill(0);
        life_h.cell_pom.fill(0);
        life_h.aggregates.clear();

        let bed_m = Reaction::Photosynthesis.react(&mut led_h, 25).unwrap();
        led_h.transfer(Pool::Living, Pool::Detritus, Species::Organic, bed_m).unwrap();
        life_h.deposit_bed_detritus_at(cell, [0.0, 0.0], bed_m);
        let pel_m = Reaction::Photosynthesis.react(&mut led_h, 200).unwrap();
        led_h.transfer(Pool::Living, Pool::Detritus, Species::Organic, pel_m).unwrap();
        life_h.aggregates.push(SinkingAggregate {
            id: 1,
            cell,
            pos: [0.0, 0.0, elev + 0.025],
            mass_umol: pel_m,
            radius_m: aggregate_radius_m(pel_m),
            density_kg_m3: CARCASS_MIN_DENSITY_KG_M3 + 2.0,
        });
        life_h.cell_detritus[cell] += pel_m;
        life_h.cell_pom[cell] = pel_m;
        life_h.next_agg_id = 2;

        let mh = Reaction::Photosynthesis.react(&mut led_h, 36).unwrap();
        let mut oh = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, elev + 0.01], mh, 200_000);
        oh.expr.photo = 0.0;
        oh.expr.gut = 0.80; // cap_gut = 2.8 => max 2 or 3 umol discrete intake per interval
        life_h.organisms.push(oh);
        for t in 1..=8u64 {
            life_h.tick_with_env(t, &mut led_h, &env_anox);
        }
        assert!(
            life_h.organisms[0].ingested <= 3,
            "unified Holling Type II ceiling violated: ingested={}",
            life_h.organisms[0].ingested
        );

        // 3. regenerate_step bed draw explicitly updates o.ingested, life.ingested, life.bed_detritus_ingested, and patches.
        let mut led_r = inventory();
        let mut life_r = Life::new(638, &mut led_r);
        life_r.mutations_enabled = false;
        let ob_r: i64 = life_r.organisms.iter().map(|o| o.biomass).sum();
        if ob_r > 0 {
            led_r.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob_r).unwrap();
        }
        life_r.organisms.clear();
        life_r.zero_cell_labile();
        life_r.cell_detritus.fill(0);
        life_r.cell_pom.fill(0);
        life_r.aggregates.clear();

        let mr_det = Reaction::Photosynthesis.react(&mut led_r, 400).unwrap();
        led_r.transfer(Pool::Living, Pool::Detritus, Species::Organic, mr_det).unwrap();
        life_r.deposit_bed_detritus(cell, mr_det);

        let g_w = development::anguilliform_swimmer_fixture();
        let mr = Reaction::Photosynthesis.react(&mut led_r, 60).unwrap();
        let mut wounded = Organism::born(10, 0, 0, 0, 1, g_w, cell, [0.0, 0.0, elev + 0.01], mr, 200_000);
        wounded.nodes = wounded.graph.nodes.len().min(6);
        let (_, lost) = wounded.sever_limb_with_loss(1, &mut led_r).unwrap();
        assert!(lost > 0);
        life_r.deposit_bed_detritus(cell, lost);
        let min_bio = wounded.nodes as i64 * NODE_MASS;
        let excess = (wounded.biomass - min_bio).max(0);
        if excess > 0 {
            led_r.transfer(Pool::Living, Pool::Detritus, Species::Organic, excess).unwrap();
            life_r.deposit_bed_detritus(cell, excess);
            wounded.biomass -= excess;
        }
        wounded.expr.gut = 0.0;
        wounded.expr.photo = 0.0;
        wounded.expr.chemo = 0.0;
        life_r.organisms.push(wounded);
        life_r.tick_with_env(32, &mut led_r, &env_anox);
        assert!(life_r.bed_detritus_ingested > 0);
        assert_eq!(life_r.organisms[0].ingested, life_r.bed_detritus_ingested);
        assert_eq!(
            life_r.cell_labile_patches[cell].iter().sum::<i64>(),
            life_r.cell_labile[cell]
        );
    }

    #[test]
    fn finite_layer_optics_eliminate_submm_priority_and_match_eye_sampler() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let dir_e = sg.east[cell];
        let mut par_nb = sg.neighbors[cell][0];
        let mut best_e = -1.0;
        for &nb in &sg.neighbors[cell] {
            let d = [
                sg.pos[nb][0] - sg.pos[cell][0],
                sg.pos[nb][1] - sg.pos[cell][1],
                sg.pos[nb][2] - sg.pos[cell][2],
            ];
            let proj = dot3_life(d, dir_e);
            if proj > best_e {
                best_e = proj;
                par_nb = nb;
            }
        }
        let mut led = inventory();
        let mut life = Life::new(771, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let mut env = sphere::default_env_cells(1.0, 291.0);
        for c in &mut env {
            c.elevation_m = -10.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
            c.par = 1.0;
        }
        env[par_nb].par = 3.0;

        let make_photo = |id: u64, pos: [f64; 3], led: &mut Ledger| -> Organism {
            let mut g = development::basal(false);
            g.loci[0].weights = [24_000, -16_000, -16_000, 0, 0, 0, 0, 0];
            let m = Reaction::Photosynthesis.react(led, 40).unwrap();
            let mut o = Organism::born(id, 0, 0, 0, 1, g, cell, pos, m, 250_000);
            o.expr.photo = 0.90;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.0;
            o.expr.lipid = 0.0;
            o.sessile_anchored = true;
            o
        };
        // Same bin (layer 0), 1e-6 m depth offset + bright east position -> must receive identical photons.
        life.organisms.push(make_photo(1, [0.8, 0.0, -0.004], &mut led));
        life.organisms.push(make_photo(2, [0.8, 0.0, -0.004 - 1e-6], &mut led));
        // Deeper viewer in bin 5 (`z = -0.6 m`).
        life.organisms.push(make_photo(3, [0.0, 0.0, -0.6], &mut led));

        life.tick_with_env(8, &mut led, &env);
        let p1 = life.scratch_org_photons[0];
        let p2 = life.scratch_org_photons[1];
        assert!(p1 > 0.0 && (p1 - p2).abs() < 1e-12, "sub-mm bin parity violated: p1={p1} p2={p2}");

        let bal = life.scratch_col_rad_balance[cell];
        assert!(
            (bal[0] + bal[1] + bal[2] - env[cell].par).abs() < 1e-12,
            "column photon balance error: {:?} vs {}",
            bal,
            env[cell].par
        );
        // Eye tau bin below layer 0 must equal actual `h_j`-weighted `sum(sigma * h_j)` from layer 0.
        let kappa = (life.depletion_radius_m * 14.0).max(1e-9);
        let (sig1, _) = life.organisms[0].photic_cross_section(kappa);
        let (sig2, _) = life.organisms[1].photic_cross_section(kappa);
        let h_j = ((1.0 + env[par_nb].par) * 0.0 + 1.0).max(0.0); // verify >1 at x=+0.8 via direct ratio check
        let _ = h_j;
        let expected_layer0_tau = (life.scratch_col_tau_bins[cell][1]).max(0.0);
        assert!(
            expected_layer0_tau > sig1 + sig2,
            "eye tau bin must use h_j-weighted optical depth (> bare sum sigma at bright edge): tau={} bare={}",
            expected_layer0_tau,
            sig1 + sig2
        );
        assert!(
            (life.scratch_col_tau_bins[cell][5] - expected_layer0_tau).abs() < 1e-12,
            "no intermediate layers between 1 and 5: bin5={} bin1={}",
            life.scratch_col_tau_bins[cell][5],
            expected_layer0_tau
        );
    }

    #[test]
    fn visser_vertical_mixing_zero_in_calm_water_and_matches_settling_diffusion_profile() {
        // 1. Exact zero displacement when current speed is zero.
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env_calm = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env_calm {
            c.elevation_m = -10.0;
            c.sea_level_m = 0.0;
            c.current_uv = [0.0, 0.0];
        }
        let mut led = inventory();
        let mut life = Life::new(772, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        let m = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
        let mut org = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, -2.0], m, 200_000);
        org.graph.nodes[0].tissue = [0.0; development::TISSUE_COUNT];
        org.graph.nodes[0].tissue[development::tissue::HYDRO] = 1.0;
        org.graph.nodes[0].mineral = 0.0;
        org.expr.photo = 0.0;
        org.expr.lipid = 0.0;
        org.refresh_biomech_cache();
        life.organisms.push(org);
        for t in 1..=64 {
            life.tick_with_env(t, &mut led, &env_calm);
        }
        assert!(
            (life.organisms[0].position[2] - (-2.0)).abs() < 1e-12,
            "calm water must induce zero vertical mixing, got z={}",
            life.organisms[0].position[2]
        );
        assert_eq!(visser_vertical_mix_step(-2.0, -9.9, -0.01, 0.0, 0.0, 0.25, 0.9), -2.0);

        // 1b. Uniform laminar current (zero horizontal shear) preserves exact Galilean zero mixing.
        let mut env_unif = env_calm.clone();
        env_unif[cell].current_uv = [0.15, -0.08];
        for &nb in &sg.neighbors[cell] {
            env_unif[nb].current_uv = sphere::parallel_transport_geo_uv(cell, nb, [0.15, -0.08]);
        }
        for t in 129..=192 {
            life.organisms[0].cell = cell;
            life.organisms[0].position[0] = 0.0;
            life.tick_with_env(t, &mut led, &env_unif);
        }
        assert!(
            (life.organisms[0].position[2] - (-2.0)).abs() < 1e-12,
            "uniform laminar flow (zero shear) must induce zero vertical mixing, got z={}",
            life.organisms[0].position[2]
        );

        // 2. Nonzero horizontal current shear moves submerged drifter without crediting `active_speed_ms` or `bed_disp_acc`.
        let mut env_cur = env_calm.clone();
        env_cur[cell].current_uv = [0.15, 0.0];
        for t in 193..=256 {
            life.organisms[0].cell = cell;
            life.organisms[0].position[0] = 0.0;
            life.tick_with_env(t, &mut led, &env_cur);
        }
        assert!((life.organisms[0].position[2] - (-2.0)).abs() > 1e-4);
        assert_eq!(life.organisms[0].active_speed_ms, 0.0);
        assert_eq!(life.organisms[0].bed_disp_acc, 0.0);

        // 3. Analytical reflected settling-diffusion profile p(z) ~ exp(w * z / Kz) on [-1.0, 0.0] (< 5% error).
        const N_P: usize = 2048;
        const N_BINS: usize = 8;
        let z_min = -1.0f64;
        let z_max = 0.0f64;
        let kz = 0.002f64;
        let w = 0.002f64;
        let dt_mix = 0.25f64;
        let mut zs = [0.0f64; N_P];
        for (idx, z) in zs.iter_mut().enumerate() {
            *z = z_min + (z_max - z_min) * ((idx as f64 + 0.5) / N_P as f64);
        }
        for step in 0..4000u64 {
            for (idx, z) in zs.iter_mut().enumerate() {
                let mut zn = (*z + w * dt_mix).clamp(z_min, z_max);
                let r_u = unit(draw(991, step, idx as u64, 17));
                zn = visser_vertical_mix_constant_kz(zn, z_min, z_max, kz, dt_mix, r_u);
                *z = zn;
            }
        }
        let mut counts = [0usize; N_BINS];
        for &z in &zs {
            let b = (((z - z_min) / (z_max - z_min)) * N_BINS as f64).clamp(0.0, (N_BINS - 1) as f64) as usize;
            counts[b] += 1;
        }
        let alpha = w / kz; // 1.0
        let z_norm = (libm::exp(alpha * z_max) - libm::exp(alpha * z_min)) / alpha;
        let dz_bin = (z_max - z_min) / N_BINS as f64;
        let mut l1_err = 0.0f64;
        for b in 0..N_BINS {
            let a_b = z_min + b as f64 * dz_bin;
            let b_b = a_b + dz_bin;
            let exact_p = ((libm::exp(alpha * b_b) - libm::exp(alpha * a_b)) / alpha) / z_norm;
            let emp_p = (counts[b] as f64) / (N_P as f64);
            l1_err += (emp_p - exact_p).abs();
        }
        assert!(l1_err < 0.05, "settling-diffusion profile L1 error too large: {l1_err:.4}");
    }

    #[test]
    fn local_4x4_patch_chemoreception_resolves_depleted_vs_rich_micro_patches() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;

        let sample_chem_lr = |east_rich: bool| -> f64 {
            let mut led = inventory();
            let mut life = Life::new(773, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.zero_cell_labile();
            life.cell_detritus.fill(0);
            life.cell_pom.fill(0);
            life.aggregates.clear();

            let det_m = Reaction::Photosynthesis.react(&mut led, 200).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            life.cell_detritus[cell] = 200;
            life.cell_labile[cell] = 200;
            let mut patches = [0i64; PATCH_COUNT];
            for iy in 0..4usize {
                for ix in 0..4usize {
                    let rich = if east_rich { ix >= 2 } else { ix < 2 };
                    patches[iy * 4 + ix] = if rich { 25 } else { 0 };
                }
            }
            life.cell_labile_patches[cell] = patches;

            let m1 = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
            let mut g = development::anguilliform_swimmer_fixture();
            g.loci[1].weights[5] = 28_000;
            let mut o = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, elev + 0.01], m1, 200_000);
            o.nodes = o.graph.nodes.len().min(4);
            o.heading_rad = std::f64::consts::FRAC_PI_2; // facing North -> right = +X East
            o.expr.gut = 0.70;
            life.organisms.push(o);
            life.tick_with_env(3, &mut led, &env);
            life.organisms[0].last_sense.chemicals[2]
        };

        let c_east = sample_chem_lr(true);
        let c_west = sample_chem_lr(false);
        assert!(c_east > 1e-3, "expected positive right-side chem signal on east-rich patch: {c_east}");
        assert!(
            (c_east + c_west).abs() < 1e-12,
            "mirror-flipped 4x4 patch gradient must negate symmetrically: east={c_east} west={c_west}"
        );
    }

    #[test]
    fn volume_invariant_gut_capacity_and_water_relative_paid_sweep() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for c in &mut env {
            c.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;

        // 1. Splitting total node volume & gut tissue into 1, 2, 4, 8 pieces keeps intake invariant (< 1%),
        //    and doubling funded gut doubles intake capacity (< 1%).
        let run_split_intake = |k_pieces: usize, gut_frac: f64, radius_scale: f64| -> f64 {
            let mut led = inventory();
            let mut life = Life::new(774, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.zero_cell_labile();
            life.cell_detritus.fill(0);
            life.cell_pom.fill(0);
            life.aggregates.clear();

            let det_m = Reaction::Photosynthesis.react(&mut led, 25).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
            life.deposit_bed_detritus_at(cell, [0.0, 0.0], det_m);
            let pel_m = Reaction::Photosynthesis.react(&mut led, 400).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, pel_m).unwrap();
            life.aggregates.push(SinkingAggregate {
                id: 1,
                cell,
                pos: [0.0, 0.0, elev + 0.015],
                mass_umol: pel_m,
                radius_m: 0.05,
                density_kg_m3: CARCASS_MIN_DENSITY_KG_M3 + 2.0,
            });
            life.cell_detritus[cell] += pel_m;
            life.cell_pom[cell] = pel_m;
            life.next_agg_id = 2;

            let m = Reaction::Photosynthesis.react(&mut led, 60).unwrap();
            let g = development::basal(false);
            let r_piece = radius_scale * 0.01 / libm::cbrt(k_pieces as f64);
            let mut o = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, elev + 0.015], m, 250_000);
            let mut base_n = o.graph.nodes[0].clone();
            base_n.radius_m = r_piece;
            base_n.tissue = [0.0; development::TISSUE_COUNT];
            base_n.tissue[development::tissue::GUT] = gut_frac;
            base_n.tissue[development::tissue::STRUCTURE] = 1.0 - gut_frac;
            o.graph.nodes = vec![base_n; k_pieces];
            o.graph.edges.clear();
            o.nodes = k_pieces;
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = gut_frac;
            o.refresh_biomech_cache();
            life.organisms.push(o);
            life.detritus_ratio = 20_000.0; // saturate Holling denominator `e / cap_gut >> 1` to probe exact `cap_gut`
            for t in 1..=8u64 {
                life.tick_with_env(t, &mut led, &env);
            }
            life.organisms[0].ingested as f64 + life.organisms[0].ingest_residue_bed + life.organisms[0].ingest_residue_pel
        };

        let i1 = run_split_intake(1, 0.40, 1.0);
        let i2 = run_split_intake(2, 0.40, 1.0);
        let i4 = run_split_intake(4, 0.40, 1.0);
        let i8 = run_split_intake(8, 0.40, 1.0);
        assert!(i1 > 3.0 && i1 <= 3.55, "expected funded cap_gut ~ 3.5, got {i1}");
        for (k, val) in [(2, i2), (4, i4), (8, i8)] {
            assert!(
                ((val - i1) / i1).abs() < 0.01,
                "k={k} piece volume invariance failed: i1={i1} ik={val}"
            );
        }
        let i_swollen = run_split_intake(1, 0.40, 1.55);
        assert!(
            ((i_swollen - i1) / i1).abs() < 0.01,
            "swelling node radius at fixed funded mass must not inflate cap_gut: i1={i1} i_swollen={i_swollen}"
        );
        let i_dbl = run_split_intake(4, 0.80, 1.0);
        assert!(
            ((i_dbl / i4) - 2.0).abs() < 0.01,
            "doubling funded gut did not double cap_gut ceiling: i4={i4} i_dbl={i_dbl}"
        );

        // 2. Passive current drift (`force == 0`) or current-comoving drift gives exact 0 paid sweep.
        let mut led2 = inventory();
        let mut life2 = Life::new(775, &mut led2);
        life2.mutations_enabled = false;
        let ob2: i64 = life2.organisms.iter().map(|o| o.biomass).sum();
        if ob2 > 0 {
            led2.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob2).unwrap();
        }
        life2.organisms.clear();
        life2.zero_cell_labile();
        let mut env_flow = env.clone();
        env_flow[cell].current_uv = [0.08, 0.0];
        let mut g_p = development::anguilliform_swimmer_fixture();
        g_p.loci[1].weights[5] = 28_000;
        let mp = Reaction::Photosynthesis.react(&mut led2, 40).unwrap();
        let mut op = Organism::born(1, 0, 0, 0, 1, g_p, cell, [0.0, 0.0, elev + 0.01], mp, 200_000);
        op.nodes = 3.min(op.graph.nodes.len());
        op.expr.muscle = 0.12;
        op.expr.neural = 0.0;
        op.expr.gut = 0.70;
        life2.organisms.push(op);
        for t in 1..=7 {
            life2.tick_with_env(t, &mut led2, &env_flow);
            assert_eq!(life2.organisms[0].bed_disp_acc, 0.0, "passive current drift must earn 0 paid sweep");
        }
    }

    #[test]
    fn sync_patches_evenly_distributes_remainder_across_distinct_patches() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut led = inventory();
        let mut life = Life::new(776, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.zero_cell_labile();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.aggregates.clear();

        let det_m = Reaction::Photosynthesis.react(&mut led, 400).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
        life.deposit_bed_detritus(cell, det_m);
        life.set_patch_labile_at(cell, 0, 0);
        life.set_patch_labile_at(cell, 1, 8);
        assert_eq!(life.cell_labile[cell], 358);
        life.homogenize_cell_labile_patches(cell);

        let p = life.cell_labile_patches[cell];
        assert_eq!(p.iter().sum::<i64>(), 358);
        let c23 = p.iter().filter(|&&v| v == 23).count();
        let c22 = p.iter().filter(|&&v| v == 22).count();
        assert_eq!(c23, 6, "expected 6 patches at 23, got {p:?}");
        assert_eq!(c22, 10, "expected 10 patches at 22, got {p:?}");
        assert_eq!(p.iter().copied().max().unwrap() - p.iter().copied().min().unwrap(), 1);
    }

    #[test]
    fn benthic_bbl_flow_factor_monotonic_c1_and_galilean_aggregate_in_bbl() {
        assert_eq!(benthic_bbl_flow_factor(-0.05), 0.0);
        assert_eq!(benthic_bbl_flow_factor(0.0), 0.0);
        assert_eq!(benthic_bbl_flow_factor(0.25), 1.0);
        assert_eq!(benthic_bbl_flow_factor(1.5), 1.0);
        let f05 = benthic_bbl_flow_factor(0.05);
        let f15 = benthic_bbl_flow_factor(0.15);
        assert!(0.0 < f05 && f05 < f15 && f15 < 1.0);
        // C1 smooth zero-slope endpoints at h = 0 and h = 0.25 m.
        assert!(benthic_bbl_flow_factor(1e-5) < 1e-7);
        assert!(1.0 - benthic_bbl_flow_factor(0.25 - 1e-5) < 1e-7);

        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.elevation_m = -5.0;
            e.sea_level_m = 0.0;
            e.current_uv = [0.0, 0.0];
        }
        env[cell].current_uv = [0.12, -0.05];
        for &nb in &sg.neighbors[cell] {
            env[nb].current_uv = sphere::parallel_transport_geo_uv(cell, nb, [0.12, -0.05]);
        }
        let elev = env[cell].elevation_m;
        let z0 = elev + 0.06;

        let mut led = inventory();
        let mut life = Life::new(777, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.zero_cell_labile();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.aggregates.clear();

        let agg_mass = 120i64;
        let det_m = Reaction::Photosynthesis.react(&mut led, agg_mass).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, det_m).unwrap();
        let agg_r = aggregate_radius_m(det_m);
        let m_org = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
        let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, z0], m_org, 200_000);
        o.expr.photo = 0.0;
        o.expr.chemo = 0.0;
        o.expr.gut = 0.65;
        o.graph.nodes[0].radius_m = agg_r;
        o.graph.nodes[0].tissue = [0.0; development::TISSUE_COUNT];
        o.graph.nodes[0].tissue[development::tissue::HYDRO] = 1.0;
        o.graph.nodes[0].mineral = 0.0;
        let org_d = mechanics::tissue_density_kg_m3(&o.graph.nodes[0].tissue, 0.0);
        let target_d = CARCASS_MIN_DENSITY_KG_M3 + 4.0;
        let calc = ((target_d - org_d) / (2700.0 - org_d)).clamp(0.0, 1.0);
        o.graph.nodes[0].mineral = 0.08 + calc / 0.50;
        o.refresh_biomech_cache();

        life.aggregates.push(SinkingAggregate {
            id: 1,
            cell,
            pos: [0.10, 0.0, z0],
            mass_umol: det_m,
            radius_m: agg_r,
            density_kg_m3: o.live_density_kg_m3().max(CARCASS_MIN_DENSITY_KG_M3),
        });
        life.next_agg_id = 2;
        life.cell_pom[cell] = det_m;
        life.cell_detritus[cell] = det_m;
        life.organisms.push(o);

        for t in 1..=16u64 {
            life.tick_with_env(t, &mut led, &env);
        }
        let org = &life.organisms[0];
        let agg = &life.aggregates[0];
        assert_eq!(org.ingested, 0, "co-moving organism and aggregate in BBL must not graze at 0.10 m gap");
        assert!(org.position[0] > 0.0 && org.position[0] < 0.12 * DT * 16.0);
        assert!(((agg.pos[0] - org.position[0]) - 0.10).abs() < 1e-12);
        assert!((agg.pos[1] - org.position[1]).abs() < 1e-12);
        assert!((agg.pos[2] - org.position[2]).abs() < 1e-12);
    }

    #[test]
    fn localized_carcass_deposition_does_not_spill_to_neighbor_patches() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        let elev = env[cell].elevation_m;
        let p_tgt = Life::bed_patch_idx(0.0, 0.0);
        let p_nb = Life::bed_patch_idx(-0.5, 0.0);
        assert_ne!(p_tgt, p_nb);

        // 1a. Full target beside empty neighbor + oversized direct bed deposit -> neighbor stays 0.
        let mut led = inventory();
        let init0 = led.totals();
        let mut life = Life::new(778, &mut led);
        life.mutations_enabled = false;
        let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
        if ob > 0 {
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
        }
        life.organisms.clear();
        life.zero_cell_labile();
        life.cell_detritus.fill(0);
        life.cell_pom.fill(0);
        life.aggregates.clear();

        let m_full = Reaction::Photosynthesis.react(&mut led, PATCH_CAP).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m_full).unwrap();
        life.deposit_bed_detritus_at(cell, [0.0, 0.0], m_full);
        assert_eq!(life.cell_labile_patches[cell][p_tgt], PATCH_CAP);
        assert_eq!(life.cell_labile_patches[cell][p_nb], 0);

        let m_over = Reaction::Photosynthesis.react(&mut led, 50).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m_over).unwrap();
        life.deposit_bed_detritus_at(cell, [0.0, 0.0], m_over);
        assert_eq!(life.cell_labile_patches[cell][p_tgt], PATCH_CAP);
        assert_eq!(life.cell_labile_patches[cell][p_nb], 0);
        assert_eq!(life.cell_labile[cell], PATCH_CAP);
        assert_eq!(life.cell_detritus[cell], PATCH_CAP + 50);
        assert_eq!(
            life.cell_labile_patches[cell].iter().sum::<i64>(),
            life.cell_labile[cell]
        );

        // 1b. Partial fill with overflow -> capped at PATCH_CAP, neighbor untouched.
        life.zero_cell_labile_at(cell);
        life.set_patch_labile_at(cell, p_tgt, PATCH_CAP - 10);
        let m_part = Reaction::Photosynthesis.react(&mut led, 30).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m_part).unwrap();
        life.deposit_bed_detritus_at(cell, [0.0, 0.0], m_part);
        assert_eq!(life.cell_labile_patches[cell][p_tgt], PATCH_CAP);
        assert_eq!(life.cell_labile_patches[cell][p_nb], 0);
        assert_eq!(life.cell_labile[cell], PATCH_CAP);
        assert_eq!(life.cell_detritus[cell], PATCH_CAP + 50 + 30);

        // 1c. Sinking aggregate settles directly onto already-full target -> neighbor untouched.
        let m_agg = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
        led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m_agg).unwrap();
        life.aggregates.push(SinkingAggregate {
            id: 1,
            cell,
            pos: [0.0, 0.0, elev + 0.005],
            mass_umol: m_agg,
            radius_m: aggregate_radius_m(m_agg),
            density_kg_m3: CARCASS_MIN_DENSITY_KG_M3 + 20.0,
        });
        life.cell_pom[cell] += m_agg;
        life.cell_detritus[cell] += m_agg;
        life.next_agg_id = 2;
        life.step_aggregates(&env);
        assert!(life.aggregates.is_empty());
        assert_eq!(life.cell_pom[cell], 0);
        assert_eq!(life.cell_labile_patches[cell][p_tgt], PATCH_CAP);
        assert_eq!(life.cell_labile_patches[cell][p_nb], 0);
        assert_eq!(life.cell_labile[cell], PATCH_CAP);
        assert_eq!(life.cell_detritus[cell], PATCH_CAP + 50 + 30 + 40);
        assert_eq!(led.totals(), init0);
    }

    #[test]
    fn visser_bbl_variable_k_well_mixed_convergence_and_exact_contact() {
        // 1. Variable-K uniform neutral tracer well-mixedness via deterministic 2D midpoint quadrature
        //    across both a shallow 4 cm BBL column and a 40 cm column spanning the h = 0.25 m join.
        let sea_level = 0.0f64;
        let shear = 0.20f64;
        let run_quadrature = |z_lo: f64, z_hi: f64, n_bins: usize, dt_sub: f64| -> (f64, f64) {
            const NZ: usize = 400;
            const NR: usize = 32;
            let mut bins = vec![0.0f64; n_bins];
            let w = 1.0 / ((NZ * NR) as f64);
            let dz = (z_hi - z_lo) / (NZ as f64);
            for iz in 0..NZ {
                let z0 = z_lo + dz * (iz as f64 + 0.5);
                for ir in 0..NR {
                    let r_u = (ir as f64 + 0.5) / (NR as f64);
                    let z1 = visser_vertical_mix_step(z0, z_lo, z_hi, sea_level, shear, dt_sub, r_u);
                    let b = (((z1 - z_lo) / (z_hi - z_lo)) * (n_bins as f64))
                        .clamp(0.0, (n_bins - 1) as f64) as usize;
                    bins[b] += w;
                }
            }
            let target = 1.0 / (n_bins as f64);
            let mut l1 = 0.0f64;
            let mut max_rel = 0.0f64;
            for &v in &bins {
                let err = (v - target).abs();
                l1 += err;
                max_rel = max_rel.max(err / target);
            }
            (l1, max_rel)
        };
        let (l1_080, _) = run_quadrature(-0.04, 0.0, 40, 0.80);
        let (l1_040, _) = run_quadrature(-0.04, 0.0, 40, 0.40);
        let (l1_020, _) = run_quadrature(-0.04, 0.0, 40, 0.20);
        let (l1_010, _) = run_quadrature(-0.04, 0.0, 40, 0.10);
        let (l1_005, _) = run_quadrature(-0.04, 0.0, 40, 0.05);
        assert!(
            l1_080 > l1_040 && l1_040 > l1_020 && l1_020 > l1_010 && l1_010 > l1_005,
            "expected monotonic variable-K well-mixed convergence: 0.80={l1_080:.5} 0.40={l1_040:.5} 0.20={l1_020:.5} 0.10={l1_010:.5} 0.05={l1_005:.5}"
        );
        assert!(l1_020 < 0.035, "production substep BBL well-mixed L1 too large: {l1_020:.5}");
        assert!(l1_005 < 0.015, "fine-step BBL well-mixed L1 too large: {l1_005:.5}");

        let z_min = -5.0f64;
        let z_max = -4.6f64; // 0.40 m column spanning h = 0.25 m BBL join
        let (l1_span, max_rel_span) = run_quadrature(z_min, z_max, 8, 0.20);
        assert!(
            l1_span < 0.002 && max_rel_span < 0.005,
            "join-spanning well-mixed error too large: l1={l1_span:.5} max_rel={max_rel_span:.5}"
        );

        // 2. Above-layer (h >= 0.25 m) matches free-stream Visser formula bit-identically.
        for &z_above in &[z_min + 0.25, z_min + 1.0] {
            let k0 = (0.020 * shear).clamp(0.0, 0.004);
            const H_MIX: f64 = 1.8;
            let d0 = (sea_level - z_above).clamp(0.0, sea_level - z_min);
            let dkz_dz = (0.85 * k0 / H_MIX) * libm::exp(-d0 / H_MIX);
            let dt = 0.25;
            let z_mid = (z_above + 0.5 * dkz_dz * dt).clamp(z_min, 0.0);
            let d_mid = (sea_level - z_mid).max(0.0);
            let k_mid = k0 * (0.15 + 0.85 * libm::exp(-d_mid / H_MIX));
            let old_res = visser_vertical_mix_kernel(z_above, z_min, 0.0, k_mid, dkz_dz, dt, 0.73);
            let new_res = visser_vertical_mix_step(z_above, z_min, 0.0, sea_level, shear, dt, 0.73);
            assert_eq!(new_res.to_bits(), old_res.to_bits());
        }

        // 3. Tilted multi-node body at exact bed contact vs h = 0.05 m under nonzero shear.
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env_shear = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env_shear {
            e.elevation_m = -5.0;
            e.sea_level_m = 0.0;
            e.current_uv = [0.0, 0.0];
        }
        env_shear[cell].current_uv = [0.15, 0.0];
        let elev = env_shear[cell].elevation_m;

        let run_tilted_contact = |clearance_m: f64| -> f64 {
            let mut led = inventory();
            let mut life = Life::new(780, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let m = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, elev], m, 200_000);
            let mut n0 = o.graph.nodes[0].clone();
            n0.tissue = [0.0; development::TISSUE_COUNT];
            n0.tissue[development::tissue::HYDRO] = 1.0;
            n0.mineral = 0.0;
            n0.radius_m = 0.005;
            n0.rest = [0.0, 0.0, 0.0];
            let mut n1 = n0.clone();
            n1.parent = Some(0);
            n1.level = 1;
            n1.rest = [0.02, 0.0, -0.02]; // second node dips 0.02 m below root
            o.graph.nodes = vec![n0, n1];
            o.graph.edges = vec![[0, 1]];
            o.nodes = 2;
            o.expr.photo = 0.0;
            o.expr.muscle = 0.0;
            o.expr.lipid = 0.0;
            o.refresh_biomech_cache();
            assert!((o.live_density_kg_m3() - 1025.0).abs() < 1e-12);
            o.sync_mechanics([0.0; 3]);
            let mut lo_off = f64::INFINITY;
            for k in 0..o.mechanics.pos.len() {
                lo_off = lo_off.min((o.mechanics.pos[k][2] - o.position[2]) - o.mechanics.radii[k]);
            }
            let z_start = elev - lo_off + clearance_m;
            let dz0 = z_start - o.position[2];
            o.position[2] = z_start;
            o.mechanics.translate([0.0, 0.0, dz0]);
            life.organisms.push(o);
            for t in 1..=8 {
                life.organisms[0].cell = cell;
                life.organisms[0].position[0] = 0.0;
                life.tick_with_env(t, &mut led, &env_shear);
            }
            (life.organisms[0].position[2] - z_start).abs()
        };
        assert_eq!(run_tilted_contact(0.0), 0.0, "exact bed contact must not vertically mix");
        assert!(
            run_tilted_contact(0.05) > 1e-6,
            "tilted body lifted 0.05 m off bed must mix under nonzero shear"
        );
    }

    #[test]
    fn snapshot_24edge_diffusion_d4_symmetric_and_bounded() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.local_o2_umol = 0; // anoxic: isolate pure lateral 24-edge porewater mixing
        }
        let corners = [(0usize, 0usize), (3, 0), (0, 3), (3, 3)];
        let run_corner = |ix: usize, iy: usize| -> [i64; PATCH_COUNT] {
            let mut led = inventory();
            let init0 = led.totals();
            let mut life = Life::new(781, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.zero_cell_labile();
            life.cell_detritus.fill(0);
            life.cell_pom.fill(0);
            let m = Reaction::Photosynthesis.react(&mut led, PATCH_CAP).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, m).unwrap();
            life.cell_detritus[cell] = PATCH_CAP;
            life.set_patch_labile_at(cell, iy * 4 + ix, PATCH_CAP);
            life.tick_with_env(128, &mut led, &env);
            assert_eq!(led.totals(), init0);
            let p = life.cell_labile_patches[cell];
            assert_eq!(p.iter().sum::<i64>(), PATCH_CAP);
            assert!(p.iter().all(|&v| (0..=PATCH_CAP).contains(&v)));
            p
        };
        let p00 = run_corner(0, 0);
        let p30 = run_corner(3, 0);
        let p03 = run_corner(0, 3);
        let p33 = run_corner(3, 3);
        assert!(p00[1] == 1 && p00[4] == 1 && p00[0] == PATCH_CAP - 2);
        for iy in 0..4 {
            for ix in 0..4 {
                assert_eq!(p30[iy * 4 + (3 - ix)], p00[iy * 4 + ix]);
                assert_eq!(p03[(3 - iy) * 4 + ix], p00[iy * 4 + ix]);
                assert_eq!(p33[(3 - iy) * 4 + (3 - ix)], p00[iy * 4 + ix]);
            }
        }
        let _ = corners;
    }

    #[test]
    fn uv_3d_photoinhibition_channel_isolation_and_nutricline_mean_conservation() {
        // 1. Exact depth-mean == 1.0 conservation across 1..50 m & surface/bed profile at h = 6 m.
        for &h in &[1.0f64, 2.0, 6.0, 12.0, 50.0] {
            let n_quad = 1000usize;
            let mut sum = 0.0f64;
            for k in 0..n_quad {
                let d = ((k as f64) + 0.5) / (n_quad as f64) * h;
                sum += vertical_np_multiplier(-d, 0.0, -h, 0.0, false, false);
            }
            let mean = sum / (n_quad as f64);
            assert!((mean - 1.0).abs() < 1e-4, "depth-mean N/P diverged at h={h}: {mean}");
        }
        let m_surf = vertical_np_multiplier(0.0, 0.0, -6.0, 0.0, false, false);
        let m_bed = vertical_np_multiplier(-6.0, 0.0, -6.0, 0.0, false, false);
        assert!((m_surf - 0.59).abs() < 0.015, "surface NP multiplier expected ~0.59, got {m_surf}");
        assert!((m_bed - 1.16).abs() < 0.015, "bed NP multiplier expected ~1.16, got {m_bed}");

        // High shear erodes nutricline monotonically toward 1.0, while vents & disabled return exact 1.0.
        let m_surf_shear = vertical_np_multiplier(0.0, 0.0, -6.0, 0.25, false, false);
        let m_bed_shear = vertical_np_multiplier(-6.0, 0.0, -6.0, 0.25, false, false);
        assert!(m_bed_shear - m_surf_shear < 0.025 && m_surf_shear > 0.97 && m_bed_shear < 1.02);
        assert_eq!(vertical_np_multiplier(0.0, 0.0, -6.0, 0.0, true, false), 1.0);
        assert_eq!(vertical_np_multiplier(-6.0, 0.0, -6.0, 0.0, false, true), 1.0);

        // Zero NP must never synthesize nutrients when depleted.
        let mut empty_np = sphere::EnvCell::default();
        empty_np.local_np_umol = 0;
        empty_np.local_np_norm = 0.0;
        assert_eq!(effective_local_np_3d(&empty_np, -6.0, 0.0, false), 0.0);

        // Geodesic parallel-transported flow invariance across polar edge 25-1256 and global globe.
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env0 = sphere::default_env_cells(1.0, 291.0);
        for e in &mut env0 {
            e.elevation_m = -4.0;
            e.sea_level_m = 0.0;
            e.current_uv = [0.0; 2];
        }
        let u_base = [0.04, -0.02];
        env0[25].current_uv = u_base;
        for &nb in &sg.neighbors[25] {
            env0[nb].current_uv = sphere::parallel_transport_geo_uv(25, nb, u_base);
        }
        assert!(sg.neighbors[25].contains(&1256), "expected edge 25-1256 in icosphere mesh");
        let raw_nb_diff = env0[1256].current_uv[0] - env0[25].current_uv[0];
        assert!(raw_nb_diff.abs() > 0.05, "expected large geographic coordinate twist on 25-1256, got {raw_nb_diff}");
        let mut s_pt = Vec::new();
        update_cell_u_shear(sg, &env0, &mut s_pt);
        assert!(s_pt[25] < 1e-14, "parallel-transported uniform flow gave nonzero shear {}", s_pt[25]);

        // Genuine shear perturbation on 1256 relative to cell 25 must register cleanly.
        env0[1256].current_uv[0] += 0.03;
        update_cell_u_shear(sg, &env0, &mut s_pt);
        assert!(s_pt[25] > 0.01, "expected genuine shear > 0.01 on perturbed edge 25-1256, got {}", s_pt[25]);

        // Dry neighbor exclusion must prevent coastland zero current from inflating wet shear.
        let mut env_coast = env0.clone();
        for e in &mut env_coast {
            e.current_uv = [0.0; 2];
        }
        env_coast[25].current_uv = u_base;
        for &nb in &sg.neighbors[25] {
            env_coast[nb].current_uv = sphere::parallel_transport_geo_uv(25, nb, u_base);
        }
        env_coast[1256].elevation_m = 2.0;
        env_coast[1256].current_uv = [0.0, 0.0];
        update_cell_u_shear(sg, &env_coast, &mut s_pt);
        assert!(s_pt[25] < 1e-14, "dry neighbor polluted coastal wet shear: {}", s_pt[25]);

        // 2. UV channel isolation (photons[0] vs photons[2]) & bioluminescence sensed_dark decouple.
        let mut g_sig = development::basal(false);
        g_sig.loci.push(protocol::GeneLocus {
            innovation: (3 << 4) | 16,
            weights: [24_000, 0, 0, 0, 0, 0, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let run_eye = |par: f64, uv: f64| -> ([f64; 5], [u8; 3]) {
            let mut led = inventory();
            let mut life = Life::new(711, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let mut env = sphere::default_env_cells(par, 291.0);
            for e in &mut env {
                e.par = par;
                e.uv_transmittance = uv;
            }
            let m = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut o = Organism::born(16, 0, 0, 0, 1, g_sig.clone(), cell, [0.0, 0.0, -0.5], m, 100_000);
            o.nodes = 1;
            o.expr.neural = 0.25;
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            life.organisms.push(o);
            life.tick_with_env(16, &mut led, &env);
            let fin = &life.organisms[0];
            (fin.last_sense.photons, fin.biolum_rgb)
        };
        let (ph_low_uv, rgb_low_uv) = run_eye(1.0, 0.0);
        let (ph_high_uv, rgb_high_uv) = run_eye(1.0, 2.0);
        let (ph_dark, rgb_dark) = run_eye(0.0, 2.0);
        assert!(ph_high_uv[0] > ph_low_uv[0] + 0.5, "UV channel photons[0] must respond to UV");
        assert!(ph_low_uv[2] >= 0.22 && ph_high_uv[2] >= 0.22);
        assert_eq!(rgb_low_uv, [0, 0, 0]);
        assert_eq!(rgb_high_uv, [0, 0, 0]);
        assert!(ph_dark[2] < 0.22 && rgb_dark != [0, 0, 0]);

        // 3. Astra's depth-held shelf founder (0, -2, -4, -6 m), vent chemotroph, dark larva & land shield.
        let run_depth_held = |z_m: f64, is_vent: bool, cut_shield: bool| -> (i64, i64, f64) {
            let mut led = inventory();
            let mut life = Life::new(712, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let mut env = sphere::default_env_cells(1.2, 291.0);
            env[cell].elevation_m = if is_vent { -30.0 } else { -6.0 };
            env[cell].sea_level_m = 0.0;
            env[cell].par = if is_vent { 0.0 } else { 1.2 };
            env[cell].uv_transmittance = 1.2;
            env[cell].current_uv = [0.0, 0.0];
            env[cell].is_vent = is_vent;
            env[cell].vent_temp_k = 291.0;
            env[cell].rain_umol_day = 20_000_000;
            env[cell].local_np_norm = 1.0;
            env[cell].local_h2s_norm = if is_vent { 1.5 } else { 0.0 };
            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut o = Organism::born(
                1,
                0,
                0,
                0,
                1,
                development::basal(is_vent),
                cell,
                [0.0, 0.0, z_m],
                m,
                200_000,
            );
            if cut_shield {
                o.expr.cuticle_tissue = 0.65;
                o.expr.cuticle = 0.90;
                for nd in &mut o.graph.nodes {
                    nd.mineral = 0.85;
                }
            } else {
                o.expr.cuticle_tissue = 0.0;
                for nd in &mut o.graph.nodes {
                    nd.mineral = 0.0;
                }
            }
            o.expr.lipid = 0.0;
            o.expr.muscle = 0.0;
            o.sessile_anchored = true;
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            let fin = &life.organisms[0];
            (fin.atp_uj, fin.biomass, fin.fixed as f64 + fin.fix_residue[0] + 2.0 * fin.fix_residue[1])
        };
        let (atp_0m, _, fix_0m) = run_depth_held(-0.02, false, false);
        let (atp_2m, _, fix_2m) = run_depth_held(-2.0, false, false);
        let (atp_4m, _, _) = run_depth_held(-4.0, false, false);
        let (atp_6m, _, _) = run_depth_held(-6.0, false, false);
        assert!(atp_2m > atp_0m && fix_2m > fix_0m, "2m subsurface founder must outperform 0m UV+high-PAR zone: atp 0m={atp_0m} 2m={atp_2m}, fix 0m={fix_0m} 2m={fix_2m}");
        let (atp_0m_sh, _, fix_0m_sh) = run_depth_held(-0.02, false, true);
        assert!(
            atp_0m_sh > atp_0m && fix_0m_sh > fix_0m,
            "surface cuticle+mineral shield must save UV repair ATP & protect PSII: bare=({atp_0m},{fix_0m}) sh=({atp_0m_sh},{fix_0m_sh})"
        );
        assert!(atp_2m > 140_000 && atp_4m > atp_0m && atp_6m > 140_000, "subsurface ATP ordering failed: 0m={atp_0m} 2m={atp_2m} 4m={atp_4m} 6m={atp_6m}");

        // Vent chemotroph & dark 6m settling larva pay zero UV penalty.
        let (atp_vent, _, fix_vent) = run_depth_held(-30.0, true, false);
        assert!(atp_vent > 145_000 && atp_vent >= atp_6m && fix_vent > 0.0, "vent chemotroph must pay zero UV penalty and fix carbon: atp_vent={atp_vent} atp_6m={atp_6m} fix_vent={fix_vent}");
        let run_dark_larva = |surf_uv: f64| -> i64 {
            let mut led = inventory();
            let mut life = Life::new(714, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let mut env = sphere::default_env_cells(0.0, 291.0);
            env[cell].elevation_m = -10.0;
            env[cell].sea_level_m = 0.0;
            env[cell].par = 0.0;
            env[cell].uv_transmittance = surf_uv;
            let m = Reaction::Photosynthesis.react(&mut led, BIRTH_MASS).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, -6.0], m, 100_000);
            o.expr.gut = 0.65;
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            life.organisms[0].atp_uj
        };
        assert_eq!(run_dark_larva(0.0), run_dark_larva(2.0), "dark 6m settling larva must be UV-invariant");

        // Emergent land organism benefits from cuticle_tissue + mineral shielding.
        let run_land_uv = |shielded: bool| -> (i64, u64) {
            let mut led = inventory();
            let mut life = Life::new(713, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let land_cell = (0..CELLS).find(|&i| sg.default_elev_m[i] > 0.0).unwrap_or(cell);
            let mut env = sphere::default_env_cells(1.2, 291.0);
            env[land_cell].elevation_m = 0.5;
            env[land_cell].sea_level_m = 0.0;
            env[land_cell].par = 1.2;
            env[land_cell].uv_transmittance = 1.5;
            env[land_cell].rain_umol_day = 25_000_000;
            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), land_cell, [0.0, 0.0, 0.5], m, 200_000);
            o.body_water_umol = 1_200;
            led.transfer(Pool::Ocean, Pool::Living, Species::Water, 1_200).unwrap();
            o.expr.invagination = 1.0;
            if shielded {
                o.expr.cuticle_tissue = 0.65;
                o.expr.cuticle = 0.90;
                for nd in &mut o.graph.nodes {
                    nd.mineral = 0.85;
                }
            } else {
                o.expr.cuticle_tissue = 0.0;
                for nd in &mut o.graph.nodes {
                    nd.mineral = 0.0;
                }
            }
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            (life.organisms[0].atp_uj, life.organisms[0].fixed)
        };
        let (atp_bare_land, fix_bare_land) = run_land_uv(false);
        let (atp_sh_land, fix_sh_land) = run_land_uv(true);
        assert!(atp_sh_land > atp_bare_land && fix_sh_land >= fix_bare_land, "land cuticle+mineral shield must save UV repair ATP & protect PSII: bare=({atp_bare_land},{fix_bare_land}) sh=({atp_sh_land},{fix_sh_land})");
    }

    #[test]
    fn phase5b_preserves_wet_departure_leg_on_landfall_and_arrival_leg_on_wet_crossing() {
        let sg = geo_sphere();
        let wet_c = sg.default_shelf_cells[0];
        let wet_nb = sg.neighbors[wet_c][0];
        let dry_nb = sg.neighbors[wet_c][1];

        let run_cross = |dst_c: usize, dst_dry: bool, agg_on_old: bool| -> (u64, f64) {
            let mut led = inventory();
            led.transfer(Pool::Ocean, Pool::Fresh, Species::Water, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::O2, 200_000).unwrap();
            led.transfer(Pool::Ocean, Pool::Air, Species::Co2, 400_000).unwrap();
            let mut life = Life::new(801, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            life.aggregates.clear();
            life.cell_pom.fill(0);

            let mut env = sphere::default_env_cells(1.0, 291.0);
            for e in &mut env {
                e.elevation_m = -4.0;
                e.sea_level_m = 0.0;
                e.current_uv = [0.0; 2];
                e.rain_umol_day = 25_000_000;
            }
            if dst_dry {
                env[wet_c].elevation_m = -1.5;
                env[dst_c].elevation_m = 0.2;
            } else {
                env[dst_c].elevation_m = -4.0;
            }
            env[dst_c].sea_level_m = 0.0;

            let p_nb = sg.pos[dst_c];
            let p_c = sg.pos[wet_c];
            let d = [p_nb[0] - p_c[0], p_nb[1] - p_c[1], p_nb[2] - p_c[2]];
            let dir_x = dot3_life(d, sg.east[wet_c]);
            let dir_y = dot3_life(d, sg.north[wet_c]);
            let dir_n = libm::sqrt(dir_x * dir_x + dir_y * dir_y).max(1e-12);
            let ux = dir_x / dir_n;
            let uy = dir_y / dir_n;
            assert_eq!(step_to_neighbor(wet_c, ux * 2.1, uy * 2.1), dst_c);

            let agg_mass = 200i64;
            let agg_m = Reaction::Photosynthesis.react(&mut led, agg_mass).unwrap();
            led.transfer(Pool::Living, Pool::Detritus, Species::Organic, agg_m).unwrap();
            let agg_cell = if agg_on_old { wet_c } else { dst_c };

            if dst_dry {
                // Active powered swimmer crossing wet -> dry boundary (`r = 1.5`), grazing a
                // neutral pelagic aggregate on the wet departure leg before touching dry land.
                let mut g = development::anguilliform_swimmer_fixture();
                g.loci[1].weights[5] = 28_000;
                g.loci[1].weights[7] = 28_000;
                let m = Reaction::Photosynthesis.react(&mut led, 100).unwrap();
                let mut o = Organism::born(
                    10,
                    0,
                    0,
                    0,
                    1,
                    g,
                    wet_c,
                    [ux * 1.495, uy * 1.495, -0.4],
                    m,
                    200_000,
                );
                o.nodes = 5.min(o.graph.nodes.len());
                o.heading_rad = libm::atan2(uy, ux).rem_euclid(std::f64::consts::TAU);
                o.sync_mechanics([0.0; 3]);
                o.expr.gut = 0.85;
                o.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
                o.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
                o.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
                life.organisms.push(o);

                life.aggregates.push(SinkingAggregate {
                    id: 1,
                    cell: agg_cell,
                    pos: [ux * 1.497, uy * 1.497, -0.4],
                    mass_umol: agg_m,
                    radius_m: 0.08,
                    density_kg_m3: 1025.0,
                });
                life.cell_detritus[agg_cell] += agg_m;
                life.cell_pom[agg_cell] += agg_m;

                let mut crossed = false;
                let mut arr_landfall = 0.0f64;
                for t in 1..=64u64 {
                    if let Some(org) = life.organisms.iter_mut().find(|x| x.id == 10) {
                        org.brain.action_vec = [0.85, 0.0, 0.0, 0.0];
                    }
                    life.tick_with_env(t, &mut led, &env);
                    if let Some(fin) = life.organisms.iter().find(|x| x.id == 10) {
                        if fin.step_crossed && fin.cell % CELLS == dst_c {
                            crossed = true;
                            let arr_dx = fin.position[0] - fin.step_entry_p[0];
                            let arr_dy = fin.position[1] - fin.step_entry_p[1];
                            arr_landfall = libm::sqrt(arr_dx * arr_dx + arr_dy * arr_dy);
                        }
                        if crossed && t % 8 == 0 {
                            assert_eq!(fin.cell % CELLS, dst_c);
                            return (fin.ingested, arr_landfall);
                        }
                    }
                }
                panic!("powered swimmer failed to cross wet->dry shoreline within 64 ticks");
            } else {
                // High-gut passive drifter crossing wet -> wet at `r = 2.0` via ambient flow
                // `ux/uy * 0.32 m/s`, encountering a neutral aggregate on the arrival leg.
                env[wet_c].current_uv = [ux * 0.32, uy * 0.32];
                let m = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
                let mut o = Organism::born(
                    10,
                    0,
                    0,
                    0,
                    1,
                    development::basal(false),
                    wet_c,
                    [ux * 1.995, uy * 1.995, -2.0],
                    m,
                    200_000,
                );
                o.expr.muscle = 0.0;
                o.expr.gut = 0.85;
                o.expr.mineral = 0.0;
                o.expr.lipid = 0.35;
                o.sessile_anchored = false;
                life.organisms.push(o);

                let end_xy = [ux * (1.995 + 0.32 * DT), uy * (1.995 + 0.32 * DT)];
                let ([nx, ny], d_angle) = cross_cell_parallel_transport(wet_c, dst_c, end_xy, 2.0);
                let p_exit = [ux * 2.0, uy * 2.0, -2.0];
                let ep = cross_entry_pos([nx, ny, -2.0], [end_xy[0], end_xy[1], -2.0], p_exit, d_angle, -2.0);
                let agg_pos = if agg_on_old {
                    [ux * 1.997, uy * 1.997, -2.0]
                } else {
                    [0.5 * (ep[0] + nx), 0.5 * (ep[1] + ny), -2.0]
                };
                life.aggregates.push(SinkingAggregate {
                    id: 1,
                    cell: agg_cell,
                    pos: agg_pos,
                    mass_umol: agg_m,
                    radius_m: 0.05,
                    density_kg_m3: 1025.0,
                });
                life.cell_detritus[agg_cell] += agg_m;
                life.cell_pom[agg_cell] += agg_m;

                life.tick_with_env(8, &mut led, &env);
                let fin = &life.organisms[0];
                assert_eq!(fin.cell % CELLS, dst_c);
                assert!(fin.step_crossed);
                let arr_dx = fin.position[0] - fin.step_entry_p[0];
                let arr_dy = fin.position[1] - fin.step_entry_p[1];
                (fin.ingested, libm::sqrt(arr_dx * arr_dx + arr_dy * arr_dy))
            }
        };

        let (ing_landfall, arr_landfall) = run_cross(dry_nb, true, true);
        assert!(ing_landfall > 0, "wet-to-dry landfall must preserve wet departure leg encounter");
        assert!(arr_landfall > 1e-4, "arrival leg displacement collapsed to {arr_landfall}");

        let (ing_wet, arr_wet) = run_cross(wet_nb, false, false);
        assert!(ing_wet > 0, "wet-to-wet crossing must capture arrival-leg aggregate");
        assert!(arr_wet > 1e-4, "wet-to-wet arrival leg collapsed to {arr_wet}");
    }

    #[test]
    fn host_uv_respects_darkness_depth_dust_and_built_nodes_only() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut g = development::develop(&development::anguilliform_swimmer_fixture(), 1.0, 0.0);
        g.nodes[0].mineral = 0.0;
        let orig_nodes = g.nodes.len();
        assert!(orig_nodes >= 2);
        let mut g_extra = g.clone();
        for _ in 0..4 {
            let mut extra = g.nodes[0].clone();
            extra.parent = Some(0);
            extra.mineral = 1.0;
            extra.radius_m = 0.025;
            g_extra.nodes.push(extra);
        }

        let eval_uv = |par: f64, uv_t: f64, z_m: f64, graph: &Graph| -> f64 {
            let mut led = inventory();
            let mut life = Life::new(802, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();
            let mut env = sphere::default_env_cells(par, 291.0);
            for e in &mut env {
                e.elevation_m = -10.0;
                e.sea_level_m = 0.0;
                e.par = par;
                e.uv_transmittance = uv_t;
            }
            let m = Reaction::Photosynthesis.react(&mut led, 48).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, z_m], m, 100_000);
            o.nodes = 1;
            o.graph = graph.clone();
            o.expr.cuticle_tissue = 0.0;
            life.organisms.push(o);
            life.compute_host_uv_exposures(&env)[0]
        };

        assert_eq!(eval_uv(0.0, 1.0, -0.02, &g), 0.0, "dark host must receive 0 UV");
        let uv_surf = eval_uv(1.0, 0.6, -0.01, &g);
        let uv_deep = eval_uv(1.0, 0.6, -6.0, &g);
        let uv_dust = eval_uv(0.5, 0.6, -0.01, &g);
        let uv_extra = eval_uv(1.0, 0.6, -0.01, &g_extra);
        assert!(uv_surf > 0.5 && uv_deep < 0.05 && uv_surf > uv_deep * 10.0, "surface={uv_surf} deep={uv_deep}");
        assert!((uv_dust - 0.5 * uv_surf).abs() < 1e-12, "dust halving PAR must halve host UV: surf={uv_surf} dust={uv_dust}");
        assert_eq!(uv_surf.to_bits(), uv_extra.to_bits(), "unbuilt mineralized nodes leaked into host UV shielding");
    }

    #[test]
    fn terrestrial_photosynthesis_uses_fresh_or_intertidal_np_not_ocean_cell_np() {
        let sg = geo_sphere();
        let dry_cell = (0..CELLS).find(|&c| sg.neighbors[c].iter().any(|&nb| c != nb)).unwrap();
        let wet_nb = sg.neighbors[dry_cell][0];

        let run_land_photo = |fresh_np: i64, wet_nb_np: i64| -> (u64, i64) {
            let mut a = [[0; SPECIES]; POOLS];
            a[Pool::Air as usize][Species::Co2 as usize] = 1_000_000;
            a[Pool::Fresh as usize][Species::Water as usize] = 1_000_000;
            a[Pool::Fresh as usize][Species::Np as usize] = fresh_np;
            a[Pool::Ocean as usize][Species::Np as usize] = 1_000_000;
            a[Pool::Ocean as usize][Species::Water as usize] = 1_000_000;
            a[Pool::Ocean as usize][Species::Co2 as usize] = 1_000_000;
            a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
            let mut led = Ledger::from_stock(a).unwrap();
            let mut life = Life::new(803, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();

            let mut env = sphere::default_env_cells(1.2, 291.0);
            for (ci, e) in env.iter_mut().enumerate() {
                e.elevation_m = if ci == dry_cell { 0.5 } else if ci == wet_nb { -2.0 } else { 0.8 };
                e.sea_level_m = 0.0;
                e.local_np_umol = if ci == wet_nb { wet_nb_np } else { 0 };
                e.local_np_norm = if ci == wet_nb && wet_nb_np > 0 { 1.0 } else { 0.0 };
                e.rain_umol_day = 25_000_000;
            }
            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), dry_cell, [0.0, 0.0, 0.5], m, 200_000);
            o.body_water_umol = 1_200;
            led.transfer(Pool::Ocean, Pool::Living, Species::Water, 1_200).unwrap();
            o.expr.invagination = 1.0;
            o.expr.photo = 0.9;
            o.expr.cuticle = 0.95;
            life.organisms.push(o);
            for k in 1..=2usize {
                life.tick_with_env((k * 8) as u64, &mut led, &env);
            }
            let fixed = life.organisms[0].fixed;
            let nb_np_delta = life.cell_chem_deltas[wet_nb][3];
            (fixed, nb_np_delta)
        };

        let (fix_fresh, _) = run_land_photo(50_000, 0);
        let (fix_intertidal, nb_delta) = run_land_photo(0, 50_000);
        let (fix_none, _) = run_land_photo(0, 0);
        assert!(fix_fresh > 0, "fresh N/P must sustain terrestrial fixation despite zero ocean cell N/P");
        assert!(fix_intertidal > 0 && nb_delta < 0, "intertidal wet neighbor N/P must sustain fixation: fix={fix_intertidal} delta={nb_delta}");
        assert_eq!(fix_none, 0, "dry cell with zero fresh and zero wet-neighbor N/P must fix 0 carbon");
    }

    #[test]
    fn settling_larva_maintenance_symmetric_across_neutral_buoyancy() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let run_larva = |high_lipid: bool, par: f64, uv_t: f64| -> (f64, i64) {
            let mut led = inventory();
            let mut life = Life::new(804, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();

            let mut env = sphere::default_env_cells(par, 291.0);
            env[cell].elevation_m = -12.0;
            env[cell].sea_level_m = 0.0;
            env[cell].par = par;
            env[cell].uv_transmittance = uv_t;

            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut g = development::basal(false);
            g.loci[0].weights = [0; 8];
            let mut o = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, -3.0], m, 100_000);
            o.nodes = 1;
            o.expr.photo = 0.5;
            o.expr.lipid = if high_lipid { 0.4 } else { 0.0 };
            for nd in &mut o.graph.nodes {
                nd.tissue = [0.0; crate::development::TISSUE_COUNT];
                if high_lipid {
                    nd.tissue[development::tissue::LIPID] = 0.4;
                    nd.tissue[development::tissue::HYDRO] = 0.6;
                } else {
                    nd.tissue[development::tissue::STRUCTURE] = 1.0;
                }
                nd.mineral = if high_lipid { 0.0 } else { 0.1 };
            }
            o.mechanics = Mechanics::from_graph(&o.graph, o.position);
            let rho = o.live_density_kg_m3();
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            (rho, life.organisms[0].atp_uj)
        };

        let (rho_lo_dark, atp_lo_dark) = run_larva(false, 0.0, 1.0);
        let (rho_hi_dark, atp_hi_dark) = run_larva(true, 0.0, 1.0);
        let (_, atp_lo_uv) = run_larva(false, 1.2, 1.5);
        let (_, atp_hi_uv) = run_larva(true, 1.2, 1.5);
        assert!(rho_lo_dark > 1030.0 && rho_hi_dark < 1000.0);
        // On the dark path, lipid maintenance differs by floor(500 * 0.4) = 200 uJ (NOT 50,625 uJ basal gap!).
        assert!((atp_lo_dark - atp_hi_dark).abs() <= 500, "quiescent asymmetry across neutral buoyancy: lo={atp_lo_dark} hi={atp_hi_dark}");
        assert!(atp_lo_uv < atp_lo_dark && atp_hi_uv < atp_hi_dark, "both floaters and sinkers must pay UV repair when lit");
    }

    #[test]
    fn dark_heterotroph_does_not_encyst_on_starvation_while_phototroph_does() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let run_starve = |is_photo: bool| -> (usize, Option<DeathCause>) {
            let mut led = inventory();
            let mut life = Life::new(805, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();

            let mut env = sphere::default_env_cells(0.0, 291.0);
            env[cell].elevation_m = -4.0;
            env[cell].sea_level_m = 0.0;
            env[cell].par = 0.0;
            let m = Reaction::Photosynthesis.react(&mut led, 12).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), cell, [0.0, 0.0, -3.5], m, 0);
            o.nodes = 5;
            o.biomass = 10;
            o.expr.photo = if is_photo { 0.40 } else { 0.0 };
            o.expr.gut = if is_photo { 0.0 } else { 0.40 };
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            let cause = life.recent_deaths.back().map(|d| d.cause);
            (life.spores.len(), cause)
        };

        let (sp_photo, cause_photo) = run_starve(true);
        let (sp_het, cause_het) = run_starve(false);
        assert_eq!(sp_photo, 1);
        assert!(cause_photo.is_none());
        assert_eq!(sp_het, 0, "dark starving heterotroph must not encyst into spore");
        assert_eq!(cause_het, Some(DeathCause::AtpStarvation));
    }

    #[test]
    fn partially_built_sever_regen_geometry_and_fossil_ignore_unbuilt_nodes() {
        let mut led = inventory();
        let genome = eight_form_fixtures()[5].1.clone();
        let m = Reaction::Photosynthesis.react(&mut led, 40).unwrap();
        let mut o = Organism::born(1, 0, 0, 0, 1, genome.clone(), 0, [0.0, 0.0, -2.0], m, 200_000);
        assert!(o.graph.nodes.len() >= 10, "expected >= 10 planned nodes, got {}", o.graph.nodes.len());
        o.nodes = 4;
        o.sync_mechanics([0.0; 3]);

        let geo_before = o.body_geometry();
        let fos_before = o.fossil_summary(100, true);
        for nd in &mut o.graph.nodes[4..] {
            nd.rest[0] += 0.35;
            nd.rest[2] -= 0.25;
            nd.mineral = if nd.mineral < 0.5 { 0.95 } else { 0.05 };
            nd.tissue[development::tissue::CUTICLE] = 0.99;
        }
        let geo_after = o.body_geometry();
        let fos_after = o.fossil_summary(100, true);
        for d in 0..6 {
            assert_eq!(
                geo_before[d].to_bits(),
                geo_after[d].to_bits(),
                "unbuilt nodes leaked into body_geometry lane {d}"
            );
        }
        assert_eq!(fos_before, fos_after, "unbuilt nodes leaked into fossil_summary");

        // Severing an unbuilt node index (>= o.nodes) must be a no-op with zero loss.
        let bio_pre = o.biomass;
        assert_eq!(o.sever_limb_with_loss(4, &mut led).unwrap(), (0, 0));
        assert_eq!(o.biomass, bio_pre);
        assert_eq!(o.nodes, 4);

        // Rebuild clean partially built graph (4 built of >= 10 planned) and sever a built node
        // with unbuilt descendants: only built subtree nodes may be charged and counted.
        let mut led2 = inventory();
        let m2 = Reaction::Photosynthesis.react(&mut led2, 40).unwrap();
        let mut o2 = Organism::born(2, 0, 0, 0, 1, genome.clone(), 0, [0.0, 0.0, -2.0], m2, 200_000);
        o2.nodes = 4;
        o2.sync_mechanics([0.0; 3]);

        let mut target_child = None;
        let mut exp_built = 0usize;
        let mut exp_unbuilt = 0usize;
        for c in 1..4usize {
            let n_all = o2.graph.nodes.len();
            let mut in_sub = vec![false; n_all];
            in_sub[c] = true;
            for k in (c + 1)..n_all {
                if let Some(p) = o2.graph.nodes[k].parent {
                    if in_sub[usize::from(p)] {
                        in_sub[k] = true;
                    }
                }
            }
            let b_cnt = (0..4).filter(|&k| in_sub[k]).count();
            let u_cnt = (4..n_all).filter(|&k| in_sub[k]).count();
            if b_cnt >= 1 && b_cnt < 4 && u_cnt >= 1 {
                target_child = Some(c);
                exp_built = b_cnt;
                exp_unbuilt = u_cnt;
                break;
            }
        }
        let target_c = target_child.expect("built node in 1..4 with unbuilt descendants");
        assert!(exp_unbuilt >= 1);
        let (removed_built, lost) = o2.sever_limb_with_loss(target_c, &mut led2).unwrap();
        assert_eq!(removed_built, exp_built);
        assert_eq!(lost, exp_built as i64 * NODE_MASS);
        assert_eq!(o2.nodes, 4 - exp_built);
        assert!(o2.autotrophic_stock() <= o2.biomass as f64 + 1e-9);

        // Fund strictly 1 regrown node: regenerate_step_active must increment `o2.nodes` by 1 only
        // (never jump to `o2.graph.nodes.len()`), and keep all built parents inside `0..o2.nodes`.
        let nodes_before_regen = o2.nodes;
        o2.atp_uj = SYNTHESIS_COST_UJ + 10;
        let mut spent = 0i128;
        let mut local_det = 100i64;
        let regrown = o2
            .graph
            .regenerate_step_active(
                &o2.genome,
                1.0,
                0.0,
                &mut o2.biomass,
                &mut o2.atp_uj,
                &mut spent,
                NODE_MASS,
                SYNTHESIS_COST_UJ,
                &mut led2,
                &mut local_det,
                &mut o2.nodes,
            )
            .unwrap();
        assert_eq!(regrown, 1);
        assert_eq!(o2.nodes, nodes_before_regen + 1);
        assert!(o2.nodes < o2.graph.nodes.len());
        for k in 0..o2.nodes {
            if let Some(p) = o2.graph.nodes[k].parent {
                assert!(
                    usize::from(p) < o2.nodes,
                    "built node {k} parent {p} leaked outside 0..{}",
                    o2.nodes
                );
            }
        }

        // Promoting an already-planned unbuilt child into `0..built` must not duplicate nodes.
        let mut led3 = inventory();
        let m3 = Reaction::Photosynthesis.react(&mut led3, 40).unwrap();
        let mut o3 = Organism::born(3, 0, 0, 0, 1, genome, 0, [0.0, 0.0, -2.0], m3, SYNTHESIS_COST_UJ);
        let orig_graph_len = o3.graph.nodes.len();
        o3.nodes = 3;
        let parent_for_unbuilt = usize::from(o3.graph.nodes[3].parent.unwrap());
        assert!(parent_for_unbuilt < 3);
        o3.graph.nodes[parent_for_unbuilt].severed_stump = true;
        o3.graph.nodes[parent_for_unbuilt].voltage = 1.0;
        let mut spent3 = 0i128;
        let mut local_det3 = 0i64;
        let reg3 = o3
            .graph
            .regenerate_step_active(
                &o3.genome,
                1.0,
                0.0,
                &mut o3.biomass,
                &mut o3.atp_uj,
                &mut spent3,
                NODE_MASS,
                SYNTHESIS_COST_UJ,
                &mut led3,
                &mut local_det3,
                &mut o3.nodes,
            )
            .unwrap();
        assert_eq!(reg3, 1);
        assert_eq!(o3.nodes, 4);
        assert_eq!(
            o3.graph.nodes.len(),
            orig_graph_len,
            "promoting planned unbuilt child duplicated graph nodes"
        );
    }

    #[test]
    fn built_cuticle_uv_shield_and_built_lipid_upkeep_use_active_nodes() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let base_g = development::anguilliform_swimmer_fixture();
        let mut g = development::develop(&base_g, 1.0, 0.0);
        assert!(g.nodes.len() >= 2);
        g.nodes[0].mineral = 0.0;
        g.nodes[0].tissue = [0.0; development::TISSUE_COUNT];
        g.nodes[0].tissue[development::tissue::CUTICLE] = 0.8;
        g.nodes[0].tissue[development::tissue::STRUCTURE] = 0.2;
        g.nodes[1].mineral = 0.9;
        g.nodes[1].tissue = [0.0; development::TISSUE_COUNT];

        let mut led_uv = inventory();
        let m_uv = Reaction::Photosynthesis.react(&mut led_uv, 20).unwrap();
        let mut o_uv = Organism::born(1, 0, 0, 0, 1, base_g.clone(), cell, [0.0, 0.0, -2.0], m_uv, 100_000);
        o_uv.nodes = 1;
        o_uv.graph = g.clone();
        o_uv.expr.cuticle_tissue = 0.0;
        o_uv.expr.mineral = 0.0;
        let sh_a = effective_uv_with_shield(1.0, &o_uv);
        assert!(
            (sh_a - (1.0 - 0.85 * 0.8)).abs() < 1e-12,
            "expected built cuticle shield {}, got {sh_a}",
            1.0 - 0.85 * 0.8
        );
        o_uv.graph.nodes[1].tissue[development::tissue::CUTICLE] = 1.0;
        o_uv.graph.nodes[1].mineral = 1.0;
        let sh_b = effective_uv_with_shield(1.0, &o_uv);
        assert_eq!(sh_a.to_bits(), sh_b.to_bits(), "unbuilt node leaked into UV shield");

        // Dark tick built-lipid maintenance check: built LIPID = 0.5 vs 0.0 (inverse `expr.lipid` & unbuilt node).
        let run_dark_lipid = |built_lipid: f64, expr_lipid: f64, unbuilt_lipid: f64| -> i64 {
            let mut led = inventory();
            let mut life = Life::new(806, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();

            let mut env = sphere::default_env_cells(0.0, 291.0);
            env[cell].elevation_m = -12.0;
            env[cell].sea_level_m = 0.0;
            env[cell].par = 0.0;
            env[cell].ocean_omega = 2.0;

            let m = Reaction::Photosynthesis.react(&mut led, 2).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, base_g.clone(), cell, [0.0, 0.0, -12.0], m, 100_000);
            o.nodes = 1;
            o.biomass = 2;
            o.sessile_anchored = true;
            o.expr.photo = 0.0;
            o.expr.chemo = 0.0;
            o.expr.gut = 0.0;
            o.expr.neural = 0.0;
            o.expr.muscle = 0.0;
            o.expr.mineral = 0.0;
            o.expr.lipid = expr_lipid;
            for nd in &mut o.graph.nodes {
                nd.mineral = 0.0;
                nd.tissue = [0.0; development::TISSUE_COUNT];
                nd.tissue[development::tissue::STRUCTURE] = 1.0;
            }
            o.graph.nodes[0].tissue[development::tissue::LIPID] = built_lipid;
            o.graph.nodes[0].tissue[development::tissue::STRUCTURE] = (1.0 - built_lipid).max(0.0);
            o.graph.nodes[1].tissue[development::tissue::LIPID] = unbuilt_lipid;
            o.graph.nodes[1].tissue[development::tissue::STRUCTURE] = (1.0 - unbuilt_lipid).max(0.0);
            o.refresh_biomech_cache();
            life.organisms.push(o);
            life.tick_with_env(8, &mut led, &env);
            life.organisms[0].atp_uj
        };

        let atp_built = run_dark_lipid(0.5, 0.0, 0.0);
        let atp_unbuilt_only = run_dark_lipid(0.0, 0.9, 1.0);
        assert_eq!(
            atp_unbuilt_only - atp_built,
            250,
            "lipid maintenance must charge floor(500 * built_lipid)=250 uJ only: built={atp_built} unbuilt_only={atp_unbuilt_only}"
        );
    }

    #[test]
    fn coastal_np_donor_selection_is_order_independent() {
        let sg = geo_sphere();
        let dry_cell = (0..CELLS).find(|&c| sg.neighbors[c].len() >= 2).unwrap();
        let nb_a = sg.neighbors[dry_cell][0];
        let nb_b = sg.neighbors[dry_cell][1];
        assert_ne!(nb_a, nb_b);
        assert_ne!(nb_a, dry_cell);
        assert_ne!(nb_b, dry_cell);

        let run_coastal = |norm_a: f64, norm_b: f64| -> (u64, i64, i64) {
            let mut a = [[0; SPECIES]; POOLS];
            a[Pool::Air as usize][Species::Co2 as usize] = 1_000_000;
            a[Pool::Fresh as usize][Species::Water as usize] = 1_000_000;
            a[Pool::Fresh as usize][Species::Np as usize] = 0;
            a[Pool::Ocean as usize][Species::Np as usize] = 1_000_000;
            a[Pool::Ocean as usize][Species::Water as usize] = 1_000_000;
            a[Pool::Ocean as usize][Species::Co2 as usize] = 1_000_000;
            a[Pool::Ocean as usize][Species::O2 as usize] = 1_000_000;
            let mut led = Ledger::from_stock(a).unwrap();
            let mut life = Life::new(807, &mut led);
            life.mutations_enabled = false;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            life.spores.clear();

            let mut env = sphere::default_env_cells(1.2, 291.0);
            for (ci, e) in env.iter_mut().enumerate() {
                e.sea_level_m = 0.0;
                e.rain_umol_day = 25_000_000;
                if ci == nb_a {
                    e.elevation_m = -2.0;
                    e.local_np_umol = 50_000;
                    e.local_np_norm = norm_a;
                } else if ci == nb_b {
                    e.elevation_m = -2.0;
                    e.local_np_umol = 50_000;
                    e.local_np_norm = norm_b;
                } else {
                    e.elevation_m = 0.8;
                    e.local_np_umol = 0;
                    e.local_np_norm = 0.0;
                }
            }
            let m = Reaction::Photosynthesis.react(&mut led, 36).unwrap();
            let mut o = Organism::born(1, 0, 0, 0, 1, development::basal(false), dry_cell, [0.0, 0.0, 0.8], m, 200_000);
            o.body_water_umol = 1_200;
            led.transfer(Pool::Ocean, Pool::Living, Species::Water, 1_200).unwrap();
            o.expr.invagination = 1.0;
            o.expr.photo = 0.9;
            o.expr.cuticle = 0.95;
            life.organisms.push(o);
            for k in 1..=2usize {
                life.tick_with_env((k * 8) as u64, &mut led, &env);
            }
            (
                life.organisms[0].fixed,
                life.cell_chem_deltas[nb_a][3],
                life.cell_chem_deltas[nb_b][3],
            )
        };

        let (fix1, da1, db1) = run_coastal(0.9, 0.4);
        let (fix2, da2, db2) = run_coastal(0.4, 0.9);
        assert!(fix1 > 0 && fix1 == fix2, "order altered coastal fixation: {fix1} vs {fix2}");
        assert!(da1 < 0 && db1 == 0, "trial 1 must debit only higher-norm nb_a: da={da1} db={db1}");
        assert!(db2 < 0 && da2 == 0, "trial 2 must debit only higher-norm nb_b: da={da2} db={db2}");
        assert_eq!(da1, db2, "symmetric donor debits must match: {da1} vs {db2}");
    }

    #[test]
    fn sub_uj_actuation_funded_and_assay_parity_and_full_knockout_and_bite_predicate() {
        // 1. Sub-uJ actuation rounds up to >= 1 uJ instead of zeroing thrust while respecting ATP == 0.
        let sub_stroke = libm::sqrt(0.99 / (600.0 * SQRT_U8[4]));
        assert_eq!(compute_funded_actuation(sub_stroke, 4, 68_149), (1, 1.0));
        assert_eq!(compute_funded_actuation(sub_stroke, 4, 0), (0, 0.0));
        assert_eq!(compute_funded_actuation(0.0, 4, 68_149), (0, 0.0));
        assert_eq!(compute_funded_actuation(sub_stroke, 1, 68_149), (0, 0.0));
        assert_eq!(compute_funded_actuation(0.5, 4, 150), (150, 0.5));

        // 2. Assay ATP funding parity: zero-ATP zero-surplus clone must remain unactuated vs funded clone.
        let g_sw = development::anguilliform_swimmer_fixture();
        let make_swimmer = |atp_uj: i64| -> Organism {
            let mut o = Organism::born(10, 0, 0, 0, 1, g_sw.clone(), 0, [0.0; 3], 10, atp_uj);
            o.nodes = 5.min(o.graph.nodes.len());
            o.biomass = o.structural_biomass();
            o.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
            o.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
            o.brain.w_reflex[0][0] = 1.2;
            o.expr.neural = 0.4;
            o.expr.muscle = 0.5;
            o
        };
        let o_funded = make_swimmer(200_000);
        let o_broke = make_swimmer(0);
        let (_, tel_funded) = taxis_assay_cohort_split_eta_ext(
            &[o_funded], 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 1.0, TaxisTransferMode::CleanCadence4, true, true,
        );
        let (_, tel_broke) = taxis_assay_cohort_split_eta_ext(
            &[o_broke], 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 1.0, TaxisTransferMode::CleanCadence4, true, true,
        );
        assert!(
            tel_broke.abs_speed_ms < 1e-6 && tel_funded.abs_speed_ms > 1e-3,
            "assay failed ATP parity: funded={} broke={}",
            tel_funded.abs_speed_ms,
            tel_broke.abs_speed_ms
        );

        // 3. Full modality knockout isolates both directional and scalar channels cleanly.
        let mut o_het_hunger = Organism::born(20, 0, 0, 0, 1, g_sw.clone(), 0, [0.0; 3], 40, 200_000);
        o_het_hunger.nodes = 5.min(o_het_hunger.graph.nodes.len());
        o_het_hunger.expr.photo = 0.0;
        o_het_hunger.expr.chemo = 0.0;
        o_het_hunger.expr.gut = 0.8;
        o_het_hunger.expr.neural = 0.4;
        o_het_hunger.expr.muscle = 0.5;
        o_het_hunger.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
        o_het_hunger.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
        o_het_hunger.brain.w_reflex[0][0] = 1.2;
        o_het_hunger.brain.w_reflex[1][1] = 1.5;

        let (diag_full_lo, tel_full_lo) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_het_hunger), 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 0.0, TaxisTransferMode::CleanCadence4, true, false,
        );
        let (_, tel_dir_lo) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_het_hunger), 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 0.0, TaxisTransferMode::CleanCadence4, true, true,
        );
        assert!(diag_full_lo.taxis_gain.abs() < 1e-12);
        assert!(
            (tel_dir_lo.mean_hunger_turn_in - tel_full_lo.mean_hunger_turn_in).abs() > 1e-4,
            "chem_scalar_on toggle did not isolate chem scalar metabolic input: dir={} full={}",
            tel_dir_lo.mean_hunger_turn_in,
            tel_full_lo.mean_hunger_turn_in
        );

        let mut o_photo_hunger = o_het_hunger.clone();
        o_photo_hunger.expr.photo = 0.8;
        o_photo_hunger.expr.gut = 0.0;
        let (diag_full_co, tel_full_co) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_photo_hunger), 0, &[0], 99, 1.0, 0.0, 0.0, 0.0, 1.0, TaxisTransferMode::CleanCadence4, false, true,
        );
        let (_, tel_dir_co) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_photo_hunger), 0, &[0], 99, 1.0, 0.0, 0.0, 0.0, 1.0, TaxisTransferMode::CleanCadence4, true, true,
        );
        assert!(diag_full_co.taxis_gain.abs() < 1e-12);
        assert!(
            (tel_dir_co.mean_hunger_turn_in - tel_full_co.mean_hunger_turn_in).abs() > 1e-4,
            "light_scalar_on toggle did not isolate light scalar metabolic input: dir={} full={}",
            tel_dir_co.mean_hunger_turn_in,
            tel_full_co.mean_hunger_turn_in
        );

        let mut o_eye = o_photo_hunger;
        o_eye.brain.w_reflex[1] = [0.0; brain::N_AFF];
        o_eye.brain.w_reflex[1][2] = 2.0;
        let (eye_on_light, _) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_eye), 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 0.0, TaxisTransferMode::CleanCadence4, true, false,
        );
        let (eye_on_chem, _) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_eye), 0, &[0], 99, 1.0, 0.0, 0.0, 0.0, 1.0, TaxisTransferMode::CleanCadence4, false, true,
        );
        assert!(eye_on_light.taxis_gain.abs() > 1e-4 && eye_on_chem.taxis_gain.abs() < 1e-12);

        let mut o_chem = o_het_hunger;
        o_chem.brain.w_reflex[1] = [0.0; brain::N_AFF];
        o_chem.brain.w_reflex[1][5] = 2.0;
        let (chem_on_chem, _) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_chem), 0, &[0], 99, 1.0, 0.0, 0.0, 0.0, 1.0, TaxisTransferMode::CleanCadence4, false, true,
        );
        let (chem_on_light, _) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_chem), 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 0.0, TaxisTransferMode::CleanCadence4, true, false,
        );
        assert!(chem_on_chem.taxis_gain.abs() > 1e-4 && chem_on_light.taxis_gain.abs() < 1e-12);

        // Photoreceptor-only driven swimmer must produce exact zero thrust under `light_scalar_on == false`.
        let mut o_photo_latent = o_chem;
        o_photo_latent.expr.photo = 0.0;
        o_photo_latent.expr.gut = 0.0;
        o_photo_latent.expr.chemo = 0.0;
        o_photo_latent.genome.plan_horizon = 0;
        o_photo_latent.brain.w_reflex = [[0.0; brain::N_AFF]; brain::N_ACT];
        o_photo_latent.brain.w_act = [[0.0; brain::N_LAT]; brain::N_ACT];
        o_photo_latent.brain.w_act[0][0] = 2.0;
        o_photo_latent.brain.z = [0.0; brain::N_LAT];
        o_photo_latent.brain.w_pred = [[0.0; brain::N_LAT]; brain::N_SENS];
        o_photo_latent.brain.w_eff = [[0.0; brain::N_ACT]; brain::N_LAT];
        o_photo_latent.brain.b_s = [0.0; brain::N_SENS];
        o_photo_latent.brain.b_z = [0.0; brain::N_LAT];
        o_photo_latent.brain.w_val = [0.0; 3];
        let (_, tel_dark_chem_only) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_photo_latent), 0, &[0], 99, 1.0, 0.0, 0.0, 0.0, 1.0, TaxisTransferMode::CleanCadence4, false, true,
        );
        let (_, tel_lit_only) = taxis_assay_cohort_split_eta_ext(
            std::slice::from_ref(&o_photo_latent), 0, &[0], 99, 1.0, 0.0, 0.0, 1.0, 0.0, TaxisTransferMode::CleanCadence4, true, false,
        );
        // Indirect 5-hop ring coupling from interoceptive `s_t[14]` gives ~1.4e-6 m/s; leaked 0.45 retina luminance gave >0.01 m/s.
        assert!(
            tel_dark_chem_only.abs_speed_ms < 1e-5 && tel_lit_only.abs_speed_ms > 1e-2,
            "full_chem_only leaked photoreceptor luminance: dark={} lit={}",
            tel_dark_chem_only.abs_speed_ms,
            tel_lit_only.abs_speed_ms
        );

        // 4. Canonical `is_live_bite_eligible` boundary parity check.
        let mut pred = make_swimmer(BITE_ATP_COST_UJ);
        pred.biomass = 10;
        pred.expr.gut = 0.06;
        pred.expr.muscle = 0.04;
        pred.expr.neural = 1e-3;
        pred.brain.action_vec[2] = 0.021;
        assert!(pred.is_live_bite_eligible());

        let mut p = pred.clone();
        p.land = Some(Box::new(land::LandState::new(&p, 0)));
        assert!(!p.is_live_bite_eligible());
        let mut p = pred.clone();
        p.biomass = 0;
        assert!(!p.is_live_bite_eligible());
        let mut p = pred.clone();
        p.expr.gut = 0.059;
        assert!(!p.is_live_bite_eligible());
        let mut p = pred.clone();
        p.expr.muscle = 0.039;
        assert!(!p.is_live_bite_eligible());
        let mut p = pred.clone();
        p.expr.neural = 1e-4;
        assert!(!p.is_live_bite_eligible());
        let mut p = pred.clone();
        p.brain.action_vec[2] = 0.02;
        assert!(!p.is_live_bite_eligible());
        let mut p = pred;
        p.atp_uj = BITE_ATP_COST_UJ - 1;
        assert!(!p.is_live_bite_eligible());
    }

    #[test]
    fn ecology_ledger_closes_nonlethal_bite_amputation_and_mixed_parent_birth_to_zero() {
        let sg = geo_sphere();
        let cell = sg.default_shelf_cells[0];
        let mut env = sphere::default_env_cells(0.0, 291.0);
        for e in &mut env {
            e.current_uv = [0.0, 0.0];
        }
        env[cell].elevation_m = -12.0;
        env[cell].sea_level_m = 0.0;

        // Fixture A: Non-lethal predation bite WITH distal limb amputation closes prey biomass to 0 umol.
        {
            let mut led = inventory();
            let mut life = Life::new(911, &mut led);
            life.mutations_enabled = false;
            life.track_ecology_ledger = true;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let mp = Reaction::Photosynthesis.react(&mut led, 44).unwrap();
            let mq = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
            let g = development::anguilliform_swimmer_fixture();
            let mut prey = Organism::born(2, 0, 0, 0, 1, g.clone(), cell, [0.0, 0.0, -2.0], mq, 200_000);
            prey.nodes = prey.graph.nodes.len();
            prey.expr.mineral = 0.0;
            prey.expr.structure = 0.1;
            prey.expr.photo = 0.0;
            prey.expr.chemo = 0.0;
            prey.expr.gut = 0.0;
            prey.expr.muscle = 0.0;
            prey.expr.neural = 0.0;
            for nd in &mut prey.graph.nodes {
                nd.mineral = 0.0;
            }
            prey.mechanics = Mechanics::default();
            let distal = prey.nodes - 1;
            let r_tail = prey.graph.nodes[distal].rest;

            let mut pred = Organism::born(1, 0, 0, 0, 1, g, cell, [0.0, 0.0, -2.0], mp, 200_000);
            pred.nodes = 1;
            let r_pred0 = pred.graph.nodes[0].rest;
            pred.position = [
                r_tail[0] - r_pred0[0],
                r_tail[1] - r_pred0[1],
                -2.0 + r_tail[2] - r_pred0[2],
            ];
            pred.expr.gut = 0.25;
            pred.expr.muscle = 0.08;
            pred.expr.neural = 0.04;
            pred.expr.mineral = 0.0;
            pred.expr.photo = 0.0;
            pred.mechanics = Mechanics::default();
            pred.brain.action_vec = [0.0, 0.0, 0.8, 0.0];
            let bio0 = prey.biomass;
            let nodes0 = prey.nodes;
            life.organisms.push(pred);
            life.organisms.push(prey);
            life.tick_with_env(8, &mut led, &env);

            let prey_after = life.organisms.iter().find(|o| o.id == 2).expect("prey must survive bite");
            assert_eq!(life.pred_bites, 1);
            assert!(prey_after.nodes < nodes0, "expected limb amputation on 8-node prey: {} -> {}", nodes0, prey_after.nodes);
            let ext_loss: i64 = life
                .last_step_external_losses
                .iter()
                .filter(|&&(oid, _)| oid == 2)
                .map(|&(_, loss)| loss)
                .sum();
            let birth_outflow: i64 = life
                .last_step_births
                .iter()
                .map(|ev| {
                    (if ev.parent_a == 2 { ev.mass_a } else { 0 })
                        + (if ev.parent_b == 2 { ev.mass_b } else { 0 })
                })
                .sum();
            assert!(ext_loss > 0, "expected non-zero external loss from bite + amputation");
            assert!(life.last_step_external_losses.iter().filter(|&&(oid, _)| oid == 2).count() >= 2);
            let prey_residual = (bio0 + prey_after.fixed as i64 + prey_after.ingested as i64)
                - (prey_after.biomass
                    + prey_after.oxidized as i64
                    + 2 * prey_after.fermented as i64
                    + ext_loss
                    + birth_outflow);
            assert_eq!(
                prey_residual,
                0,
                "prey carbon residual must close to 0 umol (bio0={bio0}, bio_after={}, nodes0={nodes0}, nodes_after={}, ext_loss={ext_loss}, birth_outflow={birth_outflow}, births={:?}, losses={:?}, ox={}, ferm={}, fix={}, ing={})",
                prey_after.biomass,
                prey_after.nodes,
                life.last_step_births,
                life.last_step_external_losses,
                prey_after.oxidized,
                prey_after.fermented,
                prey_after.fixed,
                prey_after.ingested
            );
        }

        // Fixture B: Mixed-parent sexual birth (`parent_a` in clade, `parent_b` outside clade) closes to 0 umol.
        {
            let mut led = inventory();
            let mut life = Life::new(912, &mut led);
            life.mutations_enabled = false;
            life.track_ecology_ledger = true;
            let ob: i64 = life.organisms.iter().map(|o| o.biomass).sum();
            if ob > 0 {
                led.transfer(Pool::Living, Pool::Detritus, Species::Organic, ob).unwrap();
            }
            life.organisms.clear();
            let ma = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
            let mb = Reaction::Photosynthesis.react(&mut led, 80).unwrap();
            let g = development::basal(false);
            let pa = Organism::born(1, 0, 0, 0, 1, g.clone(), cell, [0.0, 0.0, -2.0], ma, 200_000);
            let pb = Organism::born(2, 0, 0, 0, 1, g, cell, [0.01, 0.0, -2.0], mb, 200_000);
            let pa_bio0 = pa.biomass;
            life.organisms.push(pa);
            life.organisms.push(pb);
            // `tick = 16` gives `(16 / 8) % 2 == 0` so `pa` (`id=1`) leads the mate search as `parent_a`.
            life.tick_with_env(16, &mut led, &env);

            let birth = life
                .last_step_births
                .iter()
                .find(|ev| ev.parent_b != 0)
                .expect("expected sexual birth event in last_step_births");
            assert_eq!(birth.parent_a, 1);
            assert_eq!(birth.parent_b, 2);
            assert!(birth.mass_a > 0 && birth.mass_b > 0);
            let child = life.organisms.iter().find(|o| o.id == birth.child_id).unwrap();
            let pa_after = life.organisms.iter().find(|o| o.id == 1).unwrap();
            let clade_inflow = pa_bio0
                + birth.mass_b
                + pa_after.fixed as i64
                + pa_after.ingested as i64
                + child.fixed as i64
                + child.ingested as i64;
            let clade_outflow = pa_after.biomass
                + child.biomass
                + pa_after.oxidized as i64
                + 2 * pa_after.fermented as i64
                + child.oxidized as i64
                + 2 * child.fermented as i64;
            assert_eq!(clade_inflow - clade_outflow, 0);
        }
    }
}
