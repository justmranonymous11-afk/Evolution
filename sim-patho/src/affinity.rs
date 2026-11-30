//! 64-bit surface-tag catalytic fitness, single-cycle POPCNT lock-and-key binding,
//! and adaptive pattern-memory / self-reactivity affinities.
//!
//! Every affinity function is a pure function of its 64-bit integer arguments and
//! depends solely on Hamming / complement-Hamming distance (`u64::count_ones`),
//! making it strictly invariant under any bit-permutation or global XOR relabeling.

use protocol::DEFAULT_SURFACE_TAGS;

/// Gaussian width (in Hamming bits) for catalytic surface-tag efficiency.
pub const CATALYTIC_SIGMA: f64 = 12.0;

/// Gaussian width (in complement-Hamming bits) for lock-and-key receptor binding.
/// At `d_H = 0` vs `d_H = 12`, gives `K(0) / K(12) = exp(144 / 35.28) ~= 59.24x >= 50x`.
pub const BINDING_SIGMA: f64 = 4.2;

/// Gaussian width (in complement-Hamming bits) for adaptive memory & antibody probes.
/// Narrower than receptor binding (`3.2 < 4.2`) so imprinted memory (`d <= 2`, K >= 0.82)
/// strongly recognizes matched strains (`> 0.5` for `d <= 3`) while allowing genuine
/// antigenic escape around the 64-bit receptor shell (`d >= 4`, K <= 0.46).
pub const MEMORY_SIGMA: f64 = 3.2;

/// Complement-Hamming threshold below which a memory slot cross-reacts with `self_tag`.
pub const SELF_REACTIVE_HAMMING_LIMIT: u32 = 14;

/// Per-micromole per-tick encounter hazard rate for local particle exposure.
/// Calibrated so physiological doses (`1..=100` umol) stay sub-saturating and preserve
/// `p_inf(match) / p_inf(mismatch at d_H >= 12) >= 50x`.
pub const EXPOSURE_RATE: f64 = 0.002;

/// Default catalytic optima corresponding to `[NutrientPermease, AdhesionCadherin, GameteBindin]`.
pub const DEFAULT_CATALYTIC_OPTIMA: [u64; 3] = DEFAULT_SURFACE_TAGS;

/// Exact 64-bit Hamming distance `d_H(a, b) = popcnt(a ^ b)`.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Exact 64-bit complementary Hamming distance `d_comp(a, b) = popcnt(a ^ !b)`.
/// Strictly symmetric: `a ^ !b == !a ^ b`.
#[inline]
pub fn complement_distance(a: u64, b: u64) -> u32 {
    (a ^ !b).count_ones()
}

/// Catalytic nutrient/structural efficiency of a host surface tag against its biochemical optimum:
/// `eta = exp(-d_H(tag, optimum)^2 / (2 * 12.0^2))`.
///
/// Deleting, zeroing, or heavily corrupting a tag collapses catalytic uptake toward 0,
/// enforcing a genuine evolutionary tradeoff against receptor-loss cheating.
#[inline]
pub fn catalytic_efficiency(tag: u64, optimum: u64) -> f64 {
    let d = hamming_distance(tag, optimum) as f64;
    libm::exp(-(d * d) / (2.0 * CATALYTIC_SIGMA * CATALYTIC_SIGMA))
}

/// Evaluates catalytic efficiency for all three essential host surface tags.
#[inline]
pub fn host_catalytic_efficiencies(surface_tags: &[u64; 3], optima: &[u64; 3]) -> [f64; 3] {
    [
        catalytic_efficiency(surface_tags[0], optima[0]),
        catalytic_efficiency(surface_tags[1], optima[1]),
        catalytic_efficiency(surface_tags[2], optima[2]),
    ]
}

/// Lock-and-key binding affinity between a mobile replicator key and a host surface tag:
/// `K_bind = exp(-(packet_key ^ !surface_tag).count_ones()^2 / (2 * 4.2^2))`.
///
/// Purely a function of `(packet_key, surface_tag)` (relabel-invariant under arbitrary
/// 64-bit permutations and global XOR masks), yielding `>= 59x` selectivity for
/// `d_H = 0` vs `d_H >= 12`.
#[inline]
pub fn binding_affinity(packet_key: u64, surface_tag: u64) -> f64 {
    let d = complement_distance(packet_key, surface_tag) as f64;
    libm::exp(-(d * d) / (2.0 * BINDING_SIGMA * BINDING_SIGMA))
}

/// Selects the highest-affinity cognate receptor among a host's 3 surface tags.
#[inline]
pub fn best_binding_affinity(packet_key: u64, surface_tags: &[u64; 3]) -> (usize, f64) {
    let mut best_idx = 0usize;
    let mut best_val = binding_affinity(packet_key, surface_tags[0]);
    for (idx, &tag) in surface_tags.iter().enumerate().skip(1) {
        let val = binding_affinity(packet_key, tag);
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    (best_idx, best_val)
}

/// Per-tick infection probability from encountering `local_mass_umol` of particles
/// with `packet_key` on a receptor `surface_tag`, modulated by commensal microbiome
/// competitive exclusion `shield` in `(0.0, 1.0]`.
#[inline]
pub fn infection_probability(
    packet_key: u64,
    surface_tag: u64,
    local_mass_umol: i64,
    shield: f64,
) -> f64 {
    if local_mass_umol <= 0 || !shield.is_finite() || shield <= 0.0 {
        return 0.0;
    }
    let k_bind = binding_affinity(packet_key, surface_tag);
    let lambda = EXPOSURE_RATE * k_bind * shield.clamp(0.0, 1.0) * (local_mass_umol as f64);
    (1.0 - libm::exp(-lambda)).clamp(0.0, 1.0)
}

/// Adaptive pattern-memory / antibody probe complementarity affinity:
/// `K_mem = exp(-(memory_slot ^ !packet_key).count_ones()^2 / (2 * 3.2^2))`.
#[inline]
pub fn memory_affinity(memory_slot: u64, packet_key: u64) -> f64 {
    let d = complement_distance(memory_slot, packet_key) as f64;
    libm::exp(-(d * d) / (2.0 * MEMORY_SIGMA * MEMORY_SIGMA))
}

/// Returns `true` if a host adaptive memory slot cross-reacts with the host's own `self_tag`
/// (`(memory_slot ^ !self_tag).count_ones() < 14`), causing autoimmune tissue damage.
#[inline]
pub fn is_self_reactive(memory_slot: u64, self_tag: u64) -> bool {
    complement_distance(memory_slot, self_tag) < SELF_REACTIVE_HAMMING_LIMIT
}

/// Applies an arbitrary bit-position permutation `perm` (`perm[dst] = src`) to a 64-bit word.
/// Useful for verifying strict relabel invariance of all 64-bit affinity laws.
pub fn permute_bits(word: u64, perm: &[u8; 64]) -> u64 {
    let mut out = 0u64;
    for (dst, &src) in perm.iter().enumerate() {
        let bit = (word >> (src & 63)) & 1;
        out |= bit << dst;
    }
    out
}
