//! Modular segment CPGs + 24-latent Predictive Forebrain.
//! Strictly embodied: accepts ONLY `&LocalSensoryInput` (zero global coordinates,
//! zero entity IDs, zero species labels, zero probe flags).
//!
//! Exact predictive-coding equations:
//!   z_hat_t = tanh(W_trans * z_{t-1} + W_eff * a_{t-1} + b_z)
//!   s_hat_t = tanh(W_pred * z_hat_t + b_s)
//!   eps_t   = s_t - s_hat_t
//!   z_t     = (1 - gamma_z) * z_hat_t + gamma_z * tanh(W_enc * eps_t)
//!   M(t)    = w_DA * Delta_R_intero + w_NE * ||eps_t||
//!   Delta W_pred = eta_eff * eps_t * z_hat_t^T
use protocol::{Genome, LocalSensoryInput};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
#[cfg(target_arch = "x86_64")]
use crate::simd4::{avx2_available, F64x4};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub const N_LAT: usize = 24;
pub const N_SENS: usize = 16;
pub const N_ACT: usize = 4;
pub const N_CPG: usize = 8;
/// Number of strictly local afferent channels driving the evolvable sensorimotor reflex matrix.
pub const N_AFF: usize = 8;

/// Exact IEEE-754 `libm::pow(0.9, step as f64)` rollout discounts for `step in 0..4`.
const ROLLOUT_DISCOUNT: [f64; 4] = [1.0, 0.9, 0.81, 0.7290000000000001];

#[inline]
pub(crate) fn use_avx2_brain_mode(simd_mode: crate::SimdMode) -> bool {
    use_avx2_brain(simd_mode)
}

#[inline]
pub(crate) fn rot_table_ref() -> &'static [(f64, f64); N_LAT / 2] {
    rot_table()
}

#[inline(always)]
fn use_avx2_brain(simd_mode: crate::SimdMode) -> bool {
    match simd_mode {
        crate::SimdMode::Scalar | crate::SimdMode::Sse2 => false,
        crate::SimdMode::Auto | crate::SimdMode::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                avx2_available()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
    }
}

#[inline(always)]
fn nz_tanh(x: f64) -> f64 {
    if x.to_bits() == 0 {
        0.0
    } else {
        libm::tanh(x)
    }
}

/// Project strictly local receptors from `&LocalSensoryInput` into the 16-lane sensory vector `s_t`.
#[inline]
pub fn encode_local_sensory(s: &LocalSensoryInput) -> [f64; N_SENS] {
    let h = &s.eye_hexels;
    let q0 = (((0.0 + f64::from(h[0]) * 0.25) + f64::from(h[1]) * 0.25)
        + f64::from(h[4]) * 0.25)
        + f64::from(h[5]) * 0.25;
    let q1 = (((0.0 + f64::from(h[2]) * 0.25) + f64::from(h[3]) * 0.25)
        + f64::from(h[6]) * 0.25)
        + f64::from(h[7]) * 0.25;
    let q2 = (((0.0 + f64::from(h[8]) * 0.25) + f64::from(h[9]) * 0.25)
        + f64::from(h[12]) * 0.25)
        + f64::from(h[13]) * 0.25;
    let q3 = (((0.0 + f64::from(h[10]) * 0.25) + f64::from(h[11]) * 0.25)
        + f64::from(h[14]) * 0.25)
        + f64::from(h[15]) * 0.25;
    let quad = [q0, q1, q2, q3];
    let rms_l = if s.sound_lr[0].iter().all(|v| v.to_bits() == 0) {
        0.0
    } else {
        libm::sqrt(s.sound_lr[0].iter().map(|v| v * v).sum::<f64>() / 8.0)
    };
    let rms_r = if s.sound_lr[1].iter().all(|v| v.to_bits() == 0) {
        0.0
    } else {
        libm::sqrt(s.sound_lr[1].iter().map(|v| v * v).sum::<f64>() / 8.0)
    };
    [
        s.photons[0].clamp(-1.0, 1.0),
        s.photons[1].clamp(-1.0, 1.0),
        s.photons[2].clamp(-1.0, 1.0),
        s.photons[3].clamp(-1.0, 1.0),
        s.photons[4].clamp(-1.0, 1.0),
        nz_tanh(quad[0]),
        nz_tanh(quad[1]),
        nz_tanh(quad[2]),
        nz_tanh(quad[3]),
        nz_tanh(rms_l),
        nz_tanh(rms_r),
        nz_tanh(s.sound_itd * 5000.0),
        nz_tanh(s.chemicals[0] + s.chemicals[1] + s.chemicals[2] - s.chemicals[3]),
        s.strain.clamp(-1.0, 1.0),
        (2.0 * s.reserves.clamp(0.0, 1.0) - 1.0),
        nz_tanh(s.contact_force - s.damage),
    ]
}

/// Resting spinal CPG frequency (Hz); full drive raises it ~28% (to ~3.2 Hz).
pub const CPG_BASE_HZ: f64 = 2.5;

/// Modular CTRNN segment CPG oscillator with inter-module phase coupling.
/// `outputs[i] = A * sin(phase - i * phase_lag)`: a genuine traveling wave down the body levels
/// (root -> distal), with a separate bilateral steering bias `turn` applied by the hinge solver
/// (mirrored hinges receive mirrored bias, producing real hydrodynamic yaw torque).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentCpg {
    pub phase: f64,
    pub omega: f64,
    pub phase_lag: f64,
    pub outputs: [f64; N_CPG],
    /// Current oscillation amplitude `A = tanh(2 * drive_eff)` in `[0, 1]`.
    #[serde(default)]
    pub amplitude: f64,
    /// Current bilateral steering command in `[-1, 1]` (`> 0` = yaw toward body-right).
    #[serde(default)]
    pub turn: f64,
}

impl Default for SegmentCpg {
    fn default() -> Self {
        Self {
            phase: 0.0,
            omega: std::f64::consts::TAU * CPG_BASE_HZ,
            phase_lag: 1.0,
            outputs: [0.0; N_CPG],
            amplitude: 0.0,
            turn: 0.0,
        }
    }
}

impl SegmentCpg {
    /// Advance the CPG with a fully fed interoceptive state.
    pub fn step(&mut self, drive: f64, turn: f64, dt: f64) {
        self.step_intero(drive, turn, 1.0, dt);
    }

    /// Advance `omega` and wrapped `phase` `[0, TAU)` once for batched `sincos`, returning `(phase, d)`.
    #[inline]
    pub(crate) fn begin_intero_phase(&mut self, drive: f64, dt: f64) -> (f64, f64) {
        let drive = if drive.is_finite() { drive } else { 0.0 };
        let d = drive.abs().clamp(0.0, 1.0);
        self.omega = std::f64::consts::TAU * CPG_BASE_HZ * (1.0 + 0.28 * d);
        let p_next = self.phase + self.omega * dt;
        self.phase = if p_next >= 0.0 && p_next < std::f64::consts::TAU {
            p_next
        } else if p_next >= std::f64::consts::TAU && p_next < 2.0 * std::f64::consts::TAU {
            p_next - std::f64::consts::TAU
        } else {
            p_next.rem_euclid(std::f64::consts::TAU)
        };
        (self.phase, d)
    }

    /// Finish CPG step using `d` from `begin_intero_phase` and precomputed `(sin(phase), cos(phase))`.
    #[inline]
    pub(crate) fn finish_intero_with_sincos(
        &mut self,
        d: f64,
        turn: f64,
        s_init: f64,
        c_init: f64,
    ) {
        let amp = fast_tanh(2.5 * d).clamp(0.0, 1.0);
        self.amplitude = amp;
        self.turn = if turn.is_finite() { turn.clamp(-1.0, 1.0) } else { 0.0 };
        debug_assert_eq!(
            (s_init.to_bits(), c_init.to_bits()),
            {
                let (es, ec) = libm::sincos(self.phase);
                (es.to_bits(), ec.to_bits())
            }
        );
        let (mut s, mut c) = (s_init, c_init);
        let (sl, cl) = if self.phase_lag == 1.0 {
            (0.8414709848078965_f64, 0.5403023058681398_f64)
        } else {
            libm::sincos(self.phase_lag)
        };
        for out in &mut self.outputs {
            *out = (amp * s).clamp(-amp, amp);
            let next_s = s * cl - c * sl;
            let next_c = c * cl + s * sl;
            s = next_s;
            c = next_c;
        }
    }

    /// Advance the CPG by `dt` purely from the descending neural motor drive `drive` and steering
    /// bias `turn` (zero hardwired hunger-swimming floor: foraging drive must evolve via neural
    /// `w_reflex` / `w_act` weights acting on local interoceptive `reserves`).
    pub fn step_intero(&mut self, drive: f64, turn: f64, _reserves: f64, dt: f64) {
        let drive = if drive.is_finite() { drive } else { 0.0 };
        let d = drive.abs().clamp(0.0, 1.0);
        self.omega = std::f64::consts::TAU * CPG_BASE_HZ * (1.0 + 0.28 * d);
        let p_next = self.phase + self.omega * dt;
        self.phase = if p_next >= 0.0 && p_next < std::f64::consts::TAU {
            p_next
        } else if p_next >= std::f64::consts::TAU && p_next < 2.0 * std::f64::consts::TAU {
            p_next - std::f64::consts::TAU
        } else {
            p_next.rem_euclid(std::f64::consts::TAU)
        };
        let amp = fast_tanh(2.5 * d).clamp(0.0, 1.0);
        self.amplitude = amp;
        self.turn = if turn.is_finite() { turn.clamp(-1.0, 1.0) } else { 0.0 };
        // Exact angle-addition recurrence for `sin(phase - i * phase_lag)`: 1 sincos
        // instead of `N_CPG` separate `libm::sin` calls per tick.
        let (mut s, mut c) = libm::sincos(self.phase);
        let (sl, cl) = if self.phase_lag == 1.0 {
            (0.8414709848078965_f64, 0.5403023058681398_f64)
        } else {
            libm::sincos(self.phase_lag)
        };
        for out in &mut self.outputs {
            *out = (amp * s).clamp(-amp, amp);
            let next_s = s * cl - c * sl;
            let next_c = c * cl + s * sl;
            s = next_s;
            c = next_c;
        }
    }
}

#[derive(Clone, Debug)]
struct CustomLatentParams {
    w_eff: [[f32; N_ACT]; N_LAT],
    b_z: [f64; N_LAT],
    rot_theta: [f64; N_LAT / 2],
}

const fn default_w_eff() -> [[f32; N_ACT]; N_LAT] {
    let mut w_eff = [[0.0f32; N_ACT]; N_LAT];
    let mut a = 0;
    while a < N_ACT {
        w_eff[16 + 2 * a][a] = 1.15;
        w_eff[16 + 2 * a + 1][a] = -0.85;
        w_eff[2 * a][a] = 0.25;
        a += 1;
    }
    w_eff
}

const fn default_rot_theta() -> [f64; N_LAT / 2] {
    let mut rot_theta = [0.0; N_LAT / 2];
    let mut b = 0;
    while b < N_LAT / 2 {
        let period = 6.0 + (b as f64) * 5.2;
        rot_theta[b] = std::f64::consts::TAU / period;
        b += 1;
    }
    rot_theta
}

static DEFAULT_W_EFF: [[f32; N_ACT]; N_LAT] = default_w_eff();
static DEFAULT_B_Z: [f64; N_LAT] = [0.0; N_LAT];
static DEFAULT_ROT_THETA: [f64; N_LAT / 2] = default_rot_theta();

fn make_custom_latent(
    w_eff: [[f32; N_ACT]; N_LAT],
    b_z: [f64; N_LAT],
    rot_theta: [f64; N_LAT / 2],
) -> Option<Box<CustomLatentParams>> {
    let eq_eff = w_eff.iter().zip(DEFAULT_W_EFF.iter()).all(|(r, d)| {
        r.iter().zip(d.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
    });
    let eq_bz = b_z
        .iter()
        .zip(DEFAULT_B_Z.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits());
    let eq_rot = rot_theta
        .iter()
        .zip(DEFAULT_ROT_THETA.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits());
    if eq_eff && eq_bz && eq_rot {
        None
    } else {
        Some(Box::new(CustomLatentParams {
            w_eff,
            b_z,
            rot_theta,
        }))
    }
}

/// 24-Latent Predictive Forebrain Controller.
/// Implements exact local predictive coding, 3-factor neuromodulated plasticity,
/// efference-copy reafference cancellation, and sandboxed open-loop `plan_horizon` rollout.
#[derive(Clone, Debug)]
pub struct PredictiveForebrain {
    /// Last emitted 4-channel motor/signaling action `[thrust/osc, turn, grip/bite, vocal/chroma]`.
    action_vec: [f64; N_ACT],
    /// Legacy-compatible scalar observables (`action`, `predicted`, `error`, `state`).
    pub action: f64,
    pub predicted: f64,
    pub error: f64,
    pub state: f64,
    /// Strictly local passive RC temporal trace of filtered bilateral retinal contrast (zero sign bias).
    pub optomotor_int: f64,
    /// Evolvable, 3-factor-plastic local sensorimotor reflex matrix `W_reflex` (`4 x 8`) acting on
    /// `[1.0, 1-reserves, lr_light, optomotor_rc, lr_sound, chem, contact-damage, strain]`.
    /// Identically `0.0` at Tick-0 basal founders; evolves strictly from NEAT loci + DA plasticity.
    pub w_reflex: [[f32; N_AFF]; N_ACT],
    /// Eligibility trace for 3-factor dopamine plasticity on `w_reflex`.
    pub elig_reflex: [[f32; N_AFF]; N_ACT],
    /// Evolvable external sensory cue valuation weights `[light, chem, contact-damage]` used during
    /// open-loop imagination rollout alongside basal internal ATP homeostasis (`s_sim[14]`).
    /// Identically `[0.0; 3]` in `Default` and at Tick-0 basal founders.
    pub w_val: [f64; 3],
    /// Current 24-dimensional latent state `z_t in [-1, 1]^24`.
    pub z: [f64; N_LAT],
    /// Predicted latent state `z_hat_t`.
    pub z_hat: [f64; N_LAT],
    /// Last sensory vector `s_t`.
    pub s_last: [f64; N_SENS],
    /// Predicted sensory vector `s_hat_t`.
    pub s_hat: [f64; N_SENS],
    /// Prediction error `eps_t = s_t - s_hat_t`.
    pub eps: [f64; N_SENS],
    /// Forward predictive readout weights `W_pred` (`16 x 24`, stored compactly as `f32`).
    pub w_pred: [[f32; N_LAT]; N_SENS],
    /// Sensory prediction bias `b_s`.
    pub b_s: [f64; N_SENS],
    /// 3-factor motor policy readout `W_act` (`4 x 24`) with eligibility trace `elig_act`.
    pub w_act: [[f32; N_LAT]; N_ACT],
    pub elig_act: [[f32; N_LAT]; N_ACT],
    /// Rare out-of-line override when `w_eff`, `b_z`, or `rot_theta` differ from fixed constants.
    custom_latent: Option<Box<CustomLatentParams>>,
    /// Latent recurrence decay / encoding mixing rate `gamma_z`.
    pub gamma_z: f64,
    /// Neuromodulation weights `(w_DA, w_NE)`.
    pub w_da: f64,
    pub w_ne: f64,
    /// Last interoceptive state `R_intero = reserves - damage`.
    pub prev_intero: f64,
    /// Last neuromodulator components & weight-delta norm for Phase-B `PredictivePacket`.
    pub last_mod_da: f64,
    pub last_mod_ne: f64,
    pub last_weight_delta_norm: f64,
}

#[derive(Serialize)]
#[serde(rename = "PredictiveForebrain")]
struct PredictiveForebrainSerdeRef<'a> {
    action_vec: &'a [f64; N_ACT],
    action: f64,
    predicted: f64,
    error: f64,
    state: f64,
    optomotor_int: f64,
    w_reflex: &'a [[f32; N_AFF]; N_ACT],
    elig_reflex: &'a [[f32; N_AFF]; N_ACT],
    w_val: &'a [f64; 3],
    z: &'a [f64; N_LAT],
    z_hat: &'a [f64; N_LAT],
    s_last: &'a [f64; N_SENS],
    s_hat: &'a [f64; N_SENS],
    eps: &'a [f64; N_SENS],
    w_pred: &'a [[f32; N_LAT]; N_SENS],
    b_s: &'a [f64; N_SENS],
    w_eff: &'a [[f32; N_ACT]; N_LAT],
    b_z: &'a [f64; N_LAT],
    w_act: &'a [[f32; N_LAT]; N_ACT],
    elig_act: &'a [[f32; N_LAT]; N_ACT],
    rot_theta: &'a [f64; N_LAT / 2],
    gamma_z: f64,
    w_da: f64,
    w_ne: f64,
    prev_intero: f64,
    last_mod_da: f64,
    last_mod_ne: f64,
    last_weight_delta_norm: f64,
}

#[derive(Deserialize)]
#[serde(rename = "PredictiveForebrain")]
struct PredictiveForebrainSerdeOwned {
    action_vec: [f64; N_ACT],
    action: f64,
    predicted: f64,
    error: f64,
    state: f64,
    #[serde(default)]
    optomotor_int: f64,
    #[serde(default)]
    w_reflex: [[f32; N_AFF]; N_ACT],
    #[serde(default)]
    elig_reflex: [[f32; N_AFF]; N_ACT],
    #[serde(default)]
    w_val: [f64; 3],
    z: [f64; N_LAT],
    z_hat: [f64; N_LAT],
    s_last: [f64; N_SENS],
    s_hat: [f64; N_SENS],
    eps: [f64; N_SENS],
    w_pred: [[f32; N_LAT]; N_SENS],
    b_s: [f64; N_SENS],
    w_eff: [[f32; N_ACT]; N_LAT],
    b_z: [f64; N_LAT],
    w_act: [[f32; N_LAT]; N_ACT],
    elig_act: [[f32; N_LAT]; N_ACT],
    rot_theta: [f64; N_LAT / 2],
    gamma_z: f64,
    w_da: f64,
    w_ne: f64,
    prev_intero: f64,
    last_mod_da: f64,
    last_mod_ne: f64,
    last_weight_delta_norm: f64,
}

impl Serialize for PredictiveForebrain {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        PredictiveForebrainSerdeRef {
            action_vec: &self.action_vec,
            action: self.action,
            predicted: self.predicted,
            error: self.error,
            state: self.state,
            optomotor_int: self.optomotor_int,
            w_reflex: &self.w_reflex,
            elig_reflex: &self.elig_reflex,
            w_val: &self.w_val,
            z: &self.z,
            z_hat: &self.z_hat,
            s_last: &self.s_last,
            s_hat: &self.s_hat,
            eps: &self.eps,
            w_pred: &self.w_pred,
            b_s: &self.b_s,
            w_eff: self.w_eff(),
            b_z: self.b_z(),
            w_act: &self.w_act,
            elig_act: &self.elig_act,
            rot_theta: self.rot_theta(),
            gamma_z: self.gamma_z,
            w_da: self.w_da,
            w_ne: self.w_ne,
            prev_intero: self.prev_intero,
            last_mod_da: self.last_mod_da,
            last_mod_ne: self.last_mod_ne,
            last_weight_delta_norm: self.last_weight_delta_norm,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PredictiveForebrain {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = PredictiveForebrainSerdeOwned::deserialize(deserializer)?;
        Ok(Self {
            action_vec: s.action_vec,
            action: s.action,
            predicted: s.predicted,
            error: s.error,
            state: s.state,
            optomotor_int: s.optomotor_int,
            w_reflex: s.w_reflex,
            elig_reflex: s.elig_reflex,
            w_val: s.w_val,
            z: s.z,
            z_hat: s.z_hat,
            s_last: s.s_last,
            s_hat: s.s_hat,
            eps: s.eps,
            w_pred: s.w_pred,
            b_s: s.b_s,
            w_act: s.w_act,
            elig_act: s.elig_act,
            custom_latent: make_custom_latent(s.w_eff, s.b_z, s.rot_theta),
            gamma_z: s.gamma_z,
            w_da: s.w_da,
            w_ne: s.w_ne,
            prev_intero: s.prev_intero,
            last_mod_da: s.last_mod_da,
            last_mod_ne: s.last_mod_ne,
            last_weight_delta_norm: s.last_weight_delta_norm,
        })
    }
}

impl Default for PredictiveForebrain {
    fn default() -> Self {
        // Zero initial latent-to-motor readout (eliminates any built-in scototactic or turn bias;
        // basal Tick-0 founders start completely blank and evolve motor circuits via NEAT loci + DA).
        let w_act = [[0.0f32; N_LAT]; N_ACT];
        Self {
            z: [0.0; N_LAT],
            z_hat: [0.0; N_LAT],
            s_last: [0.0; N_SENS],
            s_hat: [0.0; N_SENS],
            eps: [0.0; N_SENS],
            w_pred: [[0.0; N_LAT]; N_SENS],
            b_s: [0.0; N_SENS],
            w_act,
            elig_act: [[0.0; N_LAT]; N_ACT],
            custom_latent: None,
            gamma_z: 0.32,
            w_da: 0.65,
            w_ne: 1.0,
            prev_intero: 0.5,
            last_mod_da: 0.0,
            last_mod_ne: 0.0,
            last_weight_delta_norm: 0.0,
            action_vec: [0.0; N_ACT],
            action: 0.0,
            predicted: 0.0,
            error: 0.0,
            state: 0.0,
            optomotor_int: 0.0,
            w_reflex: [[0.0; N_AFF]; N_ACT],
            elig_reflex: [[0.0; N_AFF]; N_ACT],
            w_val: [0.0; 3],
        }
    }
}

impl PredictiveForebrain {
    #[inline]
    pub fn w_eff(&self) -> &[[f32; N_ACT]; N_LAT] {
        match &self.custom_latent {
            Some(c) => &c.w_eff,
            None => &DEFAULT_W_EFF,
        }
    }

    #[inline]
    pub fn w_eff_mut(&mut self) -> &mut [[f32; N_ACT]; N_LAT] {
        &mut self.ensure_custom_latent().w_eff
    }

    #[inline]
    pub fn b_z(&self) -> &[f64; N_LAT] {
        match &self.custom_latent {
            Some(c) => &c.b_z,
            None => &DEFAULT_B_Z,
        }
    }

    #[inline]
    pub fn b_z_mut(&mut self) -> &mut [f64; N_LAT] {
        &mut self.ensure_custom_latent().b_z
    }

    #[inline]
    pub fn rot_theta(&self) -> &[f64; N_LAT / 2] {
        match &self.custom_latent {
            Some(c) => &c.rot_theta,
            None => &DEFAULT_ROT_THETA,
        }
    }

    #[inline]
    fn ensure_custom_latent(&mut self) -> &mut CustomLatentParams {
        self.custom_latent.get_or_insert_with(|| {
            Box::new(CustomLatentParams {
                w_eff: DEFAULT_W_EFF,
                b_z: DEFAULT_B_Z,
                rot_theta: DEFAULT_ROT_THETA,
            })
        })
    }
}

/// Fast, deterministic, strictly monotone rational Padé approximation of `tanh(x)`
/// (exact IEEE-754 arithmetic across architectures, zero libm calls on the hot path).
#[inline(always)]
fn fast_tanh(x: f64) -> f64 {
    if x >= 3.0 {
        1.0
    } else if x <= -3.0 {
        -1.0
    } else {
        let x2 = x * x;
        x * (27.0 + x2) / (27.0 + 9.0 * x2)
    }
}

fn fast_tanh_batch4_scalar_x4(xs: &[f64; N_SENS]) -> [f64; N_SENS] {
    let mut out = [0.0; N_SENS];
    for lane in 0..4 {
        let x0 = xs[lane];
        let x1 = xs[lane + 4];
        let x2 = xs[lane + 8];
        let x3 = xs[lane + 12];
        let safe = |x: f64| if x > -3.0 && x < 3.0 { x } else { 0.0 };
        let (s0, s1, s2, s3) = (safe(x0), safe(x1), safe(x2), safe(x3));
        let (q0, q1, q2, q3) = (s0 * s0, s1 * s1, s2 * s2, s3 * s3);
        let d0 = 27.0 + 9.0 * q0;
        let d1 = 27.0 + 9.0 * q1;
        let d2 = 27.0 + 9.0 * q2;
        let d3 = 27.0 + 9.0 * q3;
        let p01 = d0 * d1;
        let p23 = d2 * d3;
        let inv_p = 1.0 / (p01 * p23);
        let i01 = p23 * inv_p;
        let i23 = p01 * inv_p;
        let inv0 = d1 * i01;
        let inv1 = d0 * i01;
        let inv2 = d3 * i23;
        let inv3 = d2 * i23;
        let fin = |x: f64, s: f64, q: f64, inv: f64| {
            if x >= 3.0 {
                1.0
            } else if x <= -3.0 {
                -1.0
            } else {
                (s * (27.0 + q)) * inv
            }
        };
        out[lane] = fin(x0, s0, q0, inv0);
        out[lane + 4] = fin(x1, s1, q1, inv1);
        out[lane + 8] = fin(x2, s2, q2, inv2);
        out[lane + 12] = fin(x3, s3, q3, inv3);
    }
    out
}

fn fast_tanh_batch6_scalar_x4(xs: &[f64; N_LAT]) -> [f64; N_LAT] {
    let mut out = [0.0; N_LAT];
    let batch3 = |x0: f64, x1: f64, x2: f64| -> [f64; 3] {
        let safe = |x: f64| if x > -3.0 && x < 3.0 { x } else { 0.0 };
        let (s0, s1, s2) = (safe(x0), safe(x1), safe(x2));
        let (q0, q1, q2) = (s0 * s0, s1 * s1, s2 * s2);
        let d0 = 27.0 + 9.0 * q0;
        let d1 = 27.0 + 9.0 * q1;
        let d2 = 27.0 + 9.0 * q2;
        let p01 = d0 * d1;
        let inv_p = 1.0 / (p01 * d2);
        let i01 = d2 * inv_p;
        let inv2 = p01 * inv_p;
        let inv0 = d1 * i01;
        let inv1 = d0 * i01;
        let fin = |x: f64, s: f64, q: f64, inv: f64| {
            if x >= 3.0 {
                1.0
            } else if x <= -3.0 {
                -1.0
            } else {
                (s * (27.0 + q)) * inv
            }
        };
        [fin(x0, s0, q0, inv0), fin(x1, s1, q1, inv1), fin(x2, s2, q2, inv2)]
    };
    for lane in 0..4 {
        let [y0, y1, y2] = batch3(xs[lane], xs[lane + 4], xs[lane + 8]);
        let [y3, y4, y5] = batch3(xs[lane + 12], xs[lane + 16], xs[lane + 20]);
        out[lane] = y0;
        out[lane + 4] = y1;
        out[lane + 8] = y2;
        out[lane + 12] = y3;
        out[lane + 16] = y4;
        out[lane + 20] = y5;
    }
    out
}

/// Precomputed damped 2x2 rotation coefficients `(decay * cos(theta), decay * sin(theta))`
/// matching `Default::rot_theta` so `predict_latent` executes zero `libm::cos`/`sin` calls.
fn rot_table() -> &'static [(f64, f64); N_LAT / 2] {
    static T: std::sync::OnceLock<[(f64, f64); N_LAT / 2]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|blk| {
            let period = 6.0 + (blk as f64) * 5.2;
            let theta = std::f64::consts::TAU / period;
            let decay = if blk < 8 { 0.95 } else { 0.35 };
            (decay * libm::cos(theta), decay * libm::sin(theta))
        })
    })
}

/// Pre-packed 4-lane `(cos, cos, cos1, cos1)` / `(-sin, sin, -sin1, sin1)` pairs for AVX2 loads.
pub(crate) fn rot_table_x4() -> &'static [([f64; 4], [f64; 4]); N_LAT / 4] {
    static T: std::sync::OnceLock<[([f64; 4], [f64; 4]); N_LAT / 4]> =
        std::sync::OnceLock::new();
    T.get_or_init(|| {
        let tbl = rot_table();
        std::array::from_fn(|pair| {
            let (c0, s0) = tbl[2 * pair];
            let (c1, s1) = tbl[2 * pair + 1];
            ([c0, c0, c1, c1], [-s0, s0, -s1, s1])
        })
    })
}

impl PredictiveForebrain {
    /// Construct a heritable forebrain strictly from `Genome::loci`.
    /// - Basal Tick-0 founders (`loci` with `innovation < 2` only) start with IDENTICALLY ZERO
    ///   sensorimotor reflexes (`w_reflex == 0.0`) and zero external rollout weights (`w_val == 0.0`),
    ///   eliminating any hardwired Braitenberg phototaxis or foraging floor.
    /// - Duplicated regulatory NEAT loci (`innovation >= 2`) decode with exact 50/50 parity sign
    ///   into `w_reflex` and `w_val`, allowing natural selection + 3-factor DA plasticity to evolve
    ///   arbitrary taxis, foraging drive, biting, and signaling circuits de novo.
    pub fn from_genome(g: &Genome) -> Self {
        let mut brain = Self::default();
        if g.loci.is_empty() {
            return brain;
        }
        let mut sum_w_act = [[0.0f64; 8]; N_ACT];
        let mut act_cnt = [0usize; N_ACT];
        for l in &g.loci {
            if l.innovation >= 2 {
                // Keep legacy low-nibble parity `(inn >> 2) & 1` for `w_val`,
                // while decorrelating direct reflex + routed `w_act` motor channels `(a0, a1)` and signs
                // across disjoint upper bits (`4..=23`) from DevGRN's low nibble (`inn % 16`).
                let leg_p0 = if ((l.innovation >> 2) & 1) == 0 { 1.0 } else { -1.0 };
                let a0 = ((l.innovation >> 4) as usize) % N_ACT;
                let step = 1 + ((((l.innovation >> 6) & 0xFFFF) * (N_ACT as u32 - 1)) >> 16) as usize;
                let a1 = (a0 + step) % N_ACT;
                let parity0 = if ((l.innovation >> 22) & 1) == 0 { 1.0 } else { -1.0 };
                let parity1 = if ((l.innovation >> 23) & 1) == 0 { 1.0 } else { -1.0 };
                act_cnt[a0] += 1;
                act_cnt[a1] += 1;
                for k in 0..N_AFF {
                    let w0 = f64::from(l.effective_neural_weight(0, k));
                    let w1 = f64::from(l.effective_neural_weight(1, k));
                    sum_w_act[a0][k] += parity0 * (w0 / 32768.0);
                    sum_w_act[a1][k] += parity1 * (w1 / 32768.0);
                    // Keep optical pathways (`lr_light`, `optomotor_int`) polarity-coherent on bit 24
                    // while preserving independent chemical polarity on bit 26 (exact 50/50 parity).
                    let ch_sign = match k {
                        2 | 3 => {
                            if ((l.innovation >> 24) & 1) == 0 {
                                1.0
                            } else {
                                -1.0
                            }
                        }
                        5 => {
                            if ((l.innovation >> 26) & 1) == 0 {
                                1.0
                            } else {
                                -1.0
                            }
                        }
                        _ => 1.0,
                    };
                    let mut d0 = parity0 * ch_sign * 0.95 * (w0 / 16384.0);
                    if (k == 0 || k == 1) && a0 == 1 {
                        // Prevent non-directional scalar inputs (`const`, `1 - reserves`) from locking turn rudder.
                        d0 *= 0.15;
                    }
                    brain.w_reflex[a0][k] =
                        (f64::from(brain.w_reflex[a0][k]) + d0).clamp(-2.5, 2.5) as f32;
                    let mut d1 = parity1 * ch_sign * 0.65 * (w1 / 16384.0);
                    if (k == 0 || k == 1) && a1 == 1 {
                        d1 *= 0.15;
                    }
                    brain.w_reflex[a1][k] =
                        (f64::from(brain.w_reflex[a1][k]) + d1).clamp(-2.5, 2.5) as f32;
                }
                let v_slot = (l.innovation as usize) % 3;
                brain.w_val[v_slot] = (brain.w_val[v_slot]
                    + leg_p0 * 0.35 * (f64::from(l.weights[0]) / 16384.0))
                    .clamp(-0.8, 0.8);
            }
        }
        if act_cnt[1] > 1 {
            let inv1 = 1.0 / (act_cnt[1] as f32);
            brain.w_reflex[1][0] *= inv1;
            brain.w_reflex[1][1] *= inv1;
        }
        for l in &g.loci {
            if l.innovation < 2 {
                for slot in 0..2 {
                    let a = (l.innovation as usize) * 2 + slot;
                    for k in 0..N_AFF {
                        let raw = i32::from(l.neural_cis[slot][k]);
                        if raw != 0 {
                            let mut d = 0.65 * (raw as f64 / 16384.0);
                            if (k == 0 || k == 1) && a == 1 {
                                d *= 0.15;
                            }
                            brain.w_reflex[a][k] =
                                (f64::from(brain.w_reflex[a][k]) + d).clamp(-2.5, 2.5) as f32;
                        }
                    }
                }
            }
        }
        for a in 0..N_ACT {
            if act_cnt[a] > 0 {
                let inv_c = 1.0 / (act_cnt[a] as f64);
                for j in 0..N_LAT {
                    let g_w = sum_w_act[a][(j + a * 2) % 8] * inv_c;
                    brain.w_act[a][j] = (0.30 * g_w).clamp(-0.35, 0.35) as f32;
                }
            }
        }
        brain
    }

    /// Apply structured transition `W_trans * z_prev + W_eff * a_prev + b_z` + `tanh`.
    #[inline]
    fn predict_latent(&self, z_prev: &[f64; N_LAT], a_prev: &[f64; N_ACT]) -> [f64; N_LAT] {
        let mut out = [0.0; N_LAT];
        let tbl = rot_table();
        let bz = self.b_z();
        let weff = self.w_eff();
        for blk in 0..(N_LAT / 2) {
            let i0 = 2 * blk;
            let i1 = i0 + 1;
            let (c, s) = tbl[blk];
            let mut v0 = c * z_prev[i0] - s * z_prev[i1] + bz[i0];
            let mut v1 = s * z_prev[i0] + c * z_prev[i1] + bz[i1];
            let prev_blk = (blk + (N_LAT / 2) - 1) % (N_LAT / 2);
            v0 += 0.08 * z_prev[2 * prev_blk];
            v1 += 0.08 * z_prev[2 * prev_blk + 1];
            let e0 = &weff[i0];
            let e1 = &weff[i1];
            for a in 0..N_ACT {
                v0 += f64::from(e0[a]) * a_prev[a];
                v1 += f64::from(e1[a]) * a_prev[a];
            }
            out[i0] = fast_tanh(v0);
            out[i1] = fast_tanh(v1);
        }
        out
    }

    /// Forward sensory prediction `s_hat = tanh(W_pred * z_hat + b_s)`.
    #[inline]
    fn predict_sensory(&self, z_hat: &[f64; N_LAT]) -> [f64; N_SENS] {
        let mut s_hat = [0.0; N_SENS];
        for i in 0..N_SENS {
            let mut acc = self.b_s[i];
            let row = &self.w_pred[i];
            for j in 0..N_LAT {
                acc += f64::from(row[j]) * z_hat[j];
            }
            s_hat[i] = fast_tanh(acc);
        }
        s_hat
    }

    #[inline(always)]
    fn predict_sensory_row(&self, z_hat: &[f64; N_LAT], i: usize) -> f64 {
        let mut acc = self.b_s[i];
        let row = &self.w_pred[i];
        for j in 0..N_LAT {
            acc += f64::from(row[j]) * z_hat[j];
        }
        fast_tanh(acc)
    }

    #[inline]
    fn predict_latent_batched(&self, z_prev: &[f64; N_LAT], a_prev: &[f64; N_ACT]) -> [f64; N_LAT] {
        let mut vs = [0.0; N_LAT];
        let tbl = rot_table();
        let bz = self.b_z();
        let weff = self.w_eff();
        for blk in 0..(N_LAT / 2) {
            let i0 = 2 * blk;
            let i1 = i0 + 1;
            let (c, s) = tbl[blk];
            let mut v0 = c * z_prev[i0] - s * z_prev[i1] + bz[i0];
            let mut v1 = s * z_prev[i0] + c * z_prev[i1] + bz[i1];
            let prev_blk = (blk + (N_LAT / 2) - 1) % (N_LAT / 2);
            v0 += 0.08 * z_prev[2 * prev_blk];
            v1 += 0.08 * z_prev[2 * prev_blk + 1];
            let e0 = &weff[i0];
            let e1 = &weff[i1];
            v0 += (f64::from(e0[0]) * a_prev[0] + f64::from(e0[1]) * a_prev[1])
                + (f64::from(e0[2]) * a_prev[2] + f64::from(e0[3]) * a_prev[3]);
            v1 += (f64::from(e1[0]) * a_prev[0] + f64::from(e1[1]) * a_prev[1])
                + (f64::from(e1[2]) * a_prev[2] + f64::from(e1[3]) * a_prev[3]);
            vs[i0] = v0;
            vs[i1] = v1;
        }
        fast_tanh_batch6_scalar_x4(&vs)
    }

    #[inline]
    fn predict_sensory_batched(&self, z_hat: &[f64; N_LAT]) -> [f64; N_SENS] {
        let mut accs = [0.0; N_SENS];
        for i in 0..N_SENS {
            let row = &self.w_pred[i];
            let mut s0 = f64::from(row[0]) * z_hat[0];
            let mut s1 = f64::from(row[1]) * z_hat[1];
            let mut s2 = f64::from(row[2]) * z_hat[2];
            let mut s3 = f64::from(row[3]) * z_hat[3];
            for blk in 1..(N_LAT / 4) {
                let k = blk * 4;
                s0 += f64::from(row[k]) * z_hat[k];
                s1 += f64::from(row[k + 1]) * z_hat[k + 1];
                s2 += f64::from(row[k + 2]) * z_hat[k + 2];
                s3 += f64::from(row[k + 3]) * z_hat[k + 3];
            }
            accs[i] = self.b_s[i] + ((s0 + s1) + (s2 + s3));
        }
        fast_tanh_batch4_scalar_x4(&accs)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fast_tanh_x4(x: F64x4) -> F64x4 {
        let three = F64x4::splat(3.0);
        let neg_three = F64x4::splat(-3.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let c27 = F64x4::splat(27.0);
        let c9 = F64x4::splat(9.0);
        let x2 = x.vmul(x);
        let num = x.vmul(c27.vadd(x2));
        let den = c27.vadd(c9.vmul(x2));
        let body = num.vdiv(den);
        let le_m3 = x.vle(neg_three);
        let ge3 = x.vge(three);
        let inner = F64x4::vselect(le_m3, neg_one, body);
        F64x4::vselect(ge3, one, inner)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fast_tanh_batch4_x4(xs: [F64x4; 4]) -> [F64x4; 4] {
        let zero = F64x4::splat(0.0);
        let three = F64x4::splat(3.0);
        let neg_three = F64x4::splat(-3.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let c27 = F64x4::splat(27.0);
        let c9 = F64x4::splat(9.0);
        let s0 = F64x4::vselect(xs[0].vgt(neg_three).vand(xs[0].vlt(three)), xs[0], zero);
        let s1 = F64x4::vselect(xs[1].vgt(neg_three).vand(xs[1].vlt(three)), xs[1], zero);
        let s2 = F64x4::vselect(xs[2].vgt(neg_three).vand(xs[2].vlt(three)), xs[2], zero);
        let s3 = F64x4::vselect(xs[3].vgt(neg_three).vand(xs[3].vlt(three)), xs[3], zero);
        let (q0, q1, q2, q3) = (s0.vmul(s0), s1.vmul(s1), s2.vmul(s2), s3.vmul(s3));
        let d0 = c27.vadd(c9.vmul(q0));
        let d1 = c27.vadd(c9.vmul(q1));
        let d2 = c27.vadd(c9.vmul(q2));
        let d3 = c27.vadd(c9.vmul(q3));
        let p01 = d0.vmul(d1);
        let p23 = d2.vmul(d3);
        let inv_p = one.vdiv(p01.vmul(p23));
        let i01 = p23.vmul(inv_p);
        let i23 = p01.vmul(inv_p);
        let inv = [d1.vmul(i01), d0.vmul(i01), d3.vmul(i23), d2.vmul(i23)];
        let s_arr = [s0, s1, s2, s3];
        let q_arr = [q0, q1, q2, q3];
        std::array::from_fn(|k| {
            let num_k = s_arr[k].vmul(c27.vadd(q_arr[k]));
            let body = num_k.vmul(inv[k]);
            let inner = F64x4::vselect(xs[k].vle(neg_three), neg_one, body);
            F64x4::vselect(xs[k].vge(three), one, inner)
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fast_tanh_batch3_x4(x0: F64x4, x1: F64x4, x2: F64x4) -> [F64x4; 3] {
        let zero = F64x4::splat(0.0);
        let three = F64x4::splat(3.0);
        let neg_three = F64x4::splat(-3.0);
        let one = F64x4::splat(1.0);
        let neg_one = F64x4::splat(-1.0);
        let c27 = F64x4::splat(27.0);
        let c9 = F64x4::splat(9.0);
        let s0 = F64x4::vselect(x0.vgt(neg_three).vand(x0.vlt(three)), x0, zero);
        let s1 = F64x4::vselect(x1.vgt(neg_three).vand(x1.vlt(three)), x1, zero);
        let s2 = F64x4::vselect(x2.vgt(neg_three).vand(x2.vlt(three)), x2, zero);
        let (q0, q1, q2) = (s0.vmul(s0), s1.vmul(s1), s2.vmul(s2));
        let d0 = c27.vadd(c9.vmul(q0));
        let d1 = c27.vadd(c9.vmul(q1));
        let d2 = c27.vadd(c9.vmul(q2));
        let p01 = d0.vmul(d1);
        let inv_p = one.vdiv(p01.vmul(d2));
        let i01 = d2.vmul(inv_p);
        let inv2 = p01.vmul(inv_p);
        let inv0 = d1.vmul(i01);
        let inv1 = d0.vmul(i01);
        let finish = |x: F64x4, s: F64x4, q: F64x4, inv: F64x4| {
            let num = s.vmul(c27.vadd(q));
            let body = num.vmul(inv);
            let inner = F64x4::vselect(x.vle(neg_three), neg_one, body);
            F64x4::vselect(x.vge(three), one, inner)
        };
        [
            finish(x0, s0, q0, inv0),
            finish(x1, s1, q1, inv1),
            finish(x2, s2, q2, inv2),
        ]
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn fast_tanh_batch6_x4(xs: [F64x4; 6]) -> [F64x4; 6] {
        let [y0, y1, y2] = Self::fast_tanh_batch3_x4(xs[0], xs[1], xs[2]);
        let [y3, y4, y5] = Self::fast_tanh_batch3_x4(xs[3], xs[4], xs[5]);
        [y0, y1, y2, y3, y4, y5]
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn clamp_x4(v: F64x4, lo: F64x4, hi: F64x4) -> F64x4 {
        F64x4(_mm256_max_pd(lo.0, _mm256_min_pd(hi.0, v.0)))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn reduce4_x4(a0: F64x4, a1: F64x4, a2: F64x4, a3: F64x4) -> F64x4 {
        let h01 = _mm256_add_pd(_mm256_unpacklo_pd(a0.0, a1.0), _mm256_unpackhi_pd(a0.0, a1.0));
        let h23 = _mm256_add_pd(_mm256_unpacklo_pd(a2.0, a3.0), _mm256_unpackhi_pd(a2.0, a3.0));
        let lo = _mm256_permute2f128_pd::<0x20>(h01, h23);
        let hi = _mm256_permute2f128_pd::<0x31>(h01, h23);
        F64x4(_mm256_add_pd(lo, hi))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn hsum_left_to_right_add_x4(acc: f64, v: F64x4) -> f64 {
        let lo = _mm256_castpd256_pd128(v.0);
        let hi = _mm256_extractf128_pd::<1>(v.0);
        let x0 = _mm_cvtsd_f64(lo);
        let x1 = _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
        let x2 = _mm_cvtsd_f64(hi);
        let x3 = _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi));
        (((acc + x0) + x1) + x2) + x3
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn predict_latent_avx2(
        &mut self,
        a_prev: &[f64; N_ACT],
        r4: &[([f64; 4], [f64; 4]); N_LAT / 4],
    ) {
        let a_vec = F64x4(_mm256_loadu_pd(a_prev.as_ptr()));
        let c08 = F64x4::splat(0.08);
        let zp = self.z.as_ptr();
        let z_arr = [
            F64x4(_mm256_loadu_pd(zp)),
            F64x4(_mm256_loadu_pd(zp.add(4))),
            F64x4(_mm256_loadu_pd(zp.add(8))),
            F64x4(_mm256_loadu_pd(zp.add(12))),
            F64x4(_mm256_loadu_pd(zp.add(16))),
            F64x4(_mm256_loadu_pd(zp.add(20))),
        ];
        let op = self.z_hat.as_mut_ptr();
        let use_sparse = self.custom_latent.is_none() && a_vec.vnonfin_sign().movemask() == 0;
        let (tvs0, tvs1) = if use_sparse {
            let zero = F64x4::splat(0.0);
            let a_0011 = F64x4(_mm256_permute4x64_pd::<0x50>(a_vec.0));
            let a_2233 = F64x4(_mm256_permute4x64_pd::<0xFA>(a_vec.0));
            let w_pair01 = F64x4::new(0.25_f32 as f64, 0.0, 0.25_f32 as f64, 0.0);
            let w_pair45 = F64x4::new(
                1.15_f32 as f64,
                -0.85_f32 as f64,
                1.15_f32 as f64,
                -0.85_f32 as f64,
            );
            let pair_base = |pair: usize| -> F64x4 {
                let z = z_arr[pair];
                let z_swap = F64x4(_mm256_permute_pd(z.0, 0b0101));
                let cos_v = F64x4(_mm256_loadu_pd(r4[pair].0.as_ptr()));
                let sin_v = F64x4(_mm256_loadu_pd(r4[pair].1.as_ptr()));
                let prev_z = if pair == 0 {
                    F64x4(_mm256_permute2f128_pd(z_arr[(N_LAT / 4) - 1].0, z.0, 0x21))
                } else {
                    F64x4(_mm256_permute2f128_pd(z_arr[pair - 1].0, z.0, 0x21))
                };
                // Keep `.vadd(zero)` at `b_z` position so `-0.0` cancels to `+0.0`
                // identically to dense `DEFAULT_B_Z`, preserving 0-ULP IEEE-754 identity.
                cos_v
                    .vmul(z)
                    .vadd(sin_v.vmul(z_swap))
                    .vadd(zero)
                    .vadd(c08.vmul(prev_z))
            };
            let p0 = pair_base(0).vadd(w_pair01.vmul(a_0011));
            let p1 = pair_base(1).vadd(w_pair01.vmul(a_2233));
            let p2 = pair_base(2);
            let p3 = pair_base(3);
            let p4 = pair_base(4).vadd(w_pair45.vmul(a_0011));
            let p5 = pair_base(5).vadd(w_pair45.vmul(a_2233));
            (
                Self::fast_tanh_batch3_x4(p0, p1, p2),
                Self::fast_tanh_batch3_x4(p3, p4, p5),
            )
        } else {
            let weff = self.w_eff();
            let bzp = self.b_z().as_ptr();
            let pair_val = |pair: usize| -> F64x4 {
                let i0 = 4 * pair;
                let z = z_arr[pair];
                let z_swap = F64x4(_mm256_permute_pd(z.0, 0b0101));
                let cos_v = F64x4(_mm256_loadu_pd(r4[pair].0.as_ptr()));
                let sin_v = F64x4(_mm256_loadu_pd(r4[pair].1.as_ptr()));
                let bz_v = F64x4(_mm256_loadu_pd(bzp.add(i0)));
                let prev_z = if pair == 0 {
                    F64x4(_mm256_permute2f128_pd(z_arr[(N_LAT / 4) - 1].0, z.0, 0x21))
                } else {
                    F64x4(_mm256_permute2f128_pd(z_arr[pair - 1].0, z.0, 0x21))
                };
                let e0 = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(weff[i0].as_ptr()))).vmul(a_vec);
                let e1 = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(weff[i0 + 1].as_ptr()))).vmul(a_vec);
                let e2 = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(weff[i0 + 2].as_ptr()))).vmul(a_vec);
                let e3 = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(weff[i0 + 3].as_ptr()))).vmul(a_vec);
                let eff_v = Self::reduce4_x4(e0, e1, e2, e3);
                cos_v
                    .vmul(z)
                    .vadd(sin_v.vmul(z_swap))
                    .vadd(bz_v)
                    .vadd(c08.vmul(prev_z))
                    .vadd(eff_v)
            };
            (
                Self::fast_tanh_batch3_x4(pair_val(0), pair_val(1), pair_val(2)),
                Self::fast_tanh_batch3_x4(pair_val(3), pair_val(4), pair_val(5)),
            )
        };
        _mm256_storeu_pd(op, tvs0[0].0);
        _mm256_storeu_pd(op.add(4), tvs0[1].0);
        _mm256_storeu_pd(op.add(8), tvs0[2].0);
        _mm256_storeu_pd(op.add(12), tvs1[0].0);
        _mm256_storeu_pd(op.add(16), tvs1[1].0);
        _mm256_storeu_pd(op.add(20), tvs1[2].0);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn predict_sensory_avx2(&self, z_hat: &[f64; N_LAT]) -> [F64x4; 4] {
        let bs = self.b_s.as_ptr();
        let wp = &self.w_pred;
        let zp = z_hat.as_ptr();
        let z_vecs = [
            F64x4(_mm256_loadu_pd(zp)),
            F64x4(_mm256_loadu_pd(zp.add(4))),
            F64x4(_mm256_loadu_pd(zp.add(8))),
            F64x4(_mm256_loadu_pd(zp.add(12))),
            F64x4(_mm256_loadu_pd(zp.add(16))),
            F64x4(_mm256_loadu_pd(zp.add(20))),
        ];
        let row_vec = |r: usize| -> F64x4 {
            let rp = wp[r].as_ptr();
            let mut acc = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(rp))).vmul(z_vecs[0]);
            acc = acc.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(4)))).vmul(z_vecs[1]));
            acc = acc.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(8)))).vmul(z_vecs[2]));
            acc = acc.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(12)))).vmul(z_vecs[3]));
            acc = acc.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(16)))).vmul(z_vecs[4]));
            acc.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(rp.add(20)))).vmul(z_vecs[5]))
        };
        let block_acc = |rb: usize| -> F64x4 {
            let r0 = rb * 4;
            let a0 = row_vec(r0);
            let a1 = row_vec(r0 + 1);
            let h01 = _mm256_add_pd(
                _mm256_unpacklo_pd(a0.0, a1.0),
                _mm256_unpackhi_pd(a0.0, a1.0),
            );
            let a2 = row_vec(r0 + 2);
            let a3 = row_vec(r0 + 3);
            let h23 = _mm256_add_pd(
                _mm256_unpacklo_pd(a2.0, a3.0),
                _mm256_unpackhi_pd(a2.0, a3.0),
            );
            let lo = _mm256_permute2f128_pd::<0x20>(h01, h23);
            let hi = _mm256_permute2f128_pd::<0x31>(h01, h23);
            let s4 = F64x4(_mm256_add_pd(lo, hi));
            F64x4(_mm256_loadu_pd(bs.add(r0))).vadd(s4)
        };
        let accs = [block_acc(0), block_acc(1), block_acc(2), block_acc(3)];
        Self::fast_tanh_batch4_x4(accs)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn update_w_pred_avx2(&mut self, eff_pred_eta: f64) -> f64 {
        let mut steps = [0.0f64; N_SENS];
        {
            let bs_lo = F64x4::splat(-2.5);
            let bs_hi = F64x4::splat(2.5);
            let c035 = F64x4::splat(0.35);
            let eta_v = F64x4::splat(eff_pred_eta);
            for blk4 in (0..N_SENS).step_by(4) {
                let eps_v = F64x4(_mm256_loadu_pd(self.eps.as_ptr().add(blk4)));
                let step_v4 = eta_v.vmul(eps_v);
                _mm256_storeu_pd(steps.as_mut_ptr().add(blk4), step_v4.0);
                let bs_old = F64x4(_mm256_loadu_pd(self.b_s.as_ptr().add(blk4)));
                let bs_next = Self::clamp_x4(bs_old.vadd(c035.vmul(step_v4)), bs_lo, bs_hi);
                _mm256_storeu_pd(self.b_s.as_mut_ptr().add(blk4), bs_next.0);
            }
        }
        let lo = F64x4::splat(-3.5);
        let hi = F64x4::splat(3.5);
        let zp = self.z_hat.as_ptr();
        let z0 = F64x4(_mm256_loadu_pd(zp));
        let z1 = F64x4(_mm256_loadu_pd(zp.add(4)));
        let z2 = F64x4(_mm256_loadu_pd(zp.add(8)));
        let z3 = F64x4(_mm256_loadu_pd(zp.add(12)));
        let z4 = F64x4(_mm256_loadu_pd(zp.add(16)));
        let z5 = F64x4(_mm256_loadu_pd(zp.add(20)));
        let mut dw_sq_e = F64x4::splat(0.0);
        let mut dw_sq_o = F64x4::splat(0.0);
        for i in 0..N_SENS {
            let step_v = F64x4(_mm256_broadcast_sd(&*steps.as_ptr().add(i)));
            let row = self.w_pred[i].as_mut_ptr();
            macro_rules! upd_pred_blk {
                ($off:expr, $zv:expr, $acc:expr) => {{
                    let dw = step_v.vmul($zv);
                    $acc = $acc.vadd(dw.vmul(dw));
                    let w_old = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(row.add($off))));
                    let c_lo = Self::clamp_x4(w_old.vadd(dw), lo, hi);
                    _mm_storeu_ps(row.add($off), _mm256_cvtpd_ps(c_lo.0));
                }};
            }
            upd_pred_blk!(0, z0, dw_sq_e);
            upd_pred_blk!(4, z1, dw_sq_o);
            upd_pred_blk!(8, z2, dw_sq_e);
            upd_pred_blk!(12, z3, dw_sq_o);
            upd_pred_blk!(16, z4, dw_sq_e);
            upd_pred_blk!(20, z5, dw_sq_o);
        }
        let mut d = [0.0f64; 4];
        _mm256_storeu_pd(d.as_mut_ptr(), dw_sq_e.vadd(dw_sq_o).0);
        (d[0] + d[1]) + (d[2] + d[3])
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn imagine_rollout_scored_4cand_avx2(
        &self,
        out: &mut core::mem::MaybeUninit<[f64; 4]>,
        cands: &[[f64; N_ACT]; 4],
        k_steps: usize,
        tbl: &[(f64, f64); N_LAT / 2],
    ) {
        let c08 = F64x4::splat(0.08);
        let mut z_sim = [F64x4::splat(0.0); N_LAT];
        for j in 0..N_LAT {
            z_sim[j] = F64x4::splat(self.z[j]);
        }
        let a_vec: [F64x4; N_ACT] = std::array::from_fn(|a| {
            F64x4::new(cands[0][a], cands[1][a], cands[2][a], cands[3][a])
        });
        let wv0 = F64x4::splat(self.w_val[0]);
        let wv1 = F64x4::splat(self.w_val[1]);
        let wv2 = F64x4::splat(self.w_val[2]);
        let bz = self.b_z();
        let weff = self.w_eff();
        let mut val = F64x4::splat(0.0);
        for step in 0..k_steps {
            let disc = F64x4::splat(ROLLOUT_DISCOUNT[step]);
            let mut z_next = [F64x4::splat(0.0); N_LAT];
            for blk in 0..(N_LAT / 2) {
                let i0 = 2 * blk;
                let i1 = i0 + 1;
                let (c, s) = tbl[blk];
                let cv = F64x4::splat(c);
                let sv = F64x4::splat(s);
                let prev_blk = (blk + (N_LAT / 2) - 1) % (N_LAT / 2);
                let mut v0 = cv
                    .vmul(z_sim[i0])
                    .vsub(sv.vmul(z_sim[i1]))
                    .vadd(F64x4::splat(bz[i0]));
                let mut v1 = sv
                    .vmul(z_sim[i0])
                    .vadd(cv.vmul(z_sim[i1]))
                    .vadd(F64x4::splat(bz[i1]));
                v0 = v0.vadd(c08.vmul(z_sim[2 * prev_blk]));
                v1 = v1.vadd(c08.vmul(z_sim[2 * prev_blk + 1]));
                let e0 = &weff[i0];
                let e1 = &weff[i1];
                for a in 0..N_ACT {
                    v0 = v0.vadd(F64x4::splat(f64::from(e0[a])).vmul(a_vec[a]));
                    v1 = v1.vadd(F64x4::splat(f64::from(e1[a])).vmul(a_vec[a]));
                }
                z_next[i0] = Self::fast_tanh_x4(v0);
                z_next[i1] = Self::fast_tanh_x4(v1);
            }
            z_sim = z_next;

            let mut acc14 = F64x4::splat(self.b_s[14]);
            let mut acc0 = F64x4::splat(self.b_s[0]);
            let mut acc12 = F64x4::splat(self.b_s[12]);
            let mut acc15 = F64x4::splat(self.b_s[15]);
            let r14 = &self.w_pred[14];
            let r0 = &self.w_pred[0];
            let r12 = &self.w_pred[12];
            let r15 = &self.w_pred[15];
            for j in 0..N_LAT {
                let zj = z_sim[j];
                acc14 = acc14.vadd(F64x4::splat(f64::from(r14[j])).vmul(zj));
                acc0 = acc0.vadd(F64x4::splat(f64::from(r0[j])).vmul(zj));
                acc12 = acc12.vadd(F64x4::splat(f64::from(r12[j])).vmul(zj));
                acc15 = acc15.vadd(F64x4::splat(f64::from(r15[j])).vmul(zj));
            }
            let s14 = Self::fast_tanh_x4(acc14);
            let s0 = Self::fast_tanh_x4(acc0);
            let s12 = Self::fast_tanh_x4(acc12);
            let s15 = Self::fast_tanh_x4(acc15);
            let v = s14
                .vadd(wv0.vmul(s0))
                .vadd(wv1.vmul(s12))
                .vadd(wv2.vmul(s15));
            val = val.vadd(disc.vmul(v));
        }
        out.write(val.to_array());
        crate::simd4::vzeroupper_after_ptr_win64(out.as_ptr());
    }

    #[inline]
    fn encode_error_batched(eps: &[f64; N_SENS]) -> [f64; N_LAT] {
        let mut args = [0.0; N_LAT];
        for j in 0..N_LAT {
            let primary = eps[j % N_SENS];
            let secondary = eps[(j * 5 + 3) % N_SENS];
            let c035 = if j % 2 == 0 { 0.35 } else { -0.35 };
            args[j] = 0.95 * primary + c035 * secondary;
        }
        fast_tanh_batch6_scalar_x4(&args)
    }

    /// Step the 24-latent predictive forebrain strictly from `&LocalSensoryInput` and efference copy.
    /// - `eta`: local delta-rule learning rate (`0.0` disables synaptic plasticity).
    /// - `neuromod_gain`: neuromodulatory gating (`0.0` cuts DA/NE modulation, halting plasticity).
    /// - `plan_horizon`: open-loop internal imagination rollout steps in `0..=3` (zero world queries!).
    pub fn observe_full(
        &mut self,
        s_in: &LocalSensoryInput,
        previous_action: [f64; N_ACT],
        eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
    ) {
        self.observe_full_mode(
            s_in,
            previous_action,
            eta,
            neuromod_gain,
            plan_horizon,
            dt,
            crate::SimdMode::Auto,
        );
    }

    /// Runtime SIMD-dispatched variant of [`Self::observe_full`].
    #[allow(clippy::too_many_arguments)]
    pub fn observe_full_mode(
        &mut self,
        s_in: &LocalSensoryInput,
        previous_action: [f64; N_ACT],
        eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
        simd_mode: crate::SimdMode,
    ) {
        self.observe_full_split_eta_mode(
            s_in,
            previous_action,
            eta,
            eta,
            neuromod_gain,
            plan_horizon,
            dt,
            simd_mode,
        );
    }

    /// Diagnostic/ablation variant of [`observe_full`] that separates forward sensory predictor
    /// plasticity (`pred_eta` on `w_pred`, `b_s`) from 3-factor motor policy/reflex plasticity
    /// (`policy_eta` on `w_act`, `w_reflex`). When `pred_eta == policy_eta == eta`, matches
    /// [`observe_full`] bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_full_split_eta(
        &mut self,
        s_in: &LocalSensoryInput,
        previous_action: [f64; N_ACT],
        pred_eta: f64,
        policy_eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
    ) {
        self.observe_full_split_eta_mode(
            s_in,
            previous_action,
            pred_eta,
            policy_eta,
            neuromod_gain,
            plan_horizon,
            dt,
            crate::SimdMode::Auto,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn refine_action_plan_horizon_cold(
        &self,
        chosen: &mut [f64; N_ACT],
        plan_horizon: u8,
        rot_tbl: &[(f64, f64); N_LAT / 2],
    ) -> bool {
        let c0 = *chosen;
        let candidates = [
            c0,
            [c0[0].max(0.5), (c0[1] + 0.35).clamp(-1.0, 1.0), c0[2], c0[3]],
            [c0[0].max(0.5), (c0[1] - 0.35).clamp(-1.0, 1.0), c0[2], c0[3]],
            [-0.5, c0[1], c0[2], c0[3]],
        ];
        let (best_act, best_val, val_0) =
            self.imagine_rollout_scored_mode_tbl(&candidates, plan_horizon, true, rot_tbl);
        if best_val > val_0 + 0.03 {
            for a in 0..N_ACT {
                chosen[a] = 0.5 * c0[a] + 0.5 * best_act[a];
            }
            true
        } else {
            false
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments, improper_ctypes_definitions)]
    unsafe extern "sysv64-unwind" fn observe_full_split_eta_avx2(
        &mut self,
        s_in: &LocalSensoryInput,
        s_t: &[f64; N_SENS],
        previous_action: &[f64; N_ACT],
        pred_eta: f64,
        policy_eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
        rot_tbl: &[(f64, f64); N_LAT / 2],
        rot_tbl_x4: &[([f64; 4], [f64; 4]); N_LAT / 4],
    ) {
        #[inline(always)]
        unsafe fn avx_sqrt_nonneg(x: f64) -> f64 {
            if x >= 0.0 {
                _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
            } else {
                libm::sqrt(x)
            }
        }

        // 1. Prior latent prediction & sensory prediction (written straight to `self.z_hat`).
        self.predict_latent_avx2(previous_action, rot_tbl_x4);
        let s_hat_v = self.predict_sensory_avx2(&self.z_hat);

        // 2. Prediction error `eps_t = s_t - s_hat_t` (SIMD sub + direct stores into self, zero stack copy).
        let mut err_sq = 0.0;
        let mut ep_arr = [F64x4::splat(0.0); 4];
        let st_ptr = s_t.as_ptr();
        let s_last_ptr = self.s_last.as_mut_ptr();
        let s_hat_ptr = self.s_hat.as_mut_ptr();
        let s_eps_ptr = self.eps.as_mut_ptr();
        for blk in 0..4usize {
            let i0 = blk * 4;
            let st4 = F64x4(_mm256_loadu_pd(st_ptr.add(i0)));
            let sh4 = s_hat_v[blk];
            let ep4 = st4.vsub(sh4);
            ep_arr[blk] = ep4;
            err_sq = Self::hsum_left_to_right_add_x4(err_sq, ep4.vmul(ep4));
            _mm256_storeu_pd(s_last_ptr.add(i0), st4.0);
            _mm256_storeu_pd(s_hat_ptr.add(i0), sh4.0);
            _mm256_storeu_pd(s_eps_ptr.add(i0), ep4.0);
        }
        let eps_norm = avx_sqrt_nonneg(err_sq / N_SENS as f64);

        // 3. Posterior latent update `z_t = (1 - gamma_z) * z_hat + gamma_z * tanh(W_enc * eps_t)`.
        let gz = self.gamma_z;
        let one_minus_gz = F64x4::splat(1.0 - gz);
        let gz_v = F64x4::splat(gz);
        let c095 = F64x4::splat(0.95);
        let c035_pm = F64x4::new(0.35, -0.35, 0.35, -0.35);
        let z_lo = F64x4::splat(-1.0);
        let z_hi = F64x4::splat(1.0);
        macro_rules! build_s_pat {
            ($a:expr, $b:expr, $c:expr) => {{
                // Returns [a[3], b[0], c[1], a[2]] bit-identically without scalar reloads.
                let a_hi = _mm256_extractf128_pd::<1>($a.0);
                let b_lo = _mm256_castpd256_pd128($b.0);
                let c_lo = _mm256_castpd256_pd128($c.0);
                let lo = _mm_shuffle_pd::<0b01>(a_hi, b_lo);
                let hi = _mm_shuffle_pd::<0b01>(c_lo, a_hi);
                F64x4(_mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(lo), hi))
            }};
        }
        let sz_ptr = self.z.as_mut_ptr();
        let zh_ptr = self.z_hat.as_ptr();
        let sp0 = build_s_pat!(ep_arr[0], ep_arr[2], ep_arr[3]);
        let sp1 = build_s_pat!(ep_arr[1], ep_arr[3], ep_arr[0]);
        let sp2 = build_s_pat!(ep_arr[2], ep_arr[0], ep_arr[1]);
        let sp3 = build_s_pat!(ep_arr[3], ep_arr[1], ep_arr[2]);
        let a0 = c095.vmul(ep_arr[0]).vadd(c035_pm.vmul(sp0));
        let a1 = c095.vmul(ep_arr[1]).vadd(c035_pm.vmul(sp1));
        let a2 = c095.vmul(ep_arr[2]).vadd(c035_pm.vmul(sp2));
        let [e0, e1, e2] = Self::fast_tanh_batch3_x4(a0, a1, a2);
        macro_rules! store_z_blk {
            ($off:expr, $enc:expr) => {{
                let zh4 = F64x4(_mm256_loadu_pd(zh_ptr.add($off)));
                let z_next =
                    Self::clamp_x4(one_minus_gz.vmul(zh4).vadd(gz_v.vmul($enc)), z_lo, z_hi);
                _mm256_storeu_pd(sz_ptr.add($off), z_next.0);
            }};
        }
        store_z_blk!(0, e0);
        store_z_blk!(4, e1);
        store_z_blk!(8, e2);
        let a3 = c095.vmul(ep_arr[3]).vadd(c035_pm.vmul(sp3));
        let [e3, e4, e5] = Self::fast_tanh_batch3_x4(a3, a0, a1);
        store_z_blk!(12, e3);
        store_z_blk!(16, e4);
        store_z_blk!(20, e5);

        // 4. 3-Factor Neuromodulation.
        let r_intero = s_in.reserves.clamp(0.0, 1.0) - s_in.damage.clamp(0.0, 1.0);
        let delta_r = r_intero - self.prev_intero;
        self.prev_intero = r_intero;
        let m_da = self.w_da * delta_r;
        let m_ne = self.w_ne * eps_norm;
        self.last_mod_da = m_da * neuromod_gain;
        self.last_mod_ne = m_ne * neuromod_gain;

        // 5. Local delta-rule forward model learning + 3-factor policy update (fused with action readout).
        let mod_gate = (neuromod_gain.clamp(0.0, 2.0) * (m_ne.abs() + m_da.abs()).min(1.0)).clamp(0.0, 1.0);
        let eff_pred_eta = pred_eta.clamp(0.0, 0.25) * mod_gate;
        let eff_pol_gate = policy_eta.clamp(0.0, 0.25) * mod_gate;
        let dw_sq = if eff_pred_eta > 0.0 {
            self.update_w_pred_avx2(eff_pred_eta)
        } else {
            0.0
        };
        self.last_weight_delta_norm = avx_sqrt_nonneg(dw_sq);

        // 6. Action selection.
        let lr_light = (s_t[6] + s_t[8]) - (s_t[5] + s_t[7]);
        let lr_sound = s_t[10] - s_t[9];
        self.optomotor_int = (0.85 * self.optomotor_int + 0.15 * lr_light).clamp(-0.9, 0.9);
        let u_aff: [f64; N_AFF] = [
            1.0,
            1.0 - s_in.reserves.clamp(0.0, 1.0),
            lr_light,
            self.optomotor_int,
            lr_sound,
            fast_tanh(2.5 * s_in.chemicals[2]),
            s_t[15],
            s_t[13],
        ];
        let mut chosen_v = {
            let zp = self.z.as_ptr();
            let z0 = F64x4(_mm256_loadu_pd(zp));
            let z1 = F64x4(_mm256_loadu_pd(zp.add(4)));
            let z2 = F64x4(_mm256_loadu_pd(zp.add(8)));
            let z3 = F64x4(_mm256_loadu_pd(zp.add(12)));
            let z4 = F64x4(_mm256_loadu_pd(zp.add(16)));
            let z5 = F64x4(_mm256_loadu_pd(zp.add(20)));
            let m_policy = m_da * neuromod_gain.clamp(0.0, 2.0);
            let mut row_sums = [F64x4::splat(0.0); N_ACT];
            if eff_pol_gate > 0.0 && m_policy != 0.0 {
                let eta_c = policy_eta.clamp(0.0, 0.25);
                {
                    let decay_act = 1.0 - (0.002 * m_policy.abs() * eta_c).min(0.004);
                    let c_act = F64x4::splat(0.04 * eta_c * m_policy);
                    let d_act = F64x4::splat(decay_act);
                    let dw_lo_a = F64x4::splat(-0.02);
                    let dw_hi_a = F64x4::splat(0.02);
                    let w_lo_a = F64x4::splat(-2.0);
                    let w_hi_a = F64x4::splat(2.0);
                    for a in 0..N_ACT {
                        let wa = self.w_act[a].as_mut_ptr();
                        let ea = self.elig_act[a].as_ptr();
                        macro_rules! pol_act_blk {
                            ($off:expr, $zv:expr) => {{
                                let el = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(ea.add($off))));
                                let dw = Self::clamp_x4(c_act.vmul(el), dw_lo_a, dw_hi_a);
                                let w_old = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa.add($off))));
                                let w_next = Self::clamp_x4(w_old.vmul(d_act).vadd(dw), w_lo_a, w_hi_a);
                                let w_f32 = _mm256_cvtpd_ps(w_next.0);
                                _mm_storeu_ps(wa.add($off), w_f32);
                                F64x4(_mm256_cvtps_pd(w_f32)).vmul($zv)
                            }};
                        }
                        let mut sum = pol_act_blk!(0, z0);
                        sum = sum.vadd(pol_act_blk!(4, z1));
                        sum = sum.vadd(pol_act_blk!(8, z2));
                        sum = sum.vadd(pol_act_blk!(12, z3));
                        sum = sum.vadd(pol_act_blk!(16, z4));
                        sum = sum.vadd(pol_act_blk!(20, z5));
                        row_sums[a] = sum;
                    }
                }
                {
                    let up = u_aff.as_ptr();
                    let u0 = F64x4(_mm256_loadu_pd(up));
                    let u1 = F64x4(_mm256_loadu_pd(up.add(4)));
                    let decay_ref = 1.0 - (0.001 * m_policy.abs() * eta_c).min(0.002);
                    let c_ref = F64x4::splat(0.10 * eta_c * m_policy);
                    let d_ref = F64x4::splat(decay_ref);
                    let dw_lo_r = F64x4::splat(-0.03);
                    let dw_hi_r = F64x4::splat(0.03);
                    let w_lo_r = F64x4::splat(-2.5);
                    let w_hi_r = F64x4::splat(2.5);
                    for a in 0..N_ACT {
                        let wr = self.w_reflex[a].as_mut_ptr();
                        let er = self.elig_reflex[a].as_ptr();
                        macro_rules! pol_ref_blk {
                            ($off:expr, $uv:expr) => {{
                                let el = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(er.add($off))));
                                let dw = Self::clamp_x4(c_ref.vmul(el), dw_lo_r, dw_hi_r);
                                let w_old = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wr.add($off))));
                                let w_next = Self::clamp_x4(w_old.vmul(d_ref).vadd(dw), w_lo_r, w_hi_r);
                                let w_f32 = _mm256_cvtpd_ps(w_next.0);
                                _mm_storeu_ps(wr.add($off), w_f32);
                                F64x4(_mm256_cvtps_pd(w_f32)).vmul($uv)
                            }};
                        }
                        let ref0 = pol_ref_blk!(0, u0);
                        let ref1 = pol_ref_blk!(4, u1);
                        row_sums[a] = row_sums[a].vadd(ref0).vadd(ref1);
                    }
                }
            } else {
                let up = u_aff.as_ptr();
                let u0 = F64x4(_mm256_loadu_pd(up));
                let u1 = F64x4(_mm256_loadu_pd(up.add(4)));
                let row_act = |a: usize| -> F64x4 {
                    let wa = self.w_act[a].as_ptr();
                    let wr = self.w_reflex[a].as_ptr();
                    let mut sum = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa))).vmul(z0);
                    sum = sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa.add(4)))).vmul(z1));
                    sum = sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa.add(8)))).vmul(z2));
                    sum = sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa.add(12)))).vmul(z3));
                    sum = sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa.add(16)))).vmul(z4));
                    sum = sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wa.add(20)))).vmul(z5));
                    sum = sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wr))).vmul(u0));
                    sum.vadd(F64x4(_mm256_cvtps_pd(_mm_loadu_ps(wr.add(4)))).vmul(u1))
                };
                for a in 0..N_ACT {
                    row_sums[a] = row_act(a);
                }
            }
            let acc = Self::reduce4_x4(row_sums[0], row_sums[1], row_sums[2], row_sums[3]);
            Self::fast_tanh_x4(acc)
        };
        let mut chosen = chosen_v.to_array();

        if plan_horizon > 0 && eps_norm < 0.30
            && self.refine_action_plan_horizon_cold(&mut chosen, plan_horizon, rot_tbl)
        {
            chosen_v = F64x4(_mm256_loadu_pd(chosen.as_ptr()));
        }

        let ca_arr = [
            F64x4(_mm256_permute4x64_pd::<0x00>(chosen_v.0)),
            F64x4(_mm256_permute4x64_pd::<0x55>(chosen_v.0)),
            F64x4(_mm256_permute4x64_pd::<0xAA>(chosen_v.0)),
            F64x4(_mm256_permute4x64_pd::<0xFF>(chosen_v.0)),
        ];
        let d094 = F64x4::splat(0.94);
        let e_lo = F64x4::splat(-2.5);
        let e_hi = F64x4::splat(2.5);
        let zp = self.z.as_ptr();
        let z0 = F64x4(_mm256_loadu_pd(zp));
        let z1 = F64x4(_mm256_loadu_pd(zp.add(4)));
        let z2 = F64x4(_mm256_loadu_pd(zp.add(8)));
        let z3 = F64x4(_mm256_loadu_pd(zp.add(12)));
        let z4 = F64x4(_mm256_loadu_pd(zp.add(16)));
        let z5 = F64x4(_mm256_loadu_pd(zp.add(20)));
        let up = u_aff.as_ptr();
        let u0 = F64x4(_mm256_loadu_pd(up));
        let u1 = F64x4(_mm256_loadu_pd(up.add(4)));
        for (a, &ca) in ca_arr.iter().enumerate() {
            let ea = self.elig_act[a].as_mut_ptr();
            macro_rules! upd_elig_act {
                ($off:expr, $zv:expr) => {{
                    let el = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(ea.add($off))));
                    let e_next = Self::clamp_x4(d094.vmul(el).vadd(ca.vmul($zv)), e_lo, e_hi);
                    _mm_storeu_ps(ea.add($off), _mm256_cvtpd_ps(e_next.0));
                }};
            }
            upd_elig_act!(0, z0);
            upd_elig_act!(4, z1);
            upd_elig_act!(8, z2);
            upd_elig_act!(12, z3);
            upd_elig_act!(16, z4);
            upd_elig_act!(20, z5);

            let er = self.elig_reflex[a].as_mut_ptr();
            let el_r0 = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(er)));
            let en_r0 = Self::clamp_x4(d094.vmul(el_r0).vadd(ca.vmul(u0)), e_lo, e_hi);
            _mm_storeu_ps(er, _mm256_cvtpd_ps(en_r0.0));
            let el_r1 = F64x4(_mm256_cvtps_pd(_mm_loadu_ps(er.add(4))));
            let en_r1 = Self::clamp_x4(d094.vmul(el_r1).vadd(ca.vmul(u1)), e_lo, e_hi);
            _mm_storeu_ps(er.add(4), _mm256_cvtpd_ps(en_r1.0));
        }

        self.action_vec = chosen;
        let _ = dt;
        self.action = chosen[0];
        self.predicted = self.s_hat[0];
        self.error = self.eps[0];
        self.state = self.z[0];
        crate::simd4::vzeroupper_after_ptr_win64(self as *const Self);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn observe_full_mode_fast(
        &mut self,
        s_in: &LocalSensoryInput,
        previous_action: [f64; N_ACT],
        eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
        rot_tbl: &[(f64, f64); N_LAT / 2],
        rot_tbl_x4: &[([f64; 4], [f64; 4]); N_LAT / 4],
        avx2: bool,
    ) {
        self.observe_full_split_eta_mode_inner(
            s_in,
            previous_action,
            eta,
            eta,
            neuromod_gain,
            plan_horizon,
            dt,
            rot_tbl,
            rot_tbl_x4,
            avx2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_full_split_eta_mode(
        &mut self,
        s_in: &LocalSensoryInput,
        previous_action: [f64; N_ACT],
        pred_eta: f64,
        policy_eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
        simd_mode: crate::SimdMode,
    ) {
        let avx2 = use_avx2_brain(simd_mode);
        let rot_tbl = rot_table();
        let rot_tbl_x4 = rot_table_x4();
        self.observe_full_split_eta_mode_inner(
            s_in,
            previous_action,
            pred_eta,
            policy_eta,
            neuromod_gain,
            plan_horizon,
            dt,
            rot_tbl,
            rot_tbl_x4,
            avx2,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn observe_full_split_eta_mode_inner(
        &mut self,
        s_in: &LocalSensoryInput,
        previous_action: [f64; N_ACT],
        pred_eta: f64,
        policy_eta: f64,
        neuromod_gain: f64,
        plan_horizon: u8,
        dt: f64,
        rot_tbl: &[(f64, f64); N_LAT / 2],
        rot_tbl_x4: &[([f64; 4], [f64; 4]); N_LAT / 4],
        avx2: bool,
    ) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (rot_tbl, rot_tbl_x4);
        let s_t = encode_local_sensory(s_in);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: caller verified `avx2` via `use_avx2_brain`.
            unsafe {
                self.observe_full_split_eta_avx2(
                    s_in,
                    &s_t,
                    &previous_action,
                    pred_eta,
                    policy_eta,
                    neuromod_gain,
                    plan_horizon,
                    dt,
                    rot_tbl,
                    rot_tbl_x4,
                );
            }
            return;
        }
        let _ = avx2;

        // 1. Prior latent prediction & sensory prediction.
        let z_hat = self.predict_latent_batched(&self.z, &previous_action);
        let s_hat = self.predict_sensory_batched(&z_hat);

        // 2. Prediction error `eps_t = s_t - s_hat_t`.
        let mut eps = [0.0; N_SENS];
        let mut err_sq = 0.0;
        for i in 0..N_SENS {
            eps[i] = s_t[i] - s_hat[i];
            err_sq += eps[i] * eps[i];
        }
        let eps_norm = libm::sqrt(err_sq / N_SENS as f64);

        // 3. Posterior latent update `z_t = (1 - gamma_z) * z_hat + gamma_z * tanh(W_enc * eps_t)`.
        let enc = Self::encode_error_batched(&eps);
        let gz = self.gamma_z;
        for j in 0..N_LAT {
            self.z[j] = ((1.0 - gz) * z_hat[j] + gz * enc[j]).clamp(-1.0, 1.0);
        }
        self.z_hat = z_hat;
        self.s_last = s_t;
        self.s_hat = s_hat;
        self.eps = eps;

        // 4. 3-Factor Neuromodulation `M(t) = w_DA * Delta R_intero + w_NE * ||eps_t||`.
        let r_intero = s_in.reserves.clamp(0.0, 1.0) - s_in.damage.clamp(0.0, 1.0);
        let delta_r = r_intero - self.prev_intero;
        self.prev_intero = r_intero;
        let m_da = self.w_da * delta_r;
        let m_ne = self.w_ne * eps_norm;
        self.last_mod_da = m_da * neuromod_gain;
        self.last_mod_ne = m_ne * neuromod_gain;

        // 5. Local delta-rule forward model learning + 3-factor policy update.
        let mod_gate = (neuromod_gain.clamp(0.0, 2.0) * (m_ne.abs() + m_da.abs()).min(1.0)).clamp(0.0, 1.0);
        let eff_pred_eta = pred_eta.clamp(0.0, 0.25) * mod_gate;
        let eff_pol_gate = policy_eta.clamp(0.0, 0.25) * mod_gate;
        debug_assert_eq!(N_LAT % 4, 0);
        let mut dw_sq_e = [0.0f64; 4];
        let mut dw_sq_o = [0.0f64; 4];
        let dw_sq = if eff_pred_eta > 0.0 {
            for i in 0..N_SENS {
                let ei = eps[i];
                let step_i = eff_pred_eta * ei;
                self.b_s[i] = (self.b_s[i] + 0.35 * step_i).clamp(-2.5, 2.5);
                let row = &mut self.w_pred[i];
                for blk in 0..(N_LAT / 4) {
                    let base = blk * 4;
                    if (blk & 1) == 0 {
                        for l in 0..4 {
                            let j = base + l;
                            let dw = step_i * z_hat[j];
                            dw_sq_e[l] += dw * dw;
                            row[j] = (f64::from(row[j]) + dw).clamp(-3.5, 3.5) as f32;
                        }
                    } else {
                        for l in 0..4 {
                            let j = base + l;
                            let dw = step_i * z_hat[j];
                            dw_sq_o[l] += dw * dw;
                            row[j] = (f64::from(row[j]) + dw).clamp(-3.5, 3.5) as f32;
                        }
                    }
                }
            }
            let d0 = dw_sq_e[0] + dw_sq_o[0];
            let d1 = dw_sq_e[1] + dw_sq_o[1];
            let d2 = dw_sq_e[2] + dw_sq_o[2];
            let d3 = dw_sq_e[3] + dw_sq_o[3];
            (d0 + d1) + (d2 + d3)
        } else {
            0.0
        };
        let m_policy = m_da * neuromod_gain.clamp(0.0, 2.0);
        if eff_pol_gate > 0.0 && m_policy != 0.0 {
            // 3-factor eligibility updates for latent motor policy `w_act` and local reflex matrix
            // `w_reflex`, gated strictly by zero-mean interoceptive dopamine `m_da`.
            // Homeostatic normalization scales strictly with `|m_policy|` so idle ticks with `m_da == 0`
            // never erode evolved heritable reflexes.
            let eta_c = policy_eta.clamp(0.0, 0.25);
            let decay_act = 1.0 - (0.002 * m_policy.abs() * eta_c).min(0.004);
            let decay_ref = 1.0 - (0.001 * m_policy.abs() * eta_c).min(0.002);
            for a in 0..N_ACT {
                for j in 0..N_LAT {
                    let dw = (0.04 * eta_c * m_policy * f64::from(self.elig_act[a][j]))
                        .clamp(-0.02, 0.02);
                    let w_next = f64::from(self.w_act[a][j]) * decay_act + dw;
                    self.w_act[a][j] = w_next.clamp(-2.0, 2.0) as f32;
                }
                for k in 0..N_AFF {
                    let dw = (0.10 * eta_c * m_policy * f64::from(self.elig_reflex[a][k]))
                        .clamp(-0.03, 0.03);
                    let w_next = f64::from(self.w_reflex[a][k]) * decay_ref + dw;
                    self.w_reflex[a][k] = w_next.clamp(-2.5, 2.5) as f32;
                }
            }
        }
        self.last_weight_delta_norm = libm::sqrt(dw_sq);

        // 6. Action selection: unified learned/evolved latent policy + evolvable local reflex matrix
        // (zero hardwired optomotor/phototaxis sign or amplitude!) + optional open-loop rollout.
        let lr_light = (s_t[6] + s_t[8]) - (s_t[5] + s_t[7]);
        let lr_sound = s_t[10] - s_t[9];
        // Strictly passive zero-sign temporal RC filter of retinal bilateral contrast.
        self.optomotor_int = (0.85 * self.optomotor_int + 0.15 * lr_light).clamp(-0.9, 0.9);
        let u_aff: [f64; N_AFF] = [
            1.0,
            1.0 - s_in.reserves.clamp(0.0, 1.0),
            lr_light,
            self.optomotor_int,
            lr_sound,
            fast_tanh(2.5 * s_in.chemicals[2]),
            s_t[15],
            s_t[13],
        ];
        let mut chosen = [0.0; N_ACT];
        for a in 0..N_ACT {
            let wa = &self.w_act[a];
            let mut s0 = f64::from(wa[0]) * self.z[0];
            let mut s1 = f64::from(wa[1]) * self.z[1];
            let mut s2 = f64::from(wa[2]) * self.z[2];
            let mut s3 = f64::from(wa[3]) * self.z[3];
            for blk in 1..(N_LAT / 4) {
                let k = blk * 4;
                s0 += f64::from(wa[k]) * self.z[k];
                s1 += f64::from(wa[k + 1]) * self.z[k + 1];
                s2 += f64::from(wa[k + 2]) * self.z[k + 2];
                s3 += f64::from(wa[k + 3]) * self.z[k + 3];
            }
            let wr = &self.w_reflex[a];
            for blk in 0..(N_AFF / 4) {
                let k = blk * 4;
                s0 += f64::from(wr[k]) * u_aff[k];
                s1 += f64::from(wr[k + 1]) * u_aff[k + 1];
                s2 += f64::from(wr[k + 2]) * u_aff[k + 2];
                s3 += f64::from(wr[k + 3]) * u_aff[k + 3];
            }
            chosen[a] = fast_tanh((s0 + s1) + (s2 + s3));
        }

        if plan_horizon > 0 && eps_norm < 0.30 {
            let candidates = [
                chosen,
                [chosen[0].max(0.5), (chosen[1] + 0.35).clamp(-1.0, 1.0), chosen[2], chosen[3]],
                [chosen[0].max(0.5), (chosen[1] - 0.35).clamp(-1.0, 1.0), chosen[2], chosen[3]],
                [-0.5, chosen[1], chosen[2], chosen[3]],
            ];
            let (best_act, best_val, val_0) =
                self.imagine_rollout_scored_mode(&candidates, plan_horizon, avx2);
            if best_val > val_0 + 0.03 {
                for a in 0..N_ACT {
                    chosen[a] = 0.5 * chosen[a] + 0.5 * best_act[a];
                }
            }
        }

        // Update eligibility traces for both latent policy (`elig_act`) and reflexes (`elig_reflex`)
        // with a ~2.1 s (67-tick) decay window spanning turn-to-assimilation physical travel delay.
        for a in 0..N_ACT {
            for j in 0..N_LAT {
                let e = 0.94 * f64::from(self.elig_act[a][j]) + chosen[a] * self.z[j];
                self.elig_act[a][j] = e.clamp(-2.5, 2.5) as f32;
            }
            for k in 0..N_AFF {
                let e = 0.94 * f64::from(self.elig_reflex[a][k]) + chosen[a] * u_aff[k];
                self.elig_reflex[a][k] = e.clamp(-2.5, 2.5) as f32;
            }
        }

        self.action_vec = chosen;
        // The spinal CPG is integrated every physics tick by the body (`SegmentCpg::step_intero`),
        // reading `action_vec` as its descending command, so waves stay smooth between forebrain updates.
        let _ = dt;
        self.action = chosen[0];
        self.predicted = s_hat[0];
        self.error = eps[0];
        self.state = self.z[0];
    }

    #[inline]
    fn score_candidate_scalar(&self, cand: &[f64; N_ACT], k_steps: usize) -> f64 {
        let mut z_sim = self.z;
        let mut val = 0.0;
        for step in 0..k_steps {
            let discount = ROLLOUT_DISCOUNT[step];
            z_sim = self.predict_latent(&z_sim, cand);
            let s14 = self.predict_sensory_row(&z_sim, 14);
            let s0 = self.predict_sensory_row(&z_sim, 0);
            let s12 = self.predict_sensory_row(&z_sim, 12);
            let s15 = self.predict_sensory_row(&z_sim, 15);
            // Basal internal ATP homeostasis (`s_sim[14]`) plus genome-evolved external cue weights.
            let v = s14 + self.w_val[0] * s0 + self.w_val[1] * s12 + self.w_val[2] * s15;
            val += discount * v;
        }
        val
    }

    #[inline]
    fn score_candidate_traj(&self, cand: &[f64; N_ACT], k_steps: usize) -> Vec<[f64; N_SENS]> {
        let mut z_sim = self.z;
        let mut traj = Vec::with_capacity(k_steps);
        for _step in 0..k_steps {
            z_sim = self.predict_latent(&z_sim, cand);
            let s_sim = self.predict_sensory(&z_sim);
            traj.push(s_sim);
        }
        traj
    }

    /// Unified candidate selector shared by [`imagine_rollout_scored`] and [`imagine_rollout`]:
    /// resolves exact ties identically across candidate permutations and mirror reflections, and
    /// scores any neutral midpoint directly instead of borrowing a turning candidate's score.
    fn select_rollout_winner(
        &self,
        candidates: &[[f64; N_ACT]],
        vals: &[f64],
        k_steps: usize,
    ) -> ([f64; N_ACT], f64, f64) {
        let val_0 = vals[0];
        let v_max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        const TIE_TOL: f64 = 1e-12;
        let n_c = candidates.len();

        // Check for a symmetric ±turn pair tied at the optimum (`v_max`).
        let mut sym_mid: Option<[f64; N_ACT]> = None;
        for i in 0..n_c {
            if vals[i] < v_max - TIE_TOL {
                continue;
            }
            for j in (i + 1)..n_c {
                if vals[j] < v_max - TIE_TOL {
                    continue;
                }
                let ci = candidates[i];
                let cj = candidates[j];
                if (ci[0] - cj[0]).abs() <= TIE_TOL
                    && (ci[2] - cj[2]).abs() <= TIE_TOL
                    && (ci[3] - cj[3]).abs() <= TIE_TOL
                    && (ci[1] - cj[1]).abs() > TIE_TOL
                {
                    let mid = [
                        0.5 * (ci[0] + cj[0]),
                        0.5 * (ci[1] + cj[1]),
                        0.5 * (ci[2] + cj[2]),
                        0.5 * (ci[3] + cj[3]),
                    ];
                    let replace = sym_mid.map_or(true, |cur| mid[1].abs() < cur[1].abs() - TIE_TOL);
                    if replace {
                        sym_mid = Some(mid);
                    }
                }
            }
        }
        if let Some(neutral) = sym_mid {
            // Evaluate `neutral` honestly; only prefer a non-paired tied candidate if one exists with
            // strictly smaller `|turn|` at `v_max` (100% candidate-order permutation invariant!).
            let val_neutral = self.score_candidate_scalar(&neutral, k_steps);
            for (idx, cand) in candidates.iter().enumerate() {
                if vals[idx] >= v_max - TIE_TOL
                    && cand[1].abs() < neutral[1].abs() - TIE_TOL
                {
                    return (*cand, vals[idx], val_0);
                }
            }
            return (neutral, val_neutral, val_0);
        }

        // Otherwise pick the permutation-invariant best tied candidate (highest score, breaking
        // remaining exact ties by smallest `|turn|`, then smallest `|turn|`, largest `drive`).
        let mut best_idx = 0usize;
        for idx in 1..n_c {
            let cur = candidates[best_idx];
            let cand = candidates[idx];
            let dv = vals[idx] - vals[best_idx];
            let better = if dv > TIE_TOL {
                true
            } else if dv.abs() <= TIE_TOL {
                if (cand[1].abs() - cur[1].abs()).abs() > TIE_TOL {
                    cand[1].abs() < cur[1].abs()
                } else if (cand[0] - cur[0]).abs() > TIE_TOL {
                    cand[0] > cur[0]
                } else {
                    false
                }
            } else {
                false
            };
            if better {
                best_idx = idx;
            }
        }
        (candidates[best_idx], vals[best_idx], val_0)
    }

    #[inline]
    fn imagine_rollout_scored_mode(
        &self,
        candidates: &[[f64; N_ACT]],
        horizon: u8,
        avx2: bool,
    ) -> ([f64; N_ACT], f64, f64) {
        self.imagine_rollout_scored_mode_tbl(candidates, horizon, avx2, rot_table())
    }

    #[inline]
    fn imagine_rollout_scored_mode_tbl(
        &self,
        candidates: &[[f64; N_ACT]],
        horizon: u8,
        avx2: bool,
        rot_tbl: &[(f64, f64); N_LAT / 2],
    ) -> ([f64; N_ACT], f64, f64) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = rot_tbl;
        let k_steps = usize::from(horizon.min(3));
        if candidates.is_empty() || k_steps == 0 {
            return (self.action_vec, 0.0, 0.0);
        }
        let n_c = candidates.len().min(8);
        let mut vals = [f64::NEG_INFINITY; 8];
        if avx2 && n_c == 4 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `avx2` was verified by `use_avx2_brain`.
            {
                let arr: &[[f64; N_ACT]; 4] = candidates[..4].try_into().unwrap();
                let mut v4 = core::mem::MaybeUninit::uninit();
                unsafe { self.imagine_rollout_scored_4cand_avx2(&mut v4, arr, k_steps, rot_tbl) };
                let v4 = unsafe { v4.assume_init() };
                return self.select_rollout_winner(&candidates[..4], &v4, k_steps);
            }
        }
        for (idx, cand) in candidates.iter().take(n_c).enumerate() {
            vals[idx] = self.score_candidate_scalar(cand, k_steps);
        }
        self.select_rollout_winner(&candidates[..n_c], &vals[..n_c], k_steps)
    }

    /// Sandboxed open-loop imagination rollout for `horizon in 1..=3` ticks purely inside the
    /// creature's internal `(W_trans, W_eff, W_pred)` model — strictly ZERO world queries!
    /// Returns `(best_action, predicted_sensory_trajectory)`.
    pub fn imagine_rollout(
        &self,
        candidates: &[[f64; N_ACT]],
        horizon: u8,
    ) -> ([f64; N_ACT], Vec<[f64; N_SENS]>) {
        let k_steps = usize::from(horizon.min(3));
        if candidates.is_empty() || k_steps == 0 {
            return (self.action_vec, Vec::new());
        }
        let vals: Vec<f64> = candidates
            .iter()
            .map(|c| self.score_candidate_scalar(c, k_steps))
            .collect();
        let (best_act, _, _) = self.select_rollout_winner(candidates, &vals, k_steps);
        let best_traj = self.score_candidate_traj(&best_act, k_steps);
        (best_act, best_traj)
    }

    /// Legacy-compatible 1-channel `observe` entrypoint (still runs the full 24-latent predictive model!).
    pub fn observe(
        &mut self,
        s: &LocalSensoryInput,
        previous_motor: f64,
        eta: f64,
        modulator: f64,
    ) {
        self.observe_full(
            s,
            [previous_motor, 0.0, 0.0, 0.0],
            eta,
            modulator,
            0,
            crate::mechanics::DT,
        );
    }

    /// Last emitted 4-channel action command `[thrust/osc, turn, grip/bite, vocal/chroma]`.
    #[inline]
    pub fn action_vec(&self) -> [f64; N_ACT] {
        self.action_vec
    }

    /// Update the 4-channel action command stored in the forebrain.
    #[inline]
    pub fn set_action_vec(&mut self, a: [f64; N_ACT]) {
        self.action_vec = a;
    }

    /// Mean squared prediction error across all 16 sensory lanes.
    pub fn mse(&self) -> f64 {
        self.eps.iter().map(|e| e * e).sum::<f64>() / N_SENS as f64
    }

    /// Borrow-only wire view reproducing the canonical `b3dbcb4` `PredictiveForebrain` field order
    /// (zero cloning; accepts hoisted `cpg` and `action_vec`).
    #[inline]
    pub(crate) fn as_wire_ref<'a>(
        &'a self,
        cpg: &'a SegmentCpg,
        action_vec: &'a [f64; N_ACT],
    ) -> PredictiveForebrainWireRef<'a> {
        PredictiveForebrainWireRef {
            cpg,
            action_vec,
            action: self.action,
            predicted: self.predicted,
            error: self.error,
            state: self.state,
            optomotor_int: self.optomotor_int,
            w_reflex: &self.w_reflex,
            elig_reflex: &self.elig_reflex,
            w_val: &self.w_val,
            z: &self.z,
            z_hat: &self.z_hat,
            s_last: &self.s_last,
            s_hat: &self.s_hat,
            eps: &self.eps,
            w_pred: &self.w_pred,
            b_s: &self.b_s,
            w_eff: self.w_eff(),
            b_z: self.b_z(),
            w_act: &self.w_act,
            elig_act: &self.elig_act,
            rot_theta: self.rot_theta(),
            gamma_z: self.gamma_z,
            w_da: self.w_da,
            w_ne: self.w_ne,
            prev_intero: self.prev_intero,
            last_mod_da: self.last_mod_da,
            last_mod_ne: self.last_mod_ne,
            last_weight_delta_norm: self.last_weight_delta_norm,
        }
    }
}

/// Canonical `b3dbcb4` serializing wire view for `PredictiveForebrain`.
#[derive(Serialize)]
pub(crate) struct PredictiveForebrainWireRef<'a> {
    cpg: &'a SegmentCpg,
    action_vec: &'a [f64; N_ACT],
    action: f64,
    predicted: f64,
    error: f64,
    state: f64,
    optomotor_int: f64,
    w_reflex: &'a [[f32; N_AFF]; N_ACT],
    elig_reflex: &'a [[f32; N_AFF]; N_ACT],
    w_val: &'a [f64; 3],
    z: &'a [f64; N_LAT],
    z_hat: &'a [f64; N_LAT],
    s_last: &'a [f64; N_SENS],
    s_hat: &'a [f64; N_SENS],
    eps: &'a [f64; N_SENS],
    w_pred: &'a [[f32; N_LAT]; N_SENS],
    b_s: &'a [f64; N_SENS],
    w_eff: &'a [[f32; N_ACT]; N_LAT],
    b_z: &'a [f64; N_LAT],
    w_act: &'a [[f32; N_LAT]; N_ACT],
    elig_act: &'a [[f32; N_LAT]; N_ACT],
    rot_theta: &'a [f64; N_LAT / 2],
    gamma_z: f64,
    w_da: f64,
    w_ne: f64,
    prev_intero: f64,
    last_mod_da: f64,
    last_mod_ne: f64,
    last_weight_delta_norm: f64,
}

/// Canonical `b3dbcb4` deserializing DTO for `PredictiveForebrain`.
#[derive(Deserialize)]
pub(crate) struct PredictiveForebrainWireOwned {
    cpg: SegmentCpg,
    action_vec: [f64; N_ACT],
    action: f64,
    predicted: f64,
    error: f64,
    state: f64,
    #[serde(default)]
    optomotor_int: f64,
    #[serde(default)]
    w_reflex: [[f32; N_AFF]; N_ACT],
    #[serde(default)]
    elig_reflex: [[f32; N_AFF]; N_ACT],
    #[serde(default)]
    w_val: [f64; 3],
    z: [f64; N_LAT],
    z_hat: [f64; N_LAT],
    s_last: [f64; N_SENS],
    s_hat: [f64; N_SENS],
    eps: [f64; N_SENS],
    w_pred: [[f32; N_LAT]; N_SENS],
    b_s: [f64; N_SENS],
    w_eff: [[f32; N_ACT]; N_LAT],
    b_z: [f64; N_LAT],
    w_act: [[f32; N_LAT]; N_ACT],
    elig_act: [[f32; N_LAT]; N_ACT],
    rot_theta: [f64; N_LAT / 2],
    gamma_z: f64,
    w_da: f64,
    w_ne: f64,
    prev_intero: f64,
    last_mod_da: f64,
    last_mod_ne: f64,
    last_weight_delta_norm: f64,
}

impl PredictiveForebrainWireOwned {
    #[inline]
    pub(crate) fn into_parts(self) -> (SegmentCpg, PredictiveForebrain) {
        let fb = PredictiveForebrain {
            action_vec: self.action_vec,
            action: self.action,
            predicted: self.predicted,
            error: self.error,
            state: self.state,
            optomotor_int: self.optomotor_int,
            w_reflex: self.w_reflex,
            elig_reflex: self.elig_reflex,
            w_val: self.w_val,
            z: self.z,
            z_hat: self.z_hat,
            s_last: self.s_last,
            s_hat: self.s_hat,
            eps: self.eps,
            w_pred: self.w_pred,
            b_s: self.b_s,
            w_act: self.w_act,
            elig_act: self.elig_act,
            custom_latent: make_custom_latent(self.w_eff, self.b_z, self.rot_theta),
            gamma_z: self.gamma_z,
            w_da: self.w_da,
            w_ne: self.w_ne,
            prev_intero: self.prev_intero,
            last_mod_da: self.last_mod_da,
            last_mod_ne: self.last_mod_ne,
            last_weight_delta_norm: self.last_weight_delta_norm,
        };
        (self.cpg, fb)
    }
}

/// Combined single-allocation cold forebrain + sensory packet stored out-of-line on `Organism`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BrainAndSense {
    pub forebrain: PredictiveForebrain,
    #[serde(default)]
    pub last_sense: LocalSensoryInput,
    /// Offloaded cold/Stage-C senescence accumulators (wire-persisted via `OrganismWire*`).
    #[serde(skip)]
    pub senescence_load_ppm: u64,
    #[serde(skip)]
    pub last_senescence_tick: u64,
    #[serde(skip)]
    pub senescence_rem: u16,
    /// Pure cache for bodies without live node state (cloned and restored empty).
    #[serde(skip)]
    pub(crate) rest_pose: crate::RestPoseMemo,
}

impl BrainAndSense {
    /// Construct a cold `BrainAndSense` directly from `Genome::loci`.
    pub fn from_genome(g: &Genome) -> Self {
        Self {
            forebrain: PredictiveForebrain::from_genome(g),
            last_sense: LocalSensoryInput::default(),
            senescence_load_ppm: 0,
            last_senescence_tick: 0,
            senescence_rem: 0,
            rest_pose: crate::RestPoseMemo::default(),
        }
    }
}

impl core::ops::Deref for BrainAndSense {
    type Target = PredictiveForebrain;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.forebrain
    }
}

impl core::ops::DerefMut for BrainAndSense {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.forebrain
    }
}

/// Type alias maintaining clean compatibility with existing `senses::Predictor` callers.
pub type Predictor = PredictiveForebrain;

#[cfg(test)]
mod tests {
    use super::*;

    impl PredictiveForebrain {
        /// Zero-allocation internal rollout scorer returning `(best_action, best_val, val_0)` for
        /// confidence-gated planning inside tests.
        fn imagine_rollout_scored(
            &self,
            candidates: &[[f64; N_ACT]],
            horizon: u8,
        ) -> ([f64; N_ACT], f64, f64) {
            self.imagine_rollout_scored_mode(
                candidates,
                horizon,
                use_avx2_brain(crate::SimdMode::Auto),
            )
        }
    }

    #[test]
    fn periodic_learning_with_ablations() {
        // Gate 1.4: MSE drops <= 0.5x over 20,000 periodic ticks; plasticity-off and neuromod-cut stay >= 0.9x.
        for (eta, neuromod, expect_learn) in [
            (0.08, 1.0, true),
            (0.0, 1.0, false),
            (0.08, 0.0, false),
        ] {
            let mut brain = PredictiveForebrain::default();
            let (mut first, mut last) = (0.0, 0.0);
            let mut s = LocalSensoryInput::default();
            s.reserves = 0.7;
            for t in 0..20_000 {
                let phase = std::f64::consts::TAU * t as f64 / 32.0;
                s.photons[0] = 0.55 * libm::sin(phase);
                s.photons[1] = 0.35 * libm::cos(phase);
                brain.observe(&s, 0.0, eta, neuromod);
                let e2 = brain.error * brain.error;
                if t < 256 {
                    first += e2;
                }
                if t >= 19_744 {
                    last += e2;
                }
            }
            let ratio = last / first.max(1e-12);
            if expect_learn {
                assert!(ratio <= 0.5, "learning ratio {ratio} > 0.5");
            } else {
                assert!(ratio >= 0.9, "ablation ratio {ratio} < 0.9");
            }
        }
    }

    #[test]
    fn efference_copy_in_unpredictable_replay() {
        // Closed-loop reafference: self-caused sensory motion driven by unpredictable motor commands
        // yields <= 0.5x error when coupled to efference copy vs decoupled passive replay!
        let mut coupled = PredictiveForebrain::default();
        let mut decoupled = coupled.clone();
        let mut err_coupled = 0.0;
        let mut err_decoupled = 0.0;
        let mut body_vel = 0.0f64;

        for t in 0..20_000u64 {
            let cmd = if protocol::draw(4, t, 0, 0) & 1 == 1 {
                0.65
            } else {
                -0.65
            };
            // Physical reafferent body motion response to command `cmd`:
            body_vel = 0.35 * body_vel + 0.65 * cmd;
            let mut s = LocalSensoryInput::default();
            s.photons[0] = (0.75 * body_vel).clamp(-1.0, 1.0);
            s.strain = (0.85 * cmd).clamp(-1.0, 1.0);
            s.reserves = 0.7;

            coupled.observe(&s, cmd, 0.08, 1.0);
            decoupled.observe(&s, 0.0, 0.08, 1.0);
            if t >= 18_500 {
                err_coupled += coupled.mse();
                err_decoupled += decoupled.mse();
            }
        }
        assert!(
            err_coupled <= 0.5 * err_decoupled,
            "reafference coupled={err_coupled} vs decoupled={err_decoupled}"
        );
    }

    #[test]
    fn imagination_rollout_is_sandboxed_and_multi_step() {
        let mut brain = PredictiveForebrain::default();
        let mut s = LocalSensoryInput::default();
        s.reserves = 0.8;
        s.photons[0] = 0.6;
        for t in 0..500u64 {
            let act = if t % 2 == 0 { 0.8 } else { -0.8 };
            s.reserves = if act > 0.0 { 0.9 } else { 0.2 };
            s.photons[0] = if act > 0.0 { 0.7 } else { -0.2 };
            brain.observe(&s, act, 0.08, 1.0);
        }
        let candidates = [
            [0.8, 0.0, 0.0, 0.0],
            [-0.8, 0.0, 0.0, 0.0],
        ];
        let (best, traj) = brain.imagine_rollout(&candidates, 3);
        assert_eq!(traj.len(), 3);
        assert!(best[0] > 0.0, "imagined rollout should prefer predicted higher reserves");
    }

    #[test]
    fn reflex_routing_bits_are_disjoint_balanced_and_orthogonal_to_devgrn() {
        // Exhaustively verify over all 2^12 sampled combinations across bits 0..23 (4 signs x
        // 4 primary channels x step boundaries x all 16 DevGRN nibbles) that:
        // (1) a0 != a1 always,
        // (2) all 16 DevGRN nibbles reach all 4 motor channels (drive/turn/bite/signal), and
        // (3) conditional on every (inn % 16, a0, step) bucket, (parity0, parity1) hits 25/25/25/25%.
        let mut sign_counts = [[0usize; 4]; 16];
        let mut pair_counts = [[[0usize; N_ACT]; N_ACT]; 16];
        for low in 0..16u32 {
            for a0_bits in 0..4u32 {
                // Sample across all 3 Lemire multiply-high buckets in bits 6..=21.
                for step_sample in [0u32, 10_922, 21_845, 21_846, 32_768, 43_690, 43_691, 54_613, 65_535] {
                    for sign_bits in 0..4u32 {
                        let inn = 16
                            + low
                            + (a0_bits << 4)
                            + (step_sample << 6)
                            + (sign_bits << 22);
                        let mut g = crate::development::basal(false);
                        g.loci.push(protocol::GeneLocus {
                            innovation: inn,
                            weights: [16_384; 8],
                            neural_cis: [[0; 8]; 2],
                            neural_flip_mask: 0,
                        });
                        let b = PredictiveForebrain::from_genome(&g);
                        let active_rows: Vec<usize> = (0..N_ACT)
                            .filter(|&a| b.w_reflex[a][4].abs() > 1e-4)
                            .collect();
                        assert_eq!(active_rows.len(), 2, "inn={inn} active={active_rows:?}");
                        let mut a0_found = None;
                        let mut a1_found = None;
                        for &a in &active_rows {
                            let v = b.w_reflex[a][4];
                            if (v.abs() - 0.95).abs() < 1e-4 {
                                a0_found = Some((a, v > 0.0));
                                if a == 1 {
                                    assert!((b.w_reflex[1][0].abs() - 0.1425).abs() < 1e-4);
                                    assert!((b.w_reflex[1][1].abs() - 0.1425).abs() < 1e-4);
                                }
                            } else if (v.abs() - 0.65).abs() < 1e-4 {
                                a1_found = Some((a, v > 0.0));
                                if a == 1 {
                                    assert!((b.w_reflex[1][0].abs() - 0.0975).abs() < 1e-4);
                                    assert!((b.w_reflex[1][1].abs() - 0.0975).abs() < 1e-4);
                                }
                            } else {
                                panic!("unexpected magnitude {v} on inn={inn}");
                            }
                        }
                        let (a0, p0) = a0_found.unwrap();
                        let (a1, p1) = a1_found.unwrap();
                        assert_ne!(a0, a1);
                        pair_counts[low as usize][a0][a1] += 1;
                        let s_idx = usize::from(!p0) * 2 + usize::from(!p1);
                        sign_counts[low as usize][s_idx] += 1;
                    }
                }
            }
            for a0 in 0..N_ACT {
                for a1 in 0..N_ACT {
                    if a0 == a1 {
                        assert_eq!(pair_counts[low as usize][a0][a1], 0);
                    } else {
                        assert!(
                            pair_counts[low as usize][a0][a1] >= 12,
                            "low={low} pair ({a0},{a1}) starved"
                        );
                    }
                }
            }
            assert_eq!(sign_counts[low as usize], [36, 36, 36, 36]);
        }

        // Exact 4-quadrant independence across directional `(lr_light, chem)` turn signs when
        // duplicating basal `loci[0]` onto `TURN (a=1)` across bits `24..=26`.
        let mut quad_lc = [0usize; 4];
        for b22 in 0..2u32 {
            for b24 in 0..2u32 {
                for b25 in 0..2u32 {
                    for b26 in 0..2u32 {
                        let inn = (1u32 << 4)
                            | (b22 << 22)
                            | (b24 << 24)
                            | (b25 << 25)
                            | (b26 << 26);
                        let mut g = crate::development::basal(false);
                        let mut dup = g.loci[0].clone();
                        dup.innovation = inn;
                        g.loci.push(dup);
                        let b = PredictiveForebrain::from_genome(&g);
                        let l_pos = b.w_reflex[1][2] > 0.0;
                        let c_pos = b.w_reflex[1][5] > 0.0;
                        let qi = usize::from(!l_pos) * 2 + usize::from(!c_pos);
                        quad_lc[qi] += 1;
                    }
                }
            }
        }
        assert_eq!(quad_lc, [4, 4, 4, 4], "(light, chem) quadrants imbalanced: {quad_lc:?}");
    }

    #[test]
    fn neural_cis_decouples_chem_turn_from_muscle_on_294714304() {
        let mut g0 = crate::development::basal(false);
        g0.loci.push(protocol::GeneLocus {
            innovation: 294_714_304,
            weights: [0, 10_000, 0, 0, 0, 0, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let b0 = PredictiveForebrain::from_genome(&g0);
        let expr0 = crate::development::express(&g0);
        let graph0 = crate::development::develop(&g0, 1.0, 0.0);

        // Innovation 294_714_304 routes `(a0 = 0, a1 = 1)` with negative `parity1`;
        // flipping `neural_cis[1][5]` flips `w_reflex[1][5]` and `w_act[1]` sign cleanly while
        // leaving DevGRN morphology and somatic expression (`muscle`) bit-identical!
        let mut g1 = g0.clone();
        g1.loci[2].neural_cis[1][5] = -20_000;
        let b1 = PredictiveForebrain::from_genome(&g1);
        let expr1 = crate::development::express(&g1);
        let graph1 = crate::development::develop(&g1, 1.0, 0.0);

        assert_eq!(expr0, expr1, "neural_cis must not perturb DevGRN trait expression");
        assert_eq!(graph0, graph1, "neural_cis must not perturb developmental body graph");
        assert!(b0.w_reflex[1][5] < -0.30, "expected negative baseline chem-turn: {}", b0.w_reflex[1][5]);
        assert!(b1.w_reflex[1][5] > 0.30, "expected positive decoupled chem-turn: {}", b1.w_reflex[1][5]);
        assert!((b0.w_reflex[1][5] + b1.w_reflex[1][5]).abs() < 1e-6);
        assert!(b0.w_act[1][3] < 0.0 && b1.w_act[1][3] > 0.0);
        assert_eq!(b1.w_act[2], [0.0; N_LAT]);
        assert_eq!(b1.w_act[3], [0.0; N_LAT]);
    }

    #[test]
    fn unrouted_motor_row_has_zero_w_act_and_w_reflex() {
        for a0 in 0..N_ACT {
            for step in 1..N_ACT {
                let step_bits = match step {
                    1 => 0u32,
                    2 => 30_000u32,
                    _ => 65_000u32,
                };
                let inn = 2 + ((a0 as u32) << 4) + (step_bits << 6);
                let a1 = (a0 + step) % N_ACT;
                let mut g = crate::development::basal(false);
                g.loci.push(protocol::GeneLocus {
                    innovation: inn,
                    weights: [12_000; 8],
                    neural_cis: [[4_000; 8], [-4_000; 8]],
                    neural_flip_mask: 0,
                });
                let b = PredictiveForebrain::from_genome(&g);
                for row in 0..N_ACT {
                    if row == a0 || row == a1 {
                        assert!(b.w_reflex[row].iter().any(|&w| w != 0.0));
                        assert!(b.w_act[row].iter().any(|&w| w != 0.0));
                    } else {
                        assert_eq!(b.w_reflex[row], [0.0; N_AFF], "a0={a0} a1={a1} row={row}");
                        assert_eq!(b.w_act[row], [0.0; N_LAT], "a0={a0} a1={a1} row={row}");
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_neural_cis_symmetry_and_basal_zero() {
        for vent in [false, true] {
            let b_basal = PredictiveForebrain::from_genome(&crate::development::basal(vent));
            assert_eq!(b_basal.w_reflex, [[0.0; N_AFF]; N_ACT]);
            assert_eq!(b_basal.w_act, [[0.0; N_LAT]; N_ACT]);
            assert_eq!(b_basal.w_val, [0.0; 3]);
        }

        let mut base = crate::development::basal(false);
        base.loci.push(protocol::GeneLocus {
            innovation: 294_714_304,
            weights: [8_000; 8],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let base_expr = crate::development::express(&base);
        let base_graph = crate::development::develop(&base, 1.0, 0.0);

        let mut cis_hits = 0usize;
        let mut basal_hits = 0usize;
        let mut dup_hits = 0usize;
        let mut sign_flips = 0usize;
        let mut pos_deltas = 0usize;
        let mut neg_deltas = 0usize;
        let mut slot_mask = 0u8;
        let mut lane_mask = 0u8;
        for t in 1..=8000u64 {
            let r2 = protocol::draw(777, t, 1, 3);
            if (105..=149).contains(&((r2 & 0xFF) as u8)) {
                let mut m = base.clone();
                assert!(crate::development::mutate(&mut m, 777, t, 1, 1.0));
                assert_eq!(crate::development::express(&m), base_expr);
                assert_eq!(crate::development::develop(&m, 1.0, 0.0), base_graph);
                cis_hits += 1;
                let mut mutated_basal = false;
                let mut mutated_dup = false;
                for (li, loc) in m.loci.iter().enumerate() {
                    for slot in 0..2 {
                        for lane in 0..8 {
                            let c = loc.neural_cis[slot][lane];
                            let flipped = loc.neural_flip_mask != 0
                                && ((loc.neural_flip_mask >> (slot * 8 + lane)) & 1) != 0;
                            if c != 0 || flipped {
                                if li < 2 {
                                    mutated_basal = true;
                                } else if li == 2 {
                                    mutated_dup = true;
                                    slot_mask |= 1 << slot;
                                    lane_mask |= 1 << lane;
                                    if loc.effective_neural_weight(slot, lane) == -8_000 {
                                        sign_flips += 1;
                                    }
                                }
                                if !flipped {
                                    if c > 0 {
                                        pos_deltas += 1;
                                    } else {
                                        neg_deltas += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                if mutated_basal {
                    basal_hits += 1;
                }
                if mutated_dup {
                    dup_hits += 1;
                }
            }
        }
        assert!(cis_hits >= 1000, "cis_hits={cis_hits}");
        assert!(basal_hits >= 550, "basal_hits={basal_hits}/{cis_hits}");
        assert!(dup_hits >= 280, "dup_hits={dup_hits}/{cis_hits}");
        assert_eq!(slot_mask, 0b11);
        assert_eq!(lane_mask, 0xFF);
        assert!(sign_flips >= 35, "expected ~1/8 exact flips on dup locus, got {sign_flips}/{dup_hits}");
        let flip_frac = sign_flips as f64 / dup_hits.max(1) as f64;
        assert!(
            (0.06..=0.20).contains(&flip_frac),
            "unexpected dup flip fraction: {sign_flips}/{dup_hits} = {flip_frac}"
        );
        let total_shifts = pos_deltas + neg_deltas;
        let frac_pos = pos_deltas as f64 / total_shifts.max(1) as f64;
        assert!(
            (0.42..=0.58).contains(&frac_pos),
            "asymmetric neural_cis delta distribution: +{pos_deltas} -{neg_deltas}"
        );

        // Parity inversion on any duplicated locus + non-zero `neural_cis` must negate `w_reflex` & `w_act` identically.
        let mut p_pos = crate::development::basal(false);
        p_pos.loci.push(protocol::GeneLocus {
            innovation: 294_714_304,
            weights: [12_000, -7_000, 9_500, -4_200, 6_300, -11_000, 5_100, -8_400],
            neural_cis: [
                [-3_100, 4_200, -1_500, 2_800, 900, -5_000, 1_700, 3_300],
                [2_200, -6_400, 3_100, -900, 4_500, -2_700, -1_800, 6_100],
            ],
            neural_flip_mask: 0,
        });
        let mut p_neg = p_pos.clone();
        p_neg.loci[2].innovation ^= (1 << 22) | (1 << 23);
        let bp = PredictiveForebrain::from_genome(&p_pos);
        let bn = PredictiveForebrain::from_genome(&p_neg);
        for a in 0..N_ACT {
            for k in 0..N_AFF {
                assert!((bp.w_reflex[a][k] + bn.w_reflex[a][k]).abs() < 1e-6);
            }
            for j in 0..N_LAT {
                assert!((bp.w_act[a][j] + bn.w_act[a][j]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn imagine_rollout_exact_tie_preserves_neutral_turn() {
        // Predictive forebrain whose reward depends strictly on efference-copied thrust (`a[0]`,
        // mapped into dims 16 & 17) and is completely symmetric with respect to `a[1]` (+/-TURN).
        let mut brain = PredictiveForebrain::default();
        brain.w_pred[14][16] = 2.0;
        brain.w_pred[14][17] = -1.5;

        let base = [0.0f64; N_ACT];
        let candidates = [
            base,
            [base[0].max(0.5), (base[1] + 0.35).clamp(-1.0, 1.0), base[2], base[3]],
            [base[0].max(0.5), (base[1] - 0.35).clamp(-1.0, 1.0), base[2], base[3]],
            [-0.5, base[1], base[2], base[3]],
        ];
        let (best_act, best_val, val_0) = brain.imagine_rollout_scored(&candidates, 2);
        assert!(best_val > val_0 + 0.03, "expected forward rollout advantage: best={best_val}, val0={val_0}");
        assert_eq!(best_act[1], 0.0, "tied +TURN and -TURN must preserve neutral turn");
        assert_eq!(best_act[0], 0.5);

        // Full `observe_full` loop under symmetric zero input must emit strictly zero `action_vec[1]`.
        let s_in = LocalSensoryInput::default();
        brain.observe_full(&s_in, [0.0; N_ACT], 0.0, 0.0, 2, 0.03125);
        assert!(brain.action_vec[0] > 0.2, "forward rollout should recruit thrust: {}", brain.action_vec[0]);
        assert_eq!(brain.action_vec[1], 0.0, "exact tie in observe_full leaked spurious turn {}", brain.action_vec[1]);
    }

    #[test]
    fn imagine_rollout_scores_neutral_candidate_on_nonlinear_tie_and_matches_public_api() {
        // Construct a nonlinear symmetric reward landscape using efference-copied `+a[1]` and `-a[1]`
        // across even/odd step dynamics: turning +/-0.35 activates latent dim 18 positively via
        // predict_latent(step0 -> w_eff[18][1]=1.15, w_eff[19][1]=-0.85).
        // Let step 1 compute z_next = tanh(rot * z + W_eff * a). With a 2-step horizon and
        // b_s[14] = 0, w_pred[14][18] + quadratic asymmetry via `tanh` nonlinearity on `z` with b_z:
        // set b_z[18] = +1.8, w_eff[18][1] = +1.15, and tune opposing dims 18 & 19 such that
        // s_hat[14](+0.35) == s_hat[14](-0.35) > s_hat[14](0.0)!
        // Specifically: tanh(a)^2 approximation: f(x) = tanh(x + c) + tanh(-x + c) has a local MINIMUM
        // at x = 0 when c < 0! Wait: f'(0) = 0, f''(0) = 2 * sech^2(c) * (-2 tanh(c)) > 0 for c < 0!
        // Use two symmetric latent pairs (dims 18 and 19) with negative bias `b_z` on symmetric turn:
        // z_hat_0[18] = tanh(1.15*t - 1.2), z_hat_0[19] = tanh(-0.85*t - 1.2). Actually we also have
        // w_eff[2][1] = 0.25! Put opposite b_z on dims 18 and 19 by symmetry? Even simpler:
        // b_s + w_pred directly reads latent state z_sim = predict_latent([0], cand)!
        // Notice z_sim[18] = fast_tanh(1.15 * t + b_z[18]), z_sim[2] = fast_tanh(0.25 * t + b_z[2]).
        // Even cleaner: use two opposing rows in `predict_sensory`! `s_hat` computes tanh(w*z + b_s).
        // Look at `s_sim[0]` and `s_sim[14]` (`v = s_sim[14] + w_val[0]*s_sim[0]`):
        // With `k_steps = 1`, `s_sim[14] = fast_tanh(w18 * tanh(1.15*t) + w19 * tanh(-0.85*t))`,
        // AND `w_val[0] = 1.0`, `s_sim[0] = fast_tanh(-w18 * tanh(1.15*t) - w19 * tanh(-0.85*t) - 1.5)` ->
        // No wait: `(tanh(x - c) + tanh(-x - c))` for `c = 1.5`:
        // Put `s_sim[14] = tanh(1.15*t - 1.5)` and `s_sim[0] = tanh(-1.15*t - 1.5)`?
        // WAIT: `predict_latent` has `w_eff[18][1] = 1.15`, `b_z[18]` fixed, `b_z[19]` fixed:
        // Just compute over `k_steps = 1`:
        // At `t = +0.35`, `z18 = tanh(b18 + 1.15*0.35)`, `z19 = tanh(b19 - 0.85*0.35)`.
        // At `t = 0`: `z18 = z19 = tanh(b)`. At `t = ±0.35`: EVEN-function `|t|` gives U-shape!
        // Because `fast_tanh(a*t + c)` only adds linearly inside ONE `tanh`, wait: across TWO sensory channels
        // `s_sim[14]` (`w = +w18, b_s = -1.5`) and `s_sim[0]` (`w = -w18, b_s = -1.5`), with `w_val[0] = 1.0`:
        // `s_sim[14](t) + s_sim[0](t) = fast_tanh(w*t - 1.5) + fast_tanh(-w*t - 1.5)`!
        // At `t = 0`: `2 * fast_tanh(-1.5) = -1.810`.
        // At `t = ±0.35` with `w*0.35 = 1.5` (say `z18 = fast_tanh(1.15*t)`, `w_pred[14][18] = +3.5`, `w_pred[0][18] = -3.5`, `b_s[14] = -1.4`, `b_s[0] = -1.4`):
        // Check: at `t = 0`: `s_sim[14] + s_sim[0] = 2 * tanh(-1.4) = -1.771`.
        // At `t = +0.35`: `z18 = +0.382`, `3.5*0.382 - 1.4 = -0.063` -> `tanh(-0.063) = -0.063`; `-3.5*0.382 - 1.4 = -2.737` -> `tanh(-2.737) = -0.992` => sum = `-1.055`!
        // Same at `t = -0.35` (`z18 = -0.382`) => exact symmetric sum = `-1.055` > `-1.771`!!
        let mut brain = PredictiveForebrain::default();
        {
            let we = brain.w_eff_mut();
            we[18][1] = 1.15;
            we[19][1] = 0.0;
            we[2][1] = 0.0;
        }
        brain.w_pred[14][18] = 3.5;
        brain.w_pred[0][18] = -3.5;
        brain.b_s[14] = -1.4;
        brain.b_s[0] = -1.4;
        brain.w_val[0] = 1.0;

        let base = [0.5f64, 0.0, 0.0, 0.0];
        let cand_pos = [0.5, 0.35, 0.0, 0.0];
        let cand_neg = [0.5, -0.35, 0.0, 0.0];
        let v_neutral = brain.score_candidate_scalar(&base, 1);
        let v_pos = brain.score_candidate_scalar(&cand_pos, 1);
        let v_neg = brain.score_candidate_scalar(&cand_neg, 1);
        assert!(v_pos > v_neutral + 0.5 && (v_pos - v_neg).abs() < 1e-12, "setup failed: v_n={v_neutral}, v+={v_pos}, v-={v_neg}");

        let candidates = [base, cand_pos, cand_neg, [-0.5, 0.0, 0.0, 0.0]];
        let (act_s, val_s, val_0) = brain.imagine_rollout_scored(&candidates, 1);
        assert_eq!(act_s, base);
        assert!((val_s - v_neutral).abs() < 1e-12, "neutral MUST NOT borrow high ±turn score {v_pos}, got {val_s}");
        assert!((val_0 - v_neutral).abs() < 1e-12);

        // Public `imagine_rollout` must agree identically and stay invariant across permutations & mirrors.
        let (act_p, _) = brain.imagine_rollout(&candidates, 1);
        assert_eq!(act_p, act_s);

        let permuted = [cand_neg, base, [-0.5, 0.0, 0.0, 0.0], cand_pos];
        let (act_perm, val_perm, _) = brain.imagine_rollout_scored(&permuted, 1);
        assert_eq!(act_perm, act_s);
        assert!((val_perm - val_s).abs() < 1e-12);
        let (act_perm_pub, _) = brain.imagine_rollout(&permuted, 1);
        assert_eq!(act_perm_pub, act_s);

        let mirrored = [base, cand_neg, cand_pos, [-0.5, 0.0, 0.0, 0.0]];
        let (act_mir, val_mir, _) = brain.imagine_rollout_scored(&mirrored, 1);
        assert_eq!(act_mir[1], -act_s[1]);
        assert!((val_mir - val_s).abs() < 1e-12);
    }

    #[test]
    fn brain_coherent_optical_polarity_and_normalized_scalar_turn() {
        let mut g0 = crate::development::basal(false);
        g0.loci.push(protocol::GeneLocus {
            innovation: 16,
            weights: [24_000, 24_000, 24_000, 24_000, 0, 24_000, 0, 0],
            neural_cis: [[0; 8]; 2],
            neural_flip_mask: 0,
        });
        let b0 = PredictiveForebrain::from_genome(&g0);
        assert!(b0.w_reflex[1][2] * b0.w_reflex[1][3] > 0.0);

        let mut g1 = g0.clone();
        g1.loci[2].innovation |= 1 << 24;
        let b1 = PredictiveForebrain::from_genome(&g1);
        assert!(b1.w_reflex[1][2] * b1.w_reflex[1][3] > 0.0);
        assert!((b0.w_reflex[1][2] + b1.w_reflex[1][2]).abs() < 1e-6);
        assert!((b0.w_reflex[1][3] + b1.w_reflex[1][3]).abs() < 1e-6);

        let mut g_stack = crate::development::basal(false);
        for k in 0..10u32 {
            g_stack.loci.push(protocol::GeneLocus {
                innovation: 16 | (k << 27),
                weights: [24_000; 8],
                neural_cis: [[0; 8]; 2],
                neural_flip_mask: 0,
            });
        }
        let b_pos = PredictiveForebrain::from_genome(&g_stack);
        assert!(
            b_pos.w_reflex[1][0].abs() <= 0.25 && b_pos.w_reflex[1][1].abs() <= 0.25,
            "stacked scalar turn must stay bounded by normalization: {:?}",
            b_pos.w_reflex[1]
        );
        let mut g_stack_neg = g_stack.clone();
        for l in g_stack_neg.loci.iter_mut().skip(2) {
            for w in &mut l.weights {
                *w = -*w;
            }
        }
        let b_neg = PredictiveForebrain::from_genome(&g_stack_neg);
        for k in 0..N_AFF {
            assert!((b_pos.w_reflex[1][k] + b_neg.w_reflex[1][k]).abs() < 1e-6);
        }
    }

    #[test]
    fn rollout_discount_matches_libm_bit_for_bit() {
        for (step, &d) in ROLLOUT_DISCOUNT.iter().enumerate() {
            let expected = libm::pow(0.9, step as f64);
            assert_eq!(
                d.to_bits(),
                expected.to_bits(),
                "ROLLOUT_DISCOUNT[{step}] mismatch: expected 0x{:016x} ({expected:?}), got 0x{:016x}",
                expected.to_bits(),
                d.to_bits()
            );
        }
    }

    #[test]
    fn brain_avx2_0ulp_parity_with_scalar() {
        let mut g = crate::development::basal(false);
        g.plan_horizon = 3;
        g.loci.push(protocol::GeneLocus {
            innovation: 19,
            weights: [18_000, -12_000, 21_000, -9_000, 15_000, 7_500, -14_000, 11_000],
            neural_cis: [[1, -2, 3, -4, 5, -6, 7, -8], [2, -3, 4, -5, 6, -7, 8, -9]],
            neural_flip_mask: 0x05,
        });
        let mut b_scalar = PredictiveForebrain::from_genome(&g);
        let mut b_avx2 = b_scalar.clone();
        let mut s_in = LocalSensoryInput::default();
        for tick in 0..32u64 {
            let t = tick as f64 * 0.15;
            s_in.photons = [
                0.4 + 0.2 * libm::sin(t),
                0.8 + 0.1 * libm::cos(t),
                0.7,
                0.5,
                0.2,
            ];
            for (h, px) in s_in.eye_hexels.iter_mut().enumerate() {
                *px = (0.3 + 0.15 * libm::sin(t + h as f64 * 0.3)) as f32;
            }
            s_in.sound_lr = [[0.02 + 0.01 * libm::cos(t); 8], [0.03; 8]];
            s_in.sound_itd = 0.0001 * libm::sin(t * 2.0);
            s_in.chemicals = [0.2, 0.4, 0.15 * libm::cos(t), 0.05];
            s_in.reserves = (0.55 + 0.15 * libm::sin(t * 0.7)).clamp(0.0, 1.0);
            s_in.damage = 0.04;
            s_in.contact_force = 0.1 * (tick % 3) as f64;
            let p_sc = b_scalar.action_vec;
            let p_av = b_avx2.action_vec;
            b_scalar.observe_full_mode(&s_in, p_sc, 0.04, 0.9, 3, 0.03125, crate::SimdMode::Scalar);
            b_avx2.observe_full_mode(&s_in, p_av, 0.04, 0.9, 3, 0.03125, crate::SimdMode::Avx2);
            for i in 0..N_LAT {
                assert_eq!(b_scalar.z[i].to_bits(), b_avx2.z[i].to_bits(), "z[{i}] tick {tick}");
                assert_eq!(b_scalar.z_hat[i].to_bits(), b_avx2.z_hat[i].to_bits());
            }
            for i in 0..N_SENS {
                assert_eq!(b_scalar.b_s[i].to_bits(), b_avx2.b_s[i].to_bits());
                assert_eq!(b_scalar.s_hat[i].to_bits(), b_avx2.s_hat[i].to_bits());
                for j in 0..N_LAT {
                    assert_eq!(b_scalar.w_pred[i][j].to_bits(), b_avx2.w_pred[i][j].to_bits());
                }
            }
            for a in 0..N_ACT {
                assert_eq!(b_scalar.action_vec[a].to_bits(), b_avx2.action_vec[a].to_bits());
            }
            assert_eq!(
                b_scalar.last_weight_delta_norm.to_bits(),
                b_avx2.last_weight_delta_norm.to_bits()
            );
        }
    }

    #[test]
    fn basal_raw_cis_32_address_symmetry_4quadrant_and_zero_somatic_leak() {
        for vent in [false, true] {
            let base = crate::development::basal(vent);
            let b0 = PredictiveForebrain::from_genome(&base);
            assert_eq!(b0.w_reflex, [[0.0; N_AFF]; N_ACT]);
            assert_eq!(b0.w_act, [[0.0; N_LAT]; N_ACT]);
            assert_eq!(b0.w_val, [0.0; 3]);
            let expr0 = crate::development::express(&base);
            let dev0 = crate::development::develop(&base, 1.0, 0.0);

            for i in 0..2usize {
                for slot in 0..2usize {
                    for lane in 0..N_AFF {
                        for q in [1i16, 8192, 16384, 32767] {
                            let mut gp = base.clone();
                            let mut gn = base.clone();
                            gp.loci[i].neural_cis[slot][lane] = q;
                            gn.loci[i].neural_cis[slot][lane] = -q;
                            gp.loci[i].neural_flip_mask = u16::MAX; // Decoder must use raw neural_cis only.
                            let bp = PredictiveForebrain::from_genome(&gp);
                            let bn = PredictiveForebrain::from_genome(&gn);
                            let row = i * 2 + slot;
                            assert!(bp.w_reflex[row][lane] > 0.0);
                            assert_eq!(
                                bp.w_reflex[row][lane],
                                -bn.w_reflex[row][lane],
                                "mismatch at ({i},{slot},{lane}) q={q}"
                            );
                            for a in 0..N_ACT {
                                assert_eq!(bp.w_act[a], [0.0; N_LAT]);
                                for k in 0..N_AFF {
                                    if a != row || k != lane {
                                        assert_eq!(bp.w_reflex[a][k], 0.0);
                                        assert_eq!(bn.w_reflex[a][k], 0.0);
                                    }
                                }
                            }
                            assert_eq!(bp.w_val, [0.0; 3]);
                            assert_eq!(crate::development::express(&gp), expr0);
                            assert_eq!(crate::development::develop(&gp, 1.0, 0.0), dev0);
                        }
                    }
                }
            }
        }

        // Exact 4-quadrant (++, +-, -+, --) reachability for (drive, turn) and (optical, chem) turn,
        // plus zero mirror bias on mirrored optical/acoustic inputs.
        let mut quad_dt = [0usize; 4];
        let mut quad_oc = [0usize; 4];
        for s0 in [-1i16, 1] {
            for s1 in [-1i16, 1] {
                let mut g = crate::development::basal(false);
                g.loci[0].neural_cis[0][0] = s0 * 16_384; // drive const (a=0, k=0)
                g.loci[0].neural_cis[1][2] = s1 * 16_384; // turn optical (a=1, k=2)
                let b = PredictiveForebrain::from_genome(&g);
                let qi = usize::from(b.w_reflex[0][0] < 0.0) * 2 + usize::from(b.w_reflex[1][2] < 0.0);
                quad_dt[qi] += 1;

                let mut g2 = crate::development::basal(false);
                g2.loci[0].neural_cis[1][2] = s0 * 16_384; // optical turn (a=1, k=2)
                g2.loci[0].neural_cis[1][5] = s1 * 16_384; // chem turn (a=1, k=5)
                let b2 = PredictiveForebrain::from_genome(&g2);
                let q2 = usize::from(b2.w_reflex[1][2] < 0.0) * 2 + usize::from(b2.w_reflex[1][5] < 0.0);
                quad_oc[q2] += 1;
            }
        }
        assert_eq!(quad_dt, [1, 1, 1, 1]);
        assert_eq!(quad_oc, [1, 1, 1, 1]);

        let mut s_l = LocalSensoryInput::default();
        s_l.photons = [0.6, 0.4, 0.2, 0.4, 0.2];
        s_l.eye_hexels = [0.8, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1];
        s_l.sound_lr = [[0.2; 8], [0.05; 8]];
        let mut s_r = s_l.clone();
        s_r.eye_hexels = [0.1, 0.1, 0.8, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1, 0.8, 0.8, 0.1, 0.1, 0.8, 0.8];
        s_r.sound_lr = [[0.05; 8], [0.2; 8]];
        let mut gm = crate::development::basal(false);
        gm.loci[0].neural_cis[1][2] = 16_384;
        gm.loci[0].neural_cis[1][4] = 12_000;
        let mut bm_l = PredictiveForebrain::from_genome(&gm);
        let mut bm_r = PredictiveForebrain::from_genome(&gm);
        bm_l.observe_full_mode(&s_l, [0.0; 4], 0.0, 0.9, 0, 0.03125, crate::SimdMode::Scalar);
        bm_r.observe_full_mode(&s_r, [0.0; 4], 0.0, 0.9, 0, 0.03125, crate::SimdMode::Scalar);
        assert!(bm_l.action_vec[1].abs() > 0.05);
        assert!((bm_l.action_vec[1] + bm_r.action_vec[1]).abs() < 1e-12);
    }

    #[test]
    fn brain_observe_full_split_eta_avx2_0ulp_parity() {
        let mut g = crate::development::basal(false);
        g.loci.push(protocol::GeneLocus {
            innovation: 19,
            weights: [18_000, -12_000, 21_000, -9_000, 15_000, 7_500, -14_000, 11_000],
            neural_cis: [[1, -2, 3, -4, 5, -6, 7, -8], [2, -3, 4, -5, 6, -7, 8, -9]],
            neural_flip_mask: 0x05,
        });
        g.loci.push(protocol::GeneLocus {
            innovation: 27,
            weights: [-9_500, 14_200, -7_100, 16_800, -4_300, 11_900, 8_400, -15_600],
            neural_cis: [[1200, -900, 1400, -600, 800, -1100, 500, -1300], [-700, 1500, -300, 950, -1250, 450, 1050, -850]],
            neural_flip_mask: 0x0A,
        });

        for horizon in [0u8, 2u8, 3u8] {
            g.plan_horizon = horizon;
            let mut b_base = PredictiveForebrain::from_genome(&g);
            for a in 0..N_ACT {
                for j in 0..N_LAT {
                    b_base.w_act[a][j] = ((a * 7 + j * 3) as f32 - 40.0) * 0.012;
                    b_base.elig_act[a][j] = ((a * 5 + j) as f32 - 12.0) * 0.008;
                }
            }
            for i in 0..N_SENS {
                for j in 0..N_LAT {
                    b_base.w_pred[i][j] = ((i * 11 + j * 5) as f32 - 140.0) * 0.003;
                }
            }
            b_base.w_val = [0.25, -0.18, 0.32];

            let mut b_scalar = b_base.clone();
            let mut b_avx2 = b_base;
            let mut s_in = LocalSensoryInput::default();
            for tick in 0..24u64 {
                let t = tick as f64 * 0.21;
                s_in.photons = [
                    0.45 + 0.25 * libm::sin(t),
                    0.72 + 0.18 * libm::cos(t * 1.1),
                    0.65 - 0.1 * libm::sin(t * 0.5),
                    0.51,
                    0.23 + 0.09 * libm::cos(t),
                ];
                for (h, px) in s_in.eye_hexels.iter_mut().enumerate() {
                    *px = (0.35 + 0.2 * libm::sin(t + (h as f64) * 0.27)) as f32;
                }
                for band in 0..8 {
                    s_in.sound_lr[0][band] = 0.03 + 0.015 * libm::cos(t + band as f64 * 0.4);
                    s_in.sound_lr[1][band] = 0.025 + 0.012 * libm::sin(t * 0.8 + band as f64);
                }
                s_in.sound_itd = 0.00015 * libm::sin(t * 1.7);
                s_in.chemicals = [
                    0.25 + 0.08 * libm::sin(t),
                    0.42 - 0.11 * libm::cos(t),
                    0.18 * libm::cos(t * 0.6),
                    0.07,
                ];
                // Alternate reserves and damage so delta_r flips between positive and negative.
                s_in.reserves = if tick % 2 == 0 {
                    (0.68 + 0.12 * libm::sin(t)).clamp(0.0, 1.0)
                } else {
                    (0.32 - 0.08 * libm::cos(t)).clamp(0.0, 1.0)
                };
                s_in.damage = if tick % 3 == 1 { 0.14 } else { 0.02 };
                s_in.contact_force = 0.15 * ((tick % 4) as f64);
                s_in.strain = 0.08 * libm::sin(t * 1.3);

                let p_sc = b_scalar.action_vec;
                let p_av = b_avx2.action_vec;
                let gain = if tick % 5 == 0 { 0.0 } else { 1.35 };
                b_scalar.observe_full_split_eta_mode(
                    &s_in,
                    p_sc,
                    0.06,
                    0.09,
                    gain,
                    horizon,
                    0.03125,
                    crate::SimdMode::Scalar,
                );
                b_avx2.observe_full_split_eta_mode(
                    &s_in,
                    p_av,
                    0.06,
                    0.09,
                    gain,
                    horizon,
                    0.03125,
                    crate::SimdMode::Avx2,
                );

                for i in 0..N_LAT {
                    assert_eq!(b_scalar.z[i].to_bits(), b_avx2.z[i].to_bits(), "h={horizon} z[{i}] tick {tick}");
                    assert_eq!(b_scalar.z_hat[i].to_bits(), b_avx2.z_hat[i].to_bits(), "h={horizon} z_hat[{i}] tick {tick}");
                }
                for i in 0..N_SENS {
                    assert_eq!(b_scalar.s_last[i].to_bits(), b_avx2.s_last[i].to_bits(), "h={horizon} s_last[{i}] tick {tick}");
                    assert_eq!(b_scalar.s_hat[i].to_bits(), b_avx2.s_hat[i].to_bits(), "h={horizon} s_hat[{i}] tick {tick}");
                    assert_eq!(b_scalar.eps[i].to_bits(), b_avx2.eps[i].to_bits(), "h={horizon} eps[{i}] tick {tick}");
                    assert_eq!(b_scalar.b_s[i].to_bits(), b_avx2.b_s[i].to_bits(), "h={horizon} b_s[{i}] tick {tick}");
                    for j in 0..N_LAT {
                        assert_eq!(b_scalar.w_pred[i][j].to_bits(), b_avx2.w_pred[i][j].to_bits(), "h={horizon} w_pred[{i}][{j}] tick {tick}");
                    }
                }
                for a in 0..N_ACT {
                    assert_eq!(b_scalar.action_vec[a].to_bits(), b_avx2.action_vec[a].to_bits(), "h={horizon} action_vec[{a}] tick {tick}");
                    for j in 0..N_LAT {
                        assert_eq!(b_scalar.w_act[a][j].to_bits(), b_avx2.w_act[a][j].to_bits(), "h={horizon} w_act[{a}][{j}] tick {tick}");
                        assert_eq!(b_scalar.elig_act[a][j].to_bits(), b_avx2.elig_act[a][j].to_bits(), "h={horizon} elig_act[{a}][{j}] tick {tick}");
                    }
                    for k in 0..N_AFF {
                        assert_eq!(b_scalar.w_reflex[a][k].to_bits(), b_avx2.w_reflex[a][k].to_bits());
                        assert_eq!(b_scalar.elig_reflex[a][k].to_bits(), b_avx2.elig_reflex[a][k].to_bits());
                    }
                }
                assert_eq!(b_scalar.last_mod_da.to_bits(), b_avx2.last_mod_da.to_bits());
                assert_eq!(b_scalar.last_mod_ne.to_bits(), b_avx2.last_mod_ne.to_bits());
                assert_eq!(b_scalar.last_weight_delta_norm.to_bits(), b_avx2.last_weight_delta_norm.to_bits());
                assert_eq!(b_scalar.predicted.to_bits(), b_avx2.predicted.to_bits());
                assert_eq!(b_scalar.error.to_bits(), b_avx2.error.to_bits());
                assert_eq!(b_scalar.state.to_bits(), b_avx2.state.to_bits());
                assert_eq!(b_scalar.action.to_bits(), b_avx2.action.to_bits());
                assert_eq!(b_scalar.prev_intero.to_bits(), b_avx2.prev_intero.to_bits());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn clamp_x4_matches_vselect_and_scalar_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        #[target_feature(enable = "avx2")]
        unsafe fn check_batch(vals: [f64; 4], lo_s: f64, hi_s: f64) {
            let v = F64x4(_mm256_loadu_pd(vals.as_ptr()));
            let lo = F64x4::splat(lo_s);
            let hi = F64x4::splat(hi_s);
            let got = PredictiveForebrain::clamp_x4(v, lo, hi).to_array();
            let c_hi = F64x4::vselect(v.vgt(hi), hi, v);
            let exp_vsel = F64x4::vselect(c_hi.vlt(lo), lo, c_hi).to_array();
            for i in 0..4 {
                assert_eq!(
                    got[i].to_bits(),
                    exp_vsel[i].to_bits(),
                    "vselect mismatch at lane {i} val={:?} lo={lo_s} hi={hi_s}",
                    vals[i]
                );
                let exp_sc = vals[i].clamp(lo_s, hi_s);
                if vals[i].is_nan() {
                    assert!(got[i].is_nan());
                } else {
                    assert_eq!(
                        got[i].to_bits(),
                        exp_sc.to_bits(),
                        "scalar clamp mismatch at lane {i} val={:?} lo={lo_s} hi={hi_s}",
                        vals[i]
                    );
                }
            }
        }
        unsafe {
            check_batch([f64::NEG_INFINITY, -10.0, -3.5, -0.0], -3.5, 3.5);
            check_batch([0.0, 3.5, 10.0, f64::INFINITY], -3.5, 3.5);
            check_batch([f64::NAN, -2.5, -0.0, 2.5], -2.5, 2.5);
            check_batch([-0.02, 0.0, 0.02, f64::NAN], -0.02, 0.02);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn predict_latent_avx2_sparse_matches_scalar_and_fallback_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let tbl4 = rot_table_x4();

        let check_case = |label: &str, brain: &PredictiveForebrain, a_prev: [f64; N_ACT]| {
            let expected = brain.predict_latent_batched(&brain.z, &a_prev);
            let mut b_avx2 = brain.clone();
            unsafe {
                b_avx2.predict_latent_avx2(&a_prev, tbl4);
            }
            for j in 0..N_LAT {
                if expected[j].is_nan() {
                    assert!(
                        b_avx2.z_hat[j].is_nan(),
                        "{label}: dim {j} expected NaN got {}",
                        b_avx2.z_hat[j]
                    );
                } else {
                    assert_eq!(
                        b_avx2.z_hat[j].to_bits(),
                        expected[j].to_bits(),
                        "{label}: dim {j} bit mismatch avx2={} ({:#018x}) scalar={} ({:#018x})",
                        b_avx2.z_hat[j],
                        b_avx2.z_hat[j].to_bits(),
                        expected[j],
                        expected[j].to_bits()
                    );
                }
            }
        };

        let mut base = PredictiveForebrain::default();
        check_case(
            "neg_zero_all",
            &PredictiveForebrain {
                z: [-0.0; N_LAT],
                ..base.clone()
            },
            [-0.0; N_ACT],
        );
        check_case("pos_zero_all", &base, [0.0; N_ACT]);
        check_case(
            "neg_one_a_neg_zero_z",
            &PredictiveForebrain {
                z: [-0.0; N_LAT],
                ..base.clone()
            },
            [-1.0; N_ACT],
        );

        for j in 0..N_LAT {
            base.z[j] = ((j as f64) - 11.5) * 0.07;
        }
        check_case("mixed_finite", &base, [0.73, -0.41, 0.19, -0.95]);
        check_case("inf_fallback", &base, [1.0, f64::INFINITY, 0.0, 0.0]);
        check_case("nan_fallback", &base, [f64::NAN, 0.5, -0.5, 0.0]);

        let mut custom = base.clone();
        custom.w_eff_mut()[11][2] = 0.625;
        custom.b_z_mut()[5] = -0.17;
        assert!(custom.custom_latent.is_some());
        check_case("custom_latent_fallback", &custom, [0.73, -0.41, 0.19, -0.95]);
    }

    #[test]
    fn predictive_forebrain_serde_roundtrip_preserves_custom_and_default_latent() {
        assert!(
            std::mem::size_of::<PredictiveForebrain>() < 4096,
            "unexpected PredictiveForebrain size {}",
            std::mem::size_of::<PredictiveForebrain>()
        );
        let b_def = PredictiveForebrain::default();
        assert!(b_def.custom_latent.is_none());
        let bytes_def = bincode::serialize(&b_def).expect("serialize default");
        let b_def_back: PredictiveForebrain =
            bincode::deserialize(&bytes_def).expect("deserialize default");
        assert!(b_def_back.custom_latent.is_none());
        for i in 0..N_LAT {
            assert_eq!(b_def_back.b_z()[i].to_bits(), b_def.b_z()[i].to_bits());
            for a in 0..N_ACT {
                assert_eq!(
                    b_def_back.w_eff()[i][a].to_bits(),
                    b_def.w_eff()[i][a].to_bits()
                );
            }
        }
        for b in 0..(N_LAT / 2) {
            assert_eq!(
                b_def_back.rot_theta()[b].to_bits(),
                b_def.rot_theta()[b].to_bits()
            );
        }

        let cpg = SegmentCpg::default();
        let av = [0.1, -0.2, 0.3, -0.4];
        let wire_bytes =
            bincode::serialize(&b_def.as_wire_ref(&cpg, &av)).expect("serialize wire");
        let wire_back: PredictiveForebrainWireOwned =
            bincode::deserialize(&wire_bytes).expect("deserialize wire");
        let (_, fb_wire) = wire_back.into_parts();
        assert!(fb_wire.custom_latent.is_none());

        let mut b_cust = b_def.clone();
        b_cust.b_z_mut()[0] = -0.0;
        b_cust.w_eff_mut()[10][3] = -0.42;
        assert!(b_cust.custom_latent.is_some());
        let bytes_cust = bincode::serialize(&b_cust).expect("serialize custom");
        let b_cust_back: PredictiveForebrain =
            bincode::deserialize(&bytes_cust).expect("deserialize custom");
        assert!(b_cust_back.custom_latent.is_some());
        assert_eq!(b_cust_back.b_z()[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(b_cust_back.w_eff()[10][3].to_bits(), (-0.42f32).to_bits());
    }
}
