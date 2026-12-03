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
use serde::{Deserialize, Serialize};

pub const N_LAT: usize = 24;
pub const N_SENS: usize = 16;
pub const N_ACT: usize = 4;
pub const N_CPG: usize = 8;
/// Number of strictly local afferent channels driving the evolvable sensorimotor reflex matrix.
pub const N_AFF: usize = 8;

/// Project strictly local receptors from `&LocalSensoryInput` into the 16-lane sensory vector `s_t`.
pub fn encode_local_sensory(s: &LocalSensoryInput) -> [f64; N_SENS] {
    let mut quad = [0.0; 4];
    for i in 0..16 {
        let row = i / 4;
        let col = i % 4;
        let q = (row / 2) * 2 + (col / 2);
        quad[q] += f64::from(s.eye_hexels[i]) * 0.25;
    }
    let rms_l = libm::sqrt(s.sound_lr[0].iter().map(|v| v * v).sum::<f64>() / 8.0);
    let rms_r = libm::sqrt(s.sound_lr[1].iter().map(|v| v * v).sum::<f64>() / 8.0);
    [
        s.photons[0].clamp(-1.0, 1.0),
        s.photons[1].clamp(-1.0, 1.0),
        s.photons[2].clamp(-1.0, 1.0),
        s.photons[3].clamp(-1.0, 1.0),
        s.photons[4].clamp(-1.0, 1.0),
        libm::tanh(quad[0]),
        libm::tanh(quad[1]),
        libm::tanh(quad[2]),
        libm::tanh(quad[3]),
        libm::tanh(rms_l),
        libm::tanh(rms_r),
        libm::tanh(s.sound_itd * 5000.0),
        libm::tanh(s.chemicals[0] + s.chemicals[1] + s.chemicals[2] - s.chemicals[3]),
        s.strain.clamp(-1.0, 1.0),
        (2.0 * s.reserves.clamp(0.0, 1.0) - 1.0),
        libm::tanh(s.contact_force - s.damage),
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
        self.amplitude = fast_tanh(2.5 * d);
        self.turn = if turn.is_finite() { turn.clamp(-1.0, 1.0) } else { 0.0 };
        // Exact angle-addition recurrence for `sin(phase - i * phase_lag)`: 1 sin + 1 cos
        // instead of `N_CPG` separate `libm::sin` calls per tick.
        let (mut s, mut c) = (libm::sin(self.phase), libm::cos(self.phase));
        let (sl, cl) = if self.phase_lag == 1.0 {
            (0.8414709848078965_f64, 0.5403023058681398_f64)
        } else {
            (libm::sin(self.phase_lag), libm::cos(self.phase_lag))
        };
        let amp = self.amplitude;
        for out in &mut self.outputs {
            *out = (amp * s).clamp(-1.0, 1.0);
            let next_s = s * cl - c * sl;
            let next_c = c * cl + s * sl;
            s = next_s;
            c = next_c;
        }
    }
}

/// 24-Latent Predictive Forebrain + Modular CPG Controller.
/// Implements exact local predictive coding, 3-factor neuromodulated plasticity,
/// efference-copy reafference cancellation, and sandboxed open-loop `plan_horizon` rollout.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictiveForebrain {
    /// Modular segment CPG coupled to forebrain action commands (offset 0: hot in Phase 5 XPBD).
    pub cpg: SegmentCpg,
    /// Last emitted 4-channel motor/signaling action `[thrust/osc, turn, grip/bite, vocal/chroma]`.
    pub action_vec: [f64; N_ACT],
    /// Legacy-compatible scalar observables (`action`, `predicted`, `error`, `state`).
    pub action: f64,
    pub predicted: f64,
    pub error: f64,
    pub state: f64,
    /// Strictly local passive RC temporal trace of filtered bilateral retinal contrast (zero sign bias).
    #[serde(default)]
    pub optomotor_int: f64,
    /// Evolvable, 3-factor-plastic local sensorimotor reflex matrix `W_reflex` (`4 x 8`) acting on
    /// `[1.0, 1-reserves, lr_light, optomotor_rc, lr_sound, chem, contact-damage, strain]`.
    /// Identically `0.0` at Tick-0 basal founders; evolves strictly from NEAT loci + DA plasticity.
    #[serde(default)]
    pub w_reflex: [[f32; N_AFF]; N_ACT],
    /// Eligibility trace for 3-factor dopamine plasticity on `w_reflex`.
    #[serde(default)]
    pub elig_reflex: [[f32; N_AFF]; N_ACT],
    /// Evolvable external sensory cue valuation weights `[light, chem, contact-damage]` used during
    /// open-loop imagination rollout alongside basal internal ATP homeostasis (`s_sim[14]`).
    /// Identically `[0.0; 3]` in `Default` and at Tick-0 basal founders.
    #[serde(default)]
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
    /// Efference-copy projection weights `W_eff` (`24 x 4`).
    pub w_eff: [[f32; N_ACT]; N_LAT],
    /// Latent bias `b_z`.
    pub b_z: [f64; N_LAT],
    /// 3-factor motor policy readout `W_act` (`4 x 24`) with eligibility trace `elig_act`.
    pub w_act: [[f32; N_LAT]; N_ACT],
    pub elig_act: [[f32; N_LAT]; N_ACT],
    /// Rotation angles for structured orthogonal block-rotation transition matrix `W_trans`.
    pub rot_theta: [f64; N_LAT / 2],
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

impl Default for PredictiveForebrain {
    fn default() -> Self {
        // Multi-frequency orthogonal 2x2 rotation blocks spanning periods ~6..120 ticks.
        let mut rot_theta = [0.0; N_LAT / 2];
        for b in 0..(N_LAT / 2) {
            let period = 6.0 + (b as f64) * 5.2;
            rot_theta[b] = std::f64::consts::TAU / period;
        }
        // Efference-copy matrix `W_eff`: cleanly projects 4 motor channels into latent dims 16..24
        // (and weakly into 0..16) so self-caused sensory motion is cancelled via W_eff * a_{t-1}.
        let mut w_eff = [[0.0f32; N_ACT]; N_LAT];
        for a in 0..N_ACT {
            w_eff[16 + 2 * a][a] = 1.15;
            w_eff[16 + 2 * a + 1][a] = -0.85;
            w_eff[2 * a][a] = 0.25;
        }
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
            w_eff,
            b_z: [0.0; N_LAT],
            w_act,
            elig_act: [[0.0; N_LAT]; N_ACT],
            rot_theta,
            gamma_z: 0.32,
            w_da: 0.65,
            w_ne: 1.0,
            prev_intero: 0.5,
            last_mod_da: 0.0,
            last_mod_ne: 0.0,
            last_weight_delta_norm: 0.0,
            action_vec: [0.0; N_ACT],
            cpg: SegmentCpg::default(),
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
        for blk in 0..(N_LAT / 2) {
            let i0 = 2 * blk;
            let i1 = i0 + 1;
            let (c, s) = tbl[blk];
            let mut v0 = c * z_prev[i0] - s * z_prev[i1] + self.b_z[i0];
            let mut v1 = s * z_prev[i0] + c * z_prev[i1] + self.b_z[i1];
            let prev_blk = (blk + (N_LAT / 2) - 1) % (N_LAT / 2);
            v0 += 0.08 * z_prev[2 * prev_blk];
            v1 += 0.08 * z_prev[2 * prev_blk + 1];
            let e0 = &self.w_eff[i0];
            let e1 = &self.w_eff[i1];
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

    /// Encode sensory prediction error `W_enc * eps` into latent space (multi-scale projections).
    #[inline]
    fn encode_error(eps: &[f64; N_SENS]) -> [f64; N_LAT] {
        let mut enc = [0.0; N_LAT];
        for j in 0..N_LAT {
            let primary = eps[j % N_SENS];
            let secondary = eps[(j * 5 + 3) % N_SENS];
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            enc[j] = fast_tanh(0.95 * primary + 0.35 * sign * secondary);
        }
        enc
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
        self.observe_full_split_eta(
            s_in,
            previous_action,
            eta,
            eta,
            neuromod_gain,
            plan_horizon,
            dt,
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
        let s_t = encode_local_sensory(s_in);

        // 1. Prior latent prediction & sensory prediction.
        let z_hat = self.predict_latent(&self.z, &previous_action);
        let s_hat = self.predict_sensory(&z_hat);

        // 2. Prediction error `eps_t = s_t - s_hat_t`.
        let mut eps = [0.0; N_SENS];
        let mut err_sq = 0.0;
        for i in 0..N_SENS {
            eps[i] = s_t[i] - s_hat[i];
            err_sq += eps[i] * eps[i];
        }
        let eps_norm = libm::sqrt(err_sq / N_SENS as f64);

        // 3. Posterior latent update `z_t = (1 - gamma_z) * z_hat + gamma_z * tanh(W_enc * eps_t)`.
        let enc = Self::encode_error(&eps);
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
        let mut dw_sq = 0.0;
        if eff_pred_eta > 0.0 {
            for i in 0..N_SENS {
                let ei = eps[i];
                let step_i = eff_pred_eta * ei;
                self.b_s[i] = (self.b_s[i] + 0.35 * step_i).clamp(-2.5, 2.5);
                let row = &mut self.w_pred[i];
                for j in 0..N_LAT {
                    let dw = step_i * z_hat[j];
                    dw_sq += dw * dw;
                    row[j] = (f64::from(row[j]) + dw).clamp(-3.5, 3.5) as f32;
                }
            }
        }
        if eff_pol_gate > 0.0 {
            // 3-factor eligibility updates for latent motor policy `w_act` and local reflex matrix
            // `w_reflex`, gated strictly by zero-mean interoceptive dopamine `m_da`.
            // Homeostatic normalization scales strictly with `|m_policy|` so idle ticks with `m_da == 0`
            // never erode evolved heritable reflexes.
            let eta_c = policy_eta.clamp(0.0, 0.25);
            let m_policy = m_da * neuromod_gain.clamp(0.0, 2.0);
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
            let mut acc = 0.0;
            for j in 0..N_LAT {
                acc += f64::from(self.w_act[a][j]) * self.z[j];
            }
            for k in 0..N_AFF {
                acc += f64::from(self.w_reflex[a][k]) * u_aff[k];
            }
            chosen[a] = fast_tanh(acc);
        }

        if plan_horizon > 0 && eps_norm < 0.30 {
            let candidates = [
                chosen,
                [chosen[0].max(0.5), (chosen[1] + 0.35).clamp(-1.0, 1.0), chosen[2], chosen[3]],
                [chosen[0].max(0.5), (chosen[1] - 0.35).clamp(-1.0, 1.0), chosen[2], chosen[3]],
                [-0.5, chosen[1], chosen[2], chosen[3]],
            ];
            let (best_act, best_val, val_0) = self.imagine_rollout_scored(&candidates, plan_horizon);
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
            let discount = libm::pow(0.9, step as f64);
            z_sim = self.predict_latent(&z_sim, cand);
            let s_sim = self.predict_sensory(&z_sim);
            // Basal internal ATP homeostasis (`s_sim[14]`) plus genome-evolved external cue weights.
            let v = s_sim[14]
                + self.w_val[0] * s_sim[0]
                + self.w_val[1] * s_sim[12]
                + self.w_val[2] * s_sim[15];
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

    /// Zero-allocation internal rollout scorer returning `(best_action, best_val, val_0)` for
    /// confidence-gated planning inside `observe_full`.
    fn imagine_rollout_scored(
        &self,
        candidates: &[[f64; N_ACT]],
        horizon: u8,
    ) -> ([f64; N_ACT], f64, f64) {
        let k_steps = usize::from(horizon.min(3));
        if candidates.is_empty() || k_steps == 0 {
            return (self.action_vec, 0.0, 0.0);
        }
        let n_c = candidates.len().min(8);
        let mut vals = [f64::NEG_INFINITY; 8];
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

    /// Mean squared prediction error across all 16 sensory lanes.
    pub fn mse(&self) -> f64 {
        self.eps.iter().map(|e| e * e).sum::<f64>() / N_SENS as f64
    }
}

/// Type alias maintaining clean compatibility with existing `senses::Predictor` callers.
pub type Predictor = PredictiveForebrain;

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut sign_flips = 0usize;
        let mut pos_deltas = 0usize;
        let mut neg_deltas = 0usize;
        let mut slot_mask = 0u8;
        let mut lane_mask = 0u8;
        for t in 1..=4000u64 {
            let r2 = protocol::draw(777, t, 1, 3);
            if (105..=149).contains(&((r2 & 0xFF) as u8)) {
                let mut m = base.clone();
                assert!(crate::development::mutate(&mut m, 777, t, 1, 1.0));
                assert_eq!(crate::development::express(&m), base_expr);
                assert_eq!(crate::development::develop(&m, 1.0, 0.0), base_graph);
                cis_hits += 1;
                for slot in 0..2 {
                    for lane in 0..8 {
                        let c = m.loci[2].neural_cis[slot][lane];
                        let eff = m.loci[2].effective_neural_weight(slot, lane);
                        if c != 0 || m.loci[2].neural_flip_mask != 0 && ((m.loci[2].neural_flip_mask >> (slot * 8 + lane)) & 1) != 0 {
                            slot_mask |= 1 << slot;
                            lane_mask |= 1 << lane;
                            if eff == -8_000 {
                                sign_flips += 1;
                            } else if c > 0 {
                                pos_deltas += 1;
                            } else {
                                neg_deltas += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(cis_hits >= 500, "cis_hits={cis_hits}");
        assert_eq!(slot_mask, 0b11);
        assert_eq!(lane_mask, 0xFF);
        assert!(sign_flips >= 35, "expected ~1/8 exact flips, got {sign_flips}/{cis_hits}");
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
        brain.w_eff[18][1] = 1.15;
        brain.w_eff[19][1] = 0.0;
        brain.w_eff[2][1] = 0.0;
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
}
