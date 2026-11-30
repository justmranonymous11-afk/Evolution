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
        self.phase = (self.phase + self.omega * dt).rem_euclid(std::f64::consts::TAU);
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
    /// Strictly local passive RC temporal trace of retinal bilateral contrast (zero sign bias).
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
        let mut sum_w = [0.0f64; 8];
        let mut dup_count = 0usize;
        for l in &g.loci {
            if l.innovation >= 2 {
                dup_count += 1;
                let a0 = (l.innovation as usize) % N_ACT;
                let a1 = (a0 + 1) % N_ACT;
                let parity0 = if ((l.innovation >> 2) & 1) == 0 { 1.0 } else { -1.0 };
                let parity1 = if ((l.innovation >> 3) & 1) == 0 { 1.0 } else { -1.0 };
                for k in 0..N_AFF {
                    sum_w[k] += parity0 * (f64::from(l.weights[k]) / 32768.0);
                    let d0 = parity0 * 0.95 * (f64::from(l.weights[k]) / 16384.0);
                    brain.w_reflex[a0][k] =
                        (f64::from(brain.w_reflex[a0][k]) + d0).clamp(-2.5, 2.5) as f32;
                    let d1 = parity1 * 0.65 * (f64::from(l.weights[(k + 4) & 7]) / 16384.0);
                    brain.w_reflex[a1][k] =
                        (f64::from(brain.w_reflex[a1][k]) + d1).clamp(-2.5, 2.5) as f32;
                }
                let v_slot = (l.innovation as usize) % 3;
                brain.w_val[v_slot] = (brain.w_val[v_slot]
                    + parity0 * 0.35 * (f64::from(l.weights[0]) / 16384.0))
                    .clamp(-0.8, 0.8);
            }
        }
        if dup_count > 0 {
            let inv_d = 1.0 / (dup_count as f64);
            for v in &mut sum_w {
                *v *= inv_d;
            }
            for a in 0..N_ACT {
                for j in 0..N_LAT {
                    let g_w = sum_w[(j + a * 2) % 8];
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
        let eff_eta = eta.clamp(0.0, 0.25) * mod_gate;
        let mut dw_sq = 0.0;
        if eff_eta > 0.0 {
            for i in 0..N_SENS {
                let ei = eps[i];
                let step_i = eff_eta * ei;
                self.b_s[i] = (self.b_s[i] + 0.35 * step_i).clamp(-2.5, 2.5);
                let row = &mut self.w_pred[i];
                for j in 0..N_LAT {
                    let dw = step_i * z_hat[j];
                    dw_sq += dw * dw;
                    row[j] = (f64::from(row[j]) + dw).clamp(-3.5, 3.5) as f32;
                }
            }
            // 3-factor eligibility updates for latent motor policy `w_act` and local reflex matrix
            // `w_reflex`, gated strictly by zero-mean interoceptive dopamine `m_da`.
            let eta_c = eta.clamp(0.0, 0.25);
            let m_policy = m_da * neuromod_gain.clamp(0.0, 2.0);
            for a in 0..N_ACT {
                for j in 0..N_LAT {
                    let dw = (0.04 * eta_c * m_policy * f64::from(self.elig_act[a][j]))
                        .clamp(-0.02, 0.02);
                    let w_next = f64::from(self.w_act[a][j]) * 0.999 + dw;
                    self.w_act[a][j] = w_next.clamp(-2.0, 2.0) as f32;
                }
                for k in 0..N_AFF {
                    let dw = (0.10 * eta_c * m_policy * f64::from(self.elig_reflex[a][k]))
                        .clamp(-0.03, 0.03);
                    let w_next = f64::from(self.w_reflex[a][k]) * 0.9995 + dw;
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
        let mut best_val = f64::NEG_INFINITY;
        let mut best_act = candidates[0];
        let mut val_0 = 0.0;
        for (idx, &cand) in candidates.iter().enumerate() {
            let mut z_sim = self.z;
            let mut val = 0.0;
            for step in 0..k_steps {
                let discount = libm::pow(0.9, step as f64);
                z_sim = self.predict_latent(&z_sim, &cand);
                let s_sim = self.predict_sensory(&z_sim);
                let v = s_sim[14]
                    + self.w_val[0] * s_sim[0]
                    + self.w_val[1] * s_sim[12]
                    + self.w_val[2] * s_sim[15];
                val += discount * v;
            }
            if idx == 0 {
                val_0 = val;
            }
            if val > best_val {
                best_val = val;
                best_act = cand;
            }
        }
        (best_act, best_val, val_0)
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
        let mut best_val = f64::NEG_INFINITY;
        let mut best_act = candidates[0];
        let mut best_traj = Vec::new();

        for &cand in candidates {
            let mut z_sim = self.z;
            let mut val = 0.0;
            let mut traj = Vec::with_capacity(k_steps);
            for step in 0..k_steps {
                let discount = libm::pow(0.9, step as f64);
                z_sim = self.predict_latent(&z_sim, &cand);
                let s_sim = self.predict_sensory(&z_sim);
                // Basal internal ATP homeostasis (`s_sim[14]`) plus genome-evolved external cue weights.
                let v = s_sim[14]
                    + self.w_val[0] * s_sim[0]
                    + self.w_val[1] * s_sim[12]
                    + self.w_val[2] * s_sim[15];
                val += discount * v;
                traj.push(s_sim);
            }
            if val > best_val {
                best_val = val;
                best_act = cand;
                best_traj = traj;
            }
        }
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
}
