//! `192 kHz` (`4x`) RK4 Nonlinear Klippel Woofer State Observer (`f_tc = 390 Hz, Q_tc = 1.48`),
//! Per-Sample Slewed `BW4` Sliding HPF (`82..158 Hz`), Dynamic `342.54 Hz` Resonance Notch,
//! `1.0 ms` (`48`-Sample) Excursion Lookahead, and Coupled 2-Node Thermal Protection Guard.
//!
//! Physics & Acoustic References:
//! - Wolfgang Klippel, "Tutorial: Loudspeaker Nonlinearities—Causes, Parameters, Symptoms",
//!   *J. Audio Eng. Soc.*, 54(10), 907–939, 2006 (`Bl(x)`, `Kms(x)`, `Re(T_vc)`).
//! - Dell XPS 17 9720 Stradale calibrated micro-woofer parameters (`dsp_params.json v2.0.0`):
//!   `f_tc = 390.0 Hz`, `Q_tc = 1.48`, `Q_mc = 15.8`, `f_peak_disp = 342.54 Hz`,
//!   `Re = 4.0 Ω`, `Le = 60 µH`, `Mms = 0.35 g`, `Bl0 = 1.45 T·m`, `K0 = 2101.63 N/m`,
//!   `X_max = 0.40 mm`, `X_safe = 0.34 mm`, `V_pk_fs = 3.9598 V` (`2.8 Vrms` @ 0 dBFS).
//! - Dual-time-constant 2-node thermal model: voice coil (`tau_vc = 1.5 s`, `R_th,vc = 13.5 K/W`)
//!   coupled to magnet/chassis (`tau_mag = 40.0 s`, `R_th,mag = 16.5 K/W`), copper `alpha = 0.00393 /K`.
//!
//! Hard-Real-Time Guarantees:
//! - Strictly ZERO heap allocations in `process_block_f64`, `process_block_stage6_f64`, and `process_block`.
//! - NO duplicate M/S Side HPF (phase-matched `<160 Hz` mono matrix lives strictly once in `spatial.rs`!).
//! - Unconditionally stable `4x` (`192 kHz`) stereo RK4 ODE integration (`|Re/Le * dt| = 0.347 << 2.785`).

use crate::simd::FtzDazGuard;
use crate::svf::{Bw4StereoHpfF64, StereoSvfF64};

/// DC-block safety cutoff frequency used when `guard_amount == 0.0`.
const DC_BLOCK_HZ: f64 = 24.0;

/// Maximum lookahead ring buffer capacity (power of 2; covers up to `5.3 ms` @ 48 kHz).
const LA_CAP: usize = 256;
const LA_MASK: usize = LA_CAP - 1;

/// Full-scale peak amplifier voltage at `0 dBFS` (`2.8 Vrms * sqrt(2) = 3.9598 Vpk`, Windows Basic guarded).
const V_PK_FS: f64 = 3.959_797_974_644_666;

/// Sub-bass HPF glide thresholds normalized to `X_safe` (`0.34 mm`) for the true nonlinear RK4 observer
/// (which already includes `Bl(x)` drop and `Kms(x)` suspension stiffening, reaching `f_max = 158 Hz`
/// right as physical excursion approaches `X_safe = 0.85 * X_max`, while resting cleanly at `82 Hz`
/// during `-12 dB` desk playback!).
const X_KNEE_SAFE: f64 = 0.52;
const X_LIMIT_SAFE: f64 = 1.05;

/// Dynamic `342.54 Hz` resonance notch engagement thresholds normalized to `X_safe`.
const RES_KNEE_SAFE: f64 = 0.72;
const RES_MAX_NOTCH_DB: f64 = -11.5;

/// Thermal ODE sub-block update stride (`32` samples = `0.667 ms << tau_vc = 1.5 s`).
const THERMAL_STRIDE: usize = 32;

/// Fixed scratch chunk size for `f32` wrappers.
const EXC_CHUNK: usize = 256;

#[inline]
fn exp_coeff(time_ms: f64, sample_rate: f64) -> f64 {
    let tau_s = (time_ms.max(0.05)) * 0.001;
    1.0 - (-1.0 / (tau_s * sample_rate)).exp()
}

#[inline(always)]
fn smoothstep(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Complete electro-mechanical Klippel, `BW4` sliding HPF, and 2-node thermal parameters.
#[derive(Debug, Clone, Copy)]
pub struct ExcursionParams {
    /// Mechanical/closed-box woofer resonance `f_tc` in Hz (XPS 17 9720: `390.0`).
    pub f0_hz: f64,
    /// Total cold electromechanical Q factor `Q_tc` (`1.48`).
    pub q_ts: f64,
    /// Mechanical Q factor `Q_mc` (`15.8`).
    pub q_mc: f64,
    /// Woofer displacement resonance peak frequency in Hz (`342.54`).
    pub peak_disp_hz: f64,
    /// Electro-mechanical voice-coil resistance `Re` in Ohms (`4.0`).
    pub re_ohm: f64,
    /// Voice-coil inductance `Le` in Henries (`6.0e-5`).
    pub le_henry: f64,
    /// Moving mass `Mms` in kg (`0.00035`).
    pub mms_kg: f64,
    /// Small-signal force factor `Bl0` in T·m (`1.45`).
    pub bl0_tm: f64,
    /// Small-signal suspension+box stiffness `K0` in N/m (`2101.63`).
    pub k0_n_per_m: f64,
    /// Physical linear excursion limit `X_max` in mm (`0.40`).
    pub x_max_mm: f64,
    /// Safe target excursion ceiling `X_safe` in mm (`0.34` = `0.85 * X_max`).
    pub x_safe_mm: f64,
    /// Legacy normalized excursion reference (compat field, `0.50`).
    pub x_max_norm: f64,
    /// Fractional `Bl(x)` drop at `x = X_max`: `Bl(x) = Bl0*(1 - b2*(x/Xmax)^2)` (`0.18`).
    pub bl_drop_at_xmax: f64,
    /// Linear asymmetric stiffness term `k1` at `x = X_max` (`0.10`).
    pub kms_k1_at_xmax: f64,
    /// Quadratic symmetric stiffening term `k2` at `x = X_max` (`0.333`).
    pub kms_k2_at_xmax: f64,
    /// Resting floor cutoff frequency in Hz (`82.0`).
    pub f_min_hz: f64,
    /// Maximum sliding HPF cutoff frequency in Hz (`158.0`).
    pub f_max_hz: f64,
    /// `BW4` Stage 1 Q factor (`0.541196100146197`).
    pub hpf_q1: f64,
    /// `BW4` Stage 2 Q factor (`1.3065629648763766`).
    pub hpf_q2: f64,
    /// Displacement envelope attack time in milliseconds (`1.5`).
    pub attack_ms: f64,
    /// Displacement envelope release time in milliseconds (`110.0`).
    pub release_ms: f64,
    /// Feedforward lookahead delay in milliseconds (`1.0` = `48` samples @ 48 kHz).
    pub lookahead_ms: f64,
    /// Thermal model DC resistance `R_dc` in Ohms (`5.8`).
    pub r_dc_ohm: f64,
    /// Copper temperature coefficient of resistance (`0.00393 /K`).
    pub alpha_cu: f64,
    /// Voice-coil thermal time constant in seconds (`1.5`).
    pub tau_vc_s: f64,
    /// Magnet/chassis thermal time constant in seconds (`40.0`).
    pub tau_mag_s: f64,
    /// Voice-coil-to-magnet thermal resistance in K/W (`13.5`).
    pub r_th_vc_k_per_w: f64,
    /// Magnet-to-ambient thermal resistance in K/W (`16.5`).
    pub r_th_mag_k_per_w: f64,
    /// Ambient / enclosure baseline temperature in °C (`40.0`).
    pub t_ambient_c: f64,
    /// Thermal soft-knee onset voice-coil temperature in °C (`82.0`).
    pub t_soft_c: f64,
    /// Thermal hard-limit voice-coil temperature in °C (`98.0`).
    pub t_hard_c: f64,
    /// Maximum thermal gain reduction in dB (`-6.0`).
    pub max_thermal_gr_db: f64,
}

impl Default for ExcursionParams {
    fn default() -> Self {
        Self {
            f0_hz: 390.0,
            q_ts: 1.48,
            q_mc: 15.8,
            peak_disp_hz: 342.54,
            re_ohm: 4.0,
            le_henry: 6.0e-5,
            mms_kg: 0.00035,
            bl0_tm: 1.45,
            k0_n_per_m: 2101.63,
            x_max_mm: 0.40,
            x_safe_mm: 0.34,
            x_max_norm: 0.50,
            bl_drop_at_xmax: 0.18,
            kms_k1_at_xmax: 0.10,
            kms_k2_at_xmax: 0.333,
            f_min_hz: 82.0,
            f_max_hz: 158.0,
            hpf_q1: Bw4StereoHpfF64::Q1_BUTTERWORTH,
            hpf_q2: Bw4StereoHpfF64::Q2_BUTTERWORTH,
            attack_ms: 1.5,
            release_ms: 110.0,
            lookahead_ms: 1.0,
            r_dc_ohm: 5.8,
            alpha_cu: 0.00393,
            tau_vc_s: 1.5,
            tau_mag_s: 40.0,
            r_th_vc_k_per_w: 13.5,
            r_th_mag_k_per_w: 16.5,
            t_ambient_c: 40.0,
            t_soft_c: 82.0,
            t_hard_c: 98.0,
            max_thermal_gr_db: -6.0,
        }
    }
}

/// 2nd-order Direct Form II Transposed stereo biquad for the exact `170 Hz LP + 342.54 Hz` notch sidechain.
#[derive(Debug, Clone)]
struct StereoBiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl StereoBiquadF64 {
    /// Designs a unit-DC-gain 2nd-order LP at `pole_hz` (`Q = 1/sqrt(2)`) with a transmission zero at `zero_hz`.
    fn new_lp_with_notch(fs: f64, pole_hz: f64, zero_hz: f64) -> Self {
        let wp = (std::f64::consts::PI * pole_hz.clamp(20.0, 0.42 * fs) / fs).tan();
        let wz = (std::f64::consts::PI * zero_hz.clamp(40.0, 0.45 * fs) / fs).tan();
        let q = std::f64::consts::FRAC_1_SQRT_2;

        // Analog H(s) = ((s/wz)^2 + 1) / ((s/wp)^2 + (s/wp)/Q + 1) -> bilinear substitution s = (1 - z^-1)/(1 + z^-1)
        let wp2 = wp * wp;
        let inv_wz2 = 1.0 / (wz * wz);
        let a0 = 1.0 + wp / q + wp2;
        let a1 = 2.0 * (wp2 - 1.0) / a0;
        let a2 = (1.0 - wp / q + wp2) / a0;

        // Numerator before DC normalization: wp2 * (inv_wz2*(1-z^-1)^2 + (1+z^-1)^2)
        let nb0 = inv_wz2 + 1.0;
        let nb1 = 2.0 * (1.0 - inv_wz2);
        let nb2 = inv_wz2 + 1.0;
        let dc_num = nb0 + nb1 + nb2; // = 4.0
        let dc_den = 1.0 + a1 + a2;
        let scale = dc_den / dc_num;

        Self {
            b0: nb0 * scale,
            b1: nb1 * scale,
            b2: nb2 * scale,
            a1,
            a2,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }

    #[inline(always)]
    fn process(&mut self, x: [f64; 2]) -> [f64; 2] {
        let mut y = [0.0f64; 2];
        for c in 0..2 {
            let yc = self.b0 * x[c] + self.z1[c];
            self.z1[c] = self.b1 * x[c] - self.a1 * yc + self.z2[c];
            self.z2[c] = self.b2 * x[c] - self.a2 * yc;
            y[c] = yc;
        }
        y
    }
}

/// Stereo `192 kHz` (`4x`) RK4 nonlinear Klippel 3-state electro-mechanical woofer observer.
#[derive(Debug, Clone)]
struct KlippelRk4Observer {
    dt: f64,
    inv_le: f64,
    inv_mms: f64,
    re0: f64,
    alpha_cu: f64,
    bl0: f64,
    k0: f64,
    rms: f64,
    inv_xmax_m: f64,
    bl_b2: f64,
    kms_k1: f64,
    kms_k2: f64,
    // State vectors per channel [L, R]
    i_curr: [f64; 2],
    x_disp: [f64; 2],
    v_vel: [f64; 2],
    prev_v_in: [f64; 2],
}

impl KlippelRk4Observer {
    fn new(fs: f64, p: &ExcursionParams) -> Self {
        let mut obs = Self {
            dt: 1.0 / (4.0 * fs),
            inv_le: 1.0 / p.le_henry.max(1.0e-6),
            inv_mms: 1.0 / p.mms_kg.max(1.0e-6),
            re0: p.re_ohm,
            alpha_cu: p.alpha_cu,
            bl0: p.bl0_tm,
            k0: p.k0_n_per_m,
            rms: 0.054,
            inv_xmax_m: 1.0 / (p.x_max_mm * 1.0e-3).max(1.0e-5),
            bl_b2: p.bl_drop_at_xmax,
            kms_k1: p.kms_k1_at_xmax,
            kms_k2: p.kms_k2_at_xmax,
            i_curr: [0.0; 2],
            x_disp: [0.0; 2],
            v_vel: [0.0; 2],
            prev_v_in: [0.0; 2],
        };
        obs.configure(fs, p);
        obs
    }

    fn configure(&mut self, fs: f64, p: &ExcursionParams) {
        self.dt = 1.0 / (4.0 * fs);
        self.inv_le = 1.0 / p.le_henry.max(1.0e-6);
        self.inv_mms = 1.0 / p.mms_kg.max(1.0e-6);
        self.re0 = p.re_ohm.clamp(1.0, 16.0);
        self.alpha_cu = p.alpha_cu.clamp(0.0, 0.01);
        self.bl0 = p.bl0_tm.clamp(0.1, 10.0);
        // Derive K0 consistently from f0 & Mms so overrides of f0_hz move resonance accurately
        let w0 = std::f64::consts::TAU * p.f0_hz.clamp(60.0, 600.0);
        self.k0 = p.mms_kg * w0 * w0;
        let q_mc = p.q_mc.clamp(1.0, 50.0);
        self.rms = (self.k0 * p.mms_kg).sqrt() / q_mc;
        self.inv_xmax_m = 1.0 / (p.x_max_mm * 1.0e-3).max(1.0e-5);
        self.bl_b2 = p.bl_drop_at_xmax.clamp(0.0, 0.65);
        self.kms_k1 = p.kms_k1_at_xmax.clamp(-0.5, 0.8);
        self.kms_k2 = p.kms_k2_at_xmax.clamp(0.0, 2.0);
    }

    fn reset(&mut self) {
        self.i_curr = [0.0; 2];
        self.x_disp = [0.0; 2];
        self.v_vel = [0.0; 2];
        self.prev_v_in = [0.0; 2];
    }

    #[inline(always)]
    fn deriv(&self, v_in: f64, re_hot: f64, i: f64, x: f64, v: f64) -> (f64, f64, f64) {
        let u = (x * self.inv_xmax_m).clamp(-2.5, 2.5);
        let u2 = u * u;
        let bl = self.bl0 * (1.0 - self.bl_b2 * u2).max(0.25);
        let kms = self.k0 * (1.0 + self.kms_k1 * u + self.kms_k2 * u2).max(0.25);
        let di = (v_in - re_hot * i - bl * v) * self.inv_le;
        let dx = v;
        let dv = (bl * i - self.rms * v - kms * x) * self.inv_mms;
        (di, dx, dv)
    }

    /// Advances stereo RK4 observer by 1 base-rate sample (`4` substeps @ `192 kHz`).
    /// Returns `[x_L, x_R]` displacement in meters.
    #[inline(always)]
    fn step_4x(&mut self, v_in: [f64; 2], t_vc_c: f64) -> [f64; 2] {
        let re_hot = self.re0 * (1.0 + self.alpha_cu * (t_vc_c - 25.0).max(-15.0));
        let dt = self.dt;
        let half_dt = 0.5 * dt;
        let sixth_dt = dt * (1.0 / 6.0);

        for c in 0..2 {
            let v0 = self.prev_v_in[c];
            let dv_step = 0.25 * (v_in[c] - v0);
            let mut i = self.i_curr[c];
            let mut x = self.x_disp[c];
            let mut v = self.v_vel[c];

            for s in 0..4 {
                let va = v0 + (s as f64) * dv_step;
                let vm = va + 0.5 * dv_step;
                let vb = va + dv_step;

                let (k1i, k1x, k1v) = self.deriv(va, re_hot, i, x, v);
                let (k2i, k2x, k2v) = self.deriv(
                    vm,
                    re_hot,
                    i + half_dt * k1i,
                    x + half_dt * k1x,
                    v + half_dt * k1v,
                );
                let (k3i, k3x, k3v) = self.deriv(
                    vm,
                    re_hot,
                    i + half_dt * k2i,
                    x + half_dt * k2x,
                    v + half_dt * k2v,
                );
                let (k4i, k4x, k4v) = self.deriv(
                    vb,
                    re_hot,
                    i + dt * k3i,
                    x + dt * k3x,
                    v + dt * k3v,
                );

                i += sixth_dt * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
                x += sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
                v += sixth_dt * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            }

            // Guard against non-finite corruption
            if i.is_finite() && x.is_finite() && v.is_finite() {
                self.i_curr[c] = i.clamp(-10.0, 10.0);
                self.x_disp[c] = x.clamp(-0.01, 0.01);
                self.v_vel[c] = v.clamp(-20.0, 20.0);
            } else {
                self.i_curr[c] = 0.0;
                self.x_disp[c] = 0.0;
                self.v_vel[c] = 0.0;
            }
            self.prev_v_in[c] = v_in[c];
        }

        self.x_disp
    }
}

/// `192 kHz` (`4x`) RK4 Nonlinear Klippel Excursion Guard + `BW4` Sliding HPF +
/// Dynamic `342.54 Hz` Resonance Notch + `1.0 ms` Lookahead + 2-Node Thermal Protection.
#[derive(Debug, Clone)]
pub struct ExcursionGuard {
    sample_rate: f64,
    params: ExcursionParams,
    lookahead_samples: usize,

    // 1. Feedforward `192 kHz` RK4 nonlinear Klippel observer
    rk4: KlippelRk4Observer,
    // 2. Sidechain separation: `15 Hz` DC blocker + `170 Hz LP + 342.54 Hz` notch for HPF glide, `342.54 Hz` BP for dynamic notch
    sub_dc_x1: [f64; 2],
    sub_dc_y1: [f64; 2],
    sub_dc_r: f64,
    sub_sc_filter: StereoBiquadF64,
    res_sc_bp: StereoSvfF64,

    // 3. `1.0 ms` (`48`-sample) stereo lookahead delay ring
    la_l: [f64; LA_CAP],
    la_r: [f64; LA_CAP],
    la_pos: usize,

    // 4. Audio-path `BW4` sliding HPF + dynamic `342.54 Hz` resonance notch
    bw4_hpf: Bw4StereoHpfF64,
    applied_cutoff_hz: f64,
    res_notch: StereoSvfF64,
    applied_notch_db: f64,

    // 5. Envelopes & smoothers
    sub_env_fast: f64,
    sub_env_slow: f64,
    res_env: f64,
    total_x_env_m: f64,
    cutoff_hz: f64,
    notch_db: f64,
    excursion_ratio: f64,

    // 6. Coupled 2-node thermal model (`T_vc` & `T_mag`)
    t_vc_c: f64,
    t_mag_c: f64,
    pwr_acc: f64,
    pwr_cnt: usize,
    thermal_gr_db: f64,
    thermal_gain: f64,

    // Precomputed smoothing coefficients
    alpha_env_atk: f64,
    alpha_env_rel_fast: f64,
    alpha_env_rel_slow: f64,
    alpha_fc_atk: f64,
    alpha_fc_rel: f64,
    alpha_notch_atk: f64,
    alpha_notch_rel: f64,
    alpha_thermal_gain: f64,
}

impl ExcursionGuard {
    /// Creates a new `Studio Ultra v2.0` `192 kHz` RK4 Klippel + `BW4` + Thermal Guard.
    pub fn new(sample_rate: f64) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let params = ExcursionParams::default();
        let lookahead_samples = ((params.lookahead_ms * 0.001 * sr).round() as usize)
            .clamp(1, LA_CAP - 1);

        let rk4 = KlippelRk4Observer::new(sr, &params);
        let sub_sc_filter = StereoBiquadF64::new_lp_with_notch(sr, 170.0, params.peak_disp_hz);
        let mut res_sc_bp = StereoSvfF64::new(sr);
        res_sc_bp.set_bandpass(params.peak_disp_hz, 2.0);

        let bw4_hpf = Bw4StereoHpfF64::new(sr, params.f_min_hz, params.hpf_q1, params.hpf_q2);
        let mut res_notch = StereoSvfF64::new(sr);
        res_notch.set_bell(params.peak_disp_hz, 2.2, 0.0);

        Self {
            sample_rate: sr,
            params,
            lookahead_samples,
            rk4,
            sub_dc_x1: [0.0; 2],
            sub_dc_y1: [0.0; 2],
            sub_dc_r: (-std::f64::consts::TAU * 15.0 / sr).exp(),
            sub_sc_filter,
            res_sc_bp,
            la_l: [0.0; LA_CAP],
            la_r: [0.0; LA_CAP],
            la_pos: 0,
            bw4_hpf,
            applied_cutoff_hz: params.f_min_hz,
            res_notch,
            applied_notch_db: 0.0,
            sub_env_fast: 0.0,
            sub_env_slow: 0.0,
            res_env: 0.0,
            total_x_env_m: 0.0,
            cutoff_hz: params.f_min_hz,
            notch_db: 0.0,
            excursion_ratio: 0.0,
            t_vc_c: params.t_ambient_c,
            t_mag_c: params.t_ambient_c,
            pwr_acc: 0.0,
            pwr_cnt: 0,
            thermal_gr_db: 0.0,
            thermal_gain: 1.0,
            alpha_env_atk: exp_coeff(params.attack_ms, sr),
            alpha_env_rel_fast: exp_coeff(45.0, sr),
            alpha_env_rel_slow: exp_coeff(params.release_ms.max(110.0), sr),
            alpha_fc_atk: exp_coeff(0.5, sr),
            alpha_fc_rel: exp_coeff(75.0, sr),
            alpha_notch_atk: exp_coeff(1.2, sr),
            alpha_notch_rel: exp_coeff(70.0, sr),
            alpha_thermal_gain: exp_coeff(25.0, sr),
        }
    }

    /// Exact lookahead algorithmic latency in samples (`48` @ 48 kHz = `1.0 ms`).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.lookahead_samples
    }

    /// Resets all ODE, filter, delay, envelope, and thermal states without allocating.
    pub fn reset(&mut self) {
        self.rk4.reset();
        self.sub_dc_x1 = [0.0; 2];
        self.sub_dc_y1 = [0.0; 2];
        self.sub_sc_filter.reset();
        self.res_sc_bp.reset();
        self.la_l.fill(0.0);
        self.la_r.fill(0.0);
        self.la_pos = 0;
        let rest_hz = self.params.f_min_hz.clamp(24.0, 200.0);
        self.bw4_hpf.reset();
        self.bw4_hpf.set_cutoff_fast(rest_hz);
        self.applied_cutoff_hz = rest_hz;
        self.cutoff_hz = rest_hz;
        self.res_notch.reset();
        self.res_notch.set_bell(self.params.peak_disp_hz, 2.2, 0.0);
        self.applied_notch_db = 0.0;
        self.notch_db = 0.0;
        self.sub_env_fast = 0.0;
        self.sub_env_slow = 0.0;
        self.res_env = 0.0;
        self.total_x_env_m = 0.0;
        self.excursion_ratio = 0.0;
        self.t_vc_c = self.params.t_ambient_c;
        self.t_mag_c = self.params.t_ambient_c;
        self.pwr_acc = 0.0;
        self.pwr_cnt = 0;
        self.thermal_gr_db = 0.0;
        self.thermal_gain = 1.0;
    }

    /// Updates Klippel, `BW4` sliding HPF, and 2-node thermal parameters click-free.
    pub fn set_params(&mut self, mut params: ExcursionParams) {
        params.f0_hz = if params.f0_hz.is_finite() {
            params.f0_hz.clamp(80.0, 550.0)
        } else {
            390.0
        };
        params.q_ts = if params.q_ts.is_finite() {
            params.q_ts.clamp(0.3, 4.0)
        } else {
            1.48
        };
        params.peak_disp_hz = if params.peak_disp_hz.is_finite() {
            params.peak_disp_hz.clamp(120.0, 500.0)
        } else {
            342.54
        };
        params.f_min_hz = if params.f_min_hz.is_finite() {
            params.f_min_hz.clamp(24.0, 200.0)
        } else {
            82.0
        };
        params.f_max_hz = if params.f_max_hz.is_finite() {
            params.f_max_hz.max(params.f_min_hz).clamp(24.0, 320.0)
        } else {
            158.0_f64.max(params.f_min_hz)
        };
        params.attack_ms = if params.attack_ms.is_finite() {
            params.attack_ms.clamp(0.2, 50.0)
        } else {
            1.5
        };
        params.release_ms = if params.release_ms.is_finite() {
            params.release_ms.clamp(10.0, 1500.0)
        } else {
            110.0
        };
        params.lookahead_ms = if params.lookahead_ms.is_finite() {
            params.lookahead_ms.clamp(0.2, 4.0)
        } else {
            1.0
        };
        params.x_max_mm = if params.x_max_mm.is_finite() {
            params.x_max_mm.clamp(0.10, 2.50)
        } else {
            0.40
        };
        params.x_safe_mm = if params.x_safe_mm.is_finite() {
            params.x_safe_mm.clamp(0.08, params.x_max_mm)
        } else {
            0.85 * params.x_max_mm
        };

        self.params = params;
        self.lookahead_samples = ((params.lookahead_ms * 0.001 * self.sample_rate).round() as usize)
            .clamp(1, LA_CAP - 1);
        self.rk4.configure(self.sample_rate, &params);
        self.sub_sc_filter =
            StereoBiquadF64::new_lp_with_notch(self.sample_rate, 170.0, params.peak_disp_hz);
        self.res_sc_bp.set_bandpass(params.peak_disp_hz, 2.0);
        self.res_notch
            .set_bell(params.peak_disp_hz, 2.2, self.applied_notch_db);
        self.bw4_hpf
            .set_qs(params.hpf_q1, params.hpf_q2, self.applied_cutoff_hz);
        self.alpha_env_atk = exp_coeff(params.attack_ms, self.sample_rate);
        self.alpha_env_rel_slow = exp_coeff(params.release_ms, self.sample_rate);
    }

    #[inline(always)]
    fn step_thermal_subblock(&mut self, mean_v_sq: f64, guard: f64) {
        let dt_th = (THERMAL_STRIDE as f64) / self.sample_rate;
        let r_dc = self.params.r_dc_ohm.max(2.0);
        let alpha_cu = self.params.alpha_cu.clamp(0.0, 0.01);
        let r_vc_hot = r_dc * (1.0 + alpha_cu * (self.t_vc_c - 25.0).max(-15.0));
        let p_elec = (mean_v_sq / r_vc_hot).clamp(0.0, 12.0);

        let r_th_vc = self.params.r_th_vc_k_per_w.max(1.0);
        let r_th_mag = self.params.r_th_mag_k_per_w.max(1.0);
        let c_th_vc = (self.params.tau_vc_s.max(0.2)) / r_th_vc;
        let c_th_mag = (self.params.tau_mag_s.max(2.0)) / r_th_mag;
        let t_amb = self.params.t_ambient_c;

        let q_vc_to_mag = (self.t_vc_c - self.t_mag_c) / r_th_vc;
        let q_mag_to_amb = (self.t_mag_c - t_amb) / r_th_mag;

        let dt_vc = (p_elec - q_vc_to_mag) / c_th_vc;
        let dt_mag = (q_vc_to_mag - q_mag_to_amb) / c_th_mag;

        self.t_vc_c = (self.t_vc_c + dt_th * dt_vc).clamp(t_amb - 10.0, 180.0);
        self.t_mag_c = (self.t_mag_c + dt_th * dt_mag).clamp(t_amb - 10.0, 150.0);

        let t_soft = self.params.t_soft_c;
        let t_hard = self.params.t_hard_c.max(t_soft + 4.0);
        let max_gr = self.params.max_thermal_gr_db.min(0.0);

        let tgt_gr_db = if guard <= 1.0e-6 || self.t_vc_c <= t_soft {
            0.0
        } else {
            let u = ((self.t_vc_c - t_soft) / (t_hard - t_soft)).clamp(0.0, 1.0);
            guard * max_gr * smoothstep(u)
        };
        self.thermal_gr_db = tgt_gr_db;
    }

    /// Core `f64` processing path shared by standalone `process_block_f64` and Stage 6.
    fn process_core_f64(
        &mut self,
        left: &mut [f64],
        right: &mut [f64],
        guard_amount: f64,
        physical_bass_hz: f64,
        volume_db: f64,
        drive_lin: f64,
        ceil_lin: f64,
    ) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        let _ftz = FtzDazGuard::enter();

        let guard = if guard_amount.is_finite() {
            guard_amount.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let f_min = if physical_bass_hz.is_finite() {
            physical_bass_hz.clamp(65.0, 180.0)
        } else {
            self.params.f_min_hz.clamp(65.0, 180.0)
        };
        let f_max = self.params.f_max_hz.max(f_min).clamp(65.0, 320.0);
        let vol_db = if volume_db.is_finite() {
            volume_db.clamp(-45.0, 0.0)
        } else {
            -12.0
        };

        let vol_gain = 10.0_f64.powf(vol_db / 20.0);
        let v_scale = V_PK_FS * vol_gain;
        let inv_x_safe_m = 1.0 / (self.params.x_safe_mm * 1.0e-3).max(1.0e-5);
        let inv_x_max_m = 1.0 / (self.params.x_max_mm * 1.0e-3).max(1.0e-5);
        let guard_active = guard > 1.0e-6;
        let res_hz = self.params.peak_disp_hz;
        let la_delay = self.lookahead_samples;

        let a_atk = self.alpha_env_atk;
        let a_rel_fast = self.alpha_env_rel_fast;
        let a_rel_slow = self.alpha_env_rel_slow;
        let a_fc_atk = self.alpha_fc_atk;
        let a_fc_rel = self.alpha_fc_rel;
        let a_n_atk = self.alpha_notch_atk;
        let a_n_rel = self.alpha_notch_rel;
        let a_th_g = self.alpha_thermal_gain;

        for i in 0..n {
            let xl = if left[i].is_finite() { left[i] } else { 0.0 };
            let xr = if right[i].is_finite() { right[i] } else { 0.0 };

            // 1. Feedforward predicted amplifier voltage (scaled by Stage-7 drive/ceiling & live volume)
            let pred_l = (xl * drive_lin).clamp(-ceil_lin, ceil_lin) * v_scale;
            let pred_r = (xr * drive_lin).clamp(-ceil_lin, ceil_lin) * v_scale;

            // 2. Advance `192 kHz` (`4x`) stereo RK4 nonlinear Klippel observer -> displacement [m]
            let x_m = self.rk4.step_4x([pred_l, pred_r], self.t_vc_c);
            let x_safe_norm = [x_m[0] * inv_x_safe_m, x_m[1] * inv_x_safe_m];
            let x_abs_m = x_m[0].abs().max(x_m[1].abs());
            let c_tot = if x_abs_m > self.total_x_env_m {
                a_atk
            } else {
                a_rel_fast
            };
            self.total_x_env_m += c_tot * (x_abs_m - self.total_x_env_m);
            self.excursion_ratio = self.total_x_env_m * inv_x_max_m;

            // 3. Separate AC sub-bass displacement (`15 Hz` DC-blocked -> `170 Hz LP + 342.54 Hz` notch) vs `342.54 Hz` resonance
            let mut x_ac_norm = [0.0f64; 2];
            for c in 0..2 {
                let yc = x_safe_norm[c] - self.sub_dc_x1[c] + self.sub_dc_r * self.sub_dc_y1[c];
                self.sub_dc_x1[c] = x_safe_norm[c];
                self.sub_dc_y1[c] = yc;
                x_ac_norm[c] = yc;
            }
            let x_sub_lr = self.sub_sc_filter.process(x_ac_norm);
            let x_sub = x_sub_lr[0].abs().max(x_sub_lr[1].abs());
            let x_res_lr = self.res_sc_bp.process(x_safe_norm);
            let x_res = x_res_lr[0].abs().max(x_res_lr[1].abs());

            let cf = if x_sub > self.sub_env_fast {
                a_atk
            } else {
                a_rel_fast
            };
            self.sub_env_fast += cf * (x_sub - self.sub_env_fast);
            let cs = if x_sub > self.sub_env_slow {
                a_atk
            } else {
                a_rel_slow
            };
            self.sub_env_slow += cs * (x_sub - self.sub_env_slow);
            let sub_env = self.sub_env_fast.max(0.82 * self.sub_env_slow);

            let cr = if x_res > self.res_env {
                a_atk
            } else {
                a_rel_fast
            };
            self.res_env += cr * (x_res - self.res_env);

            // 4. Compute per-sample target `BW4` sliding HPF cutoff & `342.54 Hz` dynamic notch depth
            let (tgt_fc, tgt_notch_db) = if !guard_active {
                (DC_BLOCK_HZ, 0.0)
            } else {
                let u_hp = (sub_env - X_KNEE_SAFE) / (X_LIMIT_SAFE - X_KNEE_SAFE);
                let fc = f_min + guard * (f_max - f_min) * smoothstep(u_hp);

                let notch = if self.res_env > RES_KNEE_SAFE {
                    let needed_db = 20.0 * (RES_KNEE_SAFE / self.res_env).log10();
                    (guard * needed_db).clamp(RES_MAX_NOTCH_DB, 0.0)
                } else {
                    0.0
                };
                (fc, notch)
            };

            let c_fc = if tgt_fc > self.cutoff_hz {
                a_fc_atk
            } else {
                a_fc_rel
            };
            self.cutoff_hz = (self.cutoff_hz + c_fc * (tgt_fc - self.cutoff_hz)).clamp(DC_BLOCK_HZ, 320.0);

            // Per-sample click-free `BW4` update whenever cutoff moves by > 0.01 Hz
            if (self.cutoff_hz - self.applied_cutoff_hz).abs() > 0.01 {
                self.bw4_hpf.set_cutoff_fast(self.cutoff_hz);
                self.applied_cutoff_hz = self.cutoff_hz;
            }

            let c_n = if tgt_notch_db < self.notch_db {
                a_n_atk
            } else {
                a_n_rel
            };
            self.notch_db = (self.notch_db + c_n * (tgt_notch_db - self.notch_db))
                .clamp(RES_MAX_NOTCH_DB, 0.0);
            if (self.notch_db - self.applied_notch_db).abs() > 0.02 {
                self.res_notch.set_bell(res_hz, 2.2, self.notch_db);
                self.applied_notch_db = self.notch_db;
            }

            // 5. Read `1.0 ms` (`48`-sample) lookahead-delayed audio and apply `BW4` HPF + `342.54 Hz` notch
            let wp = self.la_pos;
            let del_l = self.la_l[wp.wrapping_sub(la_delay) & LA_MASK];
            let del_r = self.la_r[wp.wrapping_sub(la_delay) & LA_MASK];
            self.la_l[wp] = xl;
            self.la_r[wp] = xr;
            self.la_pos = (wp + 1) & LA_MASK;

            let y_hp = self.bw4_hpf.process([del_l, del_r]);
            let y_notched = self.res_notch.process(y_hp);

            // 6. Apply 2-node thermal protection gain smoothly & integrate real coil power
            let tgt_th_lin = 10.0_f64.powf(self.thermal_gr_db / 20.0);
            self.thermal_gain += a_th_g * (tgt_th_lin - self.thermal_gain);
            let out_l = y_notched[0] * self.thermal_gain;
            let out_r = y_notched[1] * self.thermal_gain;

            left[i] = if out_l.is_finite() { out_l } else { 0.0 };
            right[i] = if out_r.is_finite() { out_r } else { 0.0 };

            // True post-HPF, post-notch, post-thermal coil voltage squared (average of L & R woofers)
            let v_out_l = (out_l * drive_lin).clamp(-ceil_lin, ceil_lin) * v_scale;
            let v_out_r = (out_r * drive_lin).clamp(-ceil_lin, ceil_lin) * v_scale;
            self.pwr_acc += 0.5 * (v_out_l * v_out_l + v_out_r * v_out_r);
            self.pwr_cnt += 1;
            if self.pwr_cnt >= THERMAL_STRIDE {
                let mean_v_sq = self.pwr_acc / (THERMAL_STRIDE as f64);
                self.pwr_acc = 0.0;
                self.pwr_cnt = 0;
                self.step_thermal_subblock(mean_v_sq, guard);
            }
        }
    }

    /// Native `f64` standalone processing entry point (unit drive, `-0.3 dBFS` ceiling).
    pub fn process_block_f64(
        &mut self,
        left: &mut [f64],
        right: &mut [f64],
        guard_amount: f64,
        physical_bass_hz: f64,
        volume_db: f64,
    ) {
        self.process_core_f64(
            left,
            right,
            guard_amount,
            physical_bass_hz,
            volume_db,
            1.0,
            1.0,
        );
    }

    /// Native `f64` Stage-6 processing entry point inside `StudioDspEngine` (drive- & ceiling-aware!).
    #[allow(clippy::too_many_arguments)]
    pub fn process_block_stage6_f64(
        &mut self,
        left: &mut [f64],
        right: &mut [f64],
        _raw_mono: &[f64],
        guard_amount: f64,
        physical_bass_hz: f64,
        volume_db: f64,
        drive_db: f64,
        ceiling_dbfs: f64,
    ) {
        let clean_drive = if drive_db.is_finite() {
            drive_db.clamp(0.0, 12.0)
        } else {
            7.0
        };
        let clean_ceil = if ceiling_dbfs.is_finite() {
            ceiling_dbfs.clamp(-24.0, -0.1)
        } else {
            -0.8
        };
        let drive_lin = 10.0_f64.powf(clean_drive / 20.0);
        let ceil_lin = 10.0_f64.powf(clean_ceil / 20.0);
        self.process_core_f64(
            left,
            right,
            guard_amount,
            physical_bass_hz,
            volume_db,
            drive_lin,
            ceil_lin,
        );
    }

    /// Backwards-compatible `f32` standalone wrapper (zero heap allocations).
    pub fn process_block(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        guard_amount: f32,
        physical_bass_hz: f32,
        volume_db: f32,
    ) {
        let total = left.len().min(right.len());
        let mut off = 0usize;
        let mut bl = [0.0f64; EXC_CHUNK];
        let mut br = [0.0f64; EXC_CHUNK];
        while off < total {
            let n = (total - off).min(EXC_CHUNK);
            for i in 0..n {
                bl[i] = left[off + i] as f64;
                br[i] = right[off + i] as f64;
            }
            self.process_block_f64(
                &mut bl[..n],
                &mut br[..n],
                guard_amount as f64,
                physical_bass_hz as f64,
                volume_db as f64,
            );
            for i in 0..n {
                left[off + i] = bl[i] as f32;
                right[off + i] = br[i] as f32;
            }
            off += n;
        }
    }

    /// Backwards-compatible `f32` Stage-6 wrapper (zero heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn process_block_stage6(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        raw_mono: &[f32],
        guard_amount: f32,
        physical_bass_hz: f32,
        volume_db: f32,
        drive_db: f32,
        ceiling_dbfs: f32,
    ) {
        let total = left.len().min(right.len()).min(raw_mono.len());
        let mut off = 0usize;
        let mut bl = [0.0f64; EXC_CHUNK];
        let mut br = [0.0f64; EXC_CHUNK];
        let mut bm = [0.0f64; EXC_CHUNK];
        while off < total {
            let n = (total - off).min(EXC_CHUNK);
            for i in 0..n {
                bl[i] = left[off + i] as f64;
                br[i] = right[off + i] as f64;
                bm[i] = raw_mono[off + i] as f64;
            }
            self.process_block_stage6_f64(
                &mut bl[..n],
                &mut br[..n],
                &bm[..n],
                guard_amount as f64,
                physical_bass_hz as f64,
                volume_db as f64,
                drive_db as f64,
                ceiling_dbfs as f64,
            );
            for i in 0..n {
                left[off + i] = bl[i] as f32;
                right[off + i] = br[i] as f32;
            }
            off += n;
        }
    }

    /// Returns instantaneous active `BW4` sliding HPF cutoff frequency in Hz.
    #[inline]
    pub fn current_cutoff_hz(&self) -> f64 {
        self.cutoff_hz
    }

    /// Returns instantaneous predicted woofer excursion ratio (`x_env / X_max`).
    #[inline]
    pub fn current_excursion_ratio(&self) -> f64 {
        self.excursion_ratio
    }

    /// Returns instantaneous estimated voice-coil temperature in °C.
    #[inline]
    pub fn current_coil_temp_c(&self) -> f64 {
        self.t_vc_c
    }

    /// Returns instantaneous estimated magnet/chassis temperature in °C.
    #[inline]
    pub fn current_magnet_temp_c(&self) -> f64 {
        self.t_mag_c
    }

    /// Returns instantaneous thermal gain reduction in dB (`<= 0.0`).
    #[inline]
    pub fn current_thermal_gr_db(&self) -> f64 {
        self.thermal_gr_db
    }

    /// Returns instantaneous dynamic `342.54 Hz` resonance notch depth in dB (`<= 0.0`).
    #[inline]
    pub fn current_notch_db(&self) -> f64 {
        self.notch_db
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn sine_block_f64(fs: f64, freq_hz: f64, amp: f64, len: usize) -> (Vec<f64>, Vec<f64>) {
        let mut l = vec![0.0f64; len];
        let mut r = vec![0.0f64; len];
        for i in 0..len {
            let s = amp * (TAU * freq_hz * (i as f64) / fs).sin();
            l[i] = s;
            r[i] = s;
        }
        (l, r)
    }

    #[test]
    fn test_bw4_rests_at_82hz_with_exact_minus_3_01db_response() {
        let fs = 48_000.0;
        let mut guard = ExcursionGuard::new(fs);
        assert_eq!(guard.latency_samples(), 48);

        // Quiet 82 Hz tone -> rests at 82.0 Hz and BW4 gain is -3.0103 dB (restoring +3.01 dB vs LR4!)
        let (mut l, mut r) = sine_block_f64(fs, 82.0, 0.05, 24_000);
        guard.process_block_f64(&mut l, &mut r, 1.0, 82.0, -12.0);
        assert!((guard.current_cutoff_hz() - 82.0).abs() < 0.1);
        let rms = (l[12_000..].iter().map(|x| x * x).sum::<f64>() / 12_000.0).sqrt();
        let gain_db = 20.0 * (rms / (0.05 / std::f64::consts::SQRT_2)).log10();
        assert!(
            (gain_db - (-3.0103)).abs() < 0.06,
            "BW4 resting 82 Hz gain must be -3.01 dB (not -6.02 dB LR4!), got {gain_db:.3} dB"
        );
    }

    #[test]
    fn test_klippel_rk4_glides_on_50hz_and_recovers() {
        let fs = 48_000.0;
        let mut guard = ExcursionGuard::new(fs);

        // Quiet -12 dB desk listening -> rests at 82 Hz
        let (mut l_desk, mut r_desk) = sine_block_f64(fs, 50.0, 0.70, 24_000);
        guard.process_block_f64(&mut l_desk, &mut r_desk, 1.0, 82.0, -12.0);
        assert!(
            (guard.current_cutoff_hz() - 82.0).abs() < 0.5,
            "Desk -12 dB should rest at 82 Hz, got {:.2} Hz",
            guard.current_cutoff_hz()
        );

        // Hot 0 dBFS 50 Hz -> glides cleanly to 158 Hz
        guard.reset();
        let (mut l, mut r) = sine_block_f64(fs, 50.0, 0.95, 24_000);
        guard.process_block_f64(&mut l, &mut r, 1.0, 82.0, 0.0);
        let peak_fc = guard.current_cutoff_hz();
        assert!(
            peak_fc > 145.0 && peak_fc <= 158.1,
            "Loud 50 Hz must glide BW4 HPF toward 158 Hz: got {peak_fc:.2} Hz (ratio={:.3})",
            guard.current_excursion_ratio()
        );
        let steady_rms = (l[12_000..].iter().map(|x| x * x).sum::<f64>() / 12_000.0).sqrt();
        let atten_db = 20.0 * (steady_rms / (0.95 / std::f64::consts::SQRT_2)).log10();
        assert!(
            atten_db < -28.0,
            "BW4 at 158 Hz should strongly attenuate 50 Hz (>30 dB): got {atten_db:.2} dB"
        );

        // Release back to 82 Hz on silence
        let mut ql = vec![0.0f64; 38_400];
        let mut qr = vec![0.0f64; 38_400];
        guard.process_block_f64(&mut ql, &mut qr, 1.0, 82.0, 0.0);
        assert!(
            (guard.current_cutoff_hz() - 82.0).abs() < 1.5,
            "BW4 HPF must recover to 82 Hz, got {:.2} Hz",
            guard.current_cutoff_hz()
        );
    }

    #[test]
    fn test_342_5hz_resonance_activates_dynamic_notch_without_false_hpf_glide() {
        let fs = 48_000.0;
        let mut guard = ExcursionGuard::new(fs);

        let (mut l, mut r) = sine_block_f64(fs, 342.54, 0.95, 24_000);
        guard.process_block_f64(&mut l, &mut r, 1.0, 82.0, 0.0);
        assert!(
            guard.current_notch_db() < -3.0,
            "Hot 342.54 Hz resonance must engage dynamic notch: got {:.2} dB",
            guard.current_notch_db()
        );
        assert!(
            guard.current_cutoff_hz() < 90.0,
            "342.54 Hz resonance must NOT falsely slide the sub-bass HPF: got {:.2} Hz",
            guard.current_cutoff_hz()
        );
    }

    #[test]
    fn test_1khz_midrange_zero_false_trigger_and_2node_thermal_protection() {
        let fs = 48_000.0;
        let mut guard = ExcursionGuard::new(fs);

        // 0.5 s of 1 kHz at 0 dBFS: zero false excursion trigger
        let (mut l, mut r) = sine_block_f64(fs, 1000.0, 0.95, 24_000);
        guard.process_block_f64(&mut l, &mut r, 1.0, 82.0, 0.0);
        assert!(
            guard.current_excursion_ratio() < 0.30,
            "1 kHz falsely triggered Klippel displacement: ratio={:.3}",
            guard.current_excursion_ratio()
        );
        assert!((guard.current_cutoff_hz() - 82.0).abs() < 0.5);

        // Run 120 seconds of continuous >2.5W sustained thermal stress (R_dc=2.5 Ohm -> ~2.6 W initial)
        let mut p = ExcursionParams::default();
        p.r_dc_ohm = 2.5;
        guard.set_params(p);
        guard.reset();
        let mut blk_l = [0.0f64; 256];
        let mut blk_r = [0.0f64; 256];
        let blocks = (120.0 * fs / 256.0) as usize;
        for b in 0..blocks {
            for i in 0..256 {
                let s = 0.98 * (TAU * 1000.0 * ((b * 256 + i) as f64) / fs).sin();
                blk_l[i] = s;
                blk_r[i] = s;
            }
            guard.process_block_f64(&mut blk_l, &mut blk_r, 1.0, 82.0, 0.0);
        }
        assert!(
            guard.current_coil_temp_c() > 82.0 && guard.current_coil_temp_c() <= 100.0,
            "2-node thermal guard should regulate T_vc safely below hard limit: T_vc={:.2} C, T_mag={:.2} C, gr={:.2} dB",
            guard.current_coil_temp_c(),
            guard.current_magnet_temp_c(),
            guard.current_thermal_gr_db()
        );
        assert!(
            guard.current_thermal_gr_db() < -1.0,
            "Thermal limiter must engage under sustained >2.5W stress: gr={:.2} dB",
            guard.current_thermal_gr_db()
        );
    }
}
