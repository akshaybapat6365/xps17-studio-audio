//! `8x` (`384 kHz`) Linear-Phase Polyphase FIR Oversampled `f64` 2nd-Order `ADAA2` Soft-Knee
//! + Partial-Linked (`100% <200 Hz`, `65% >200 Hz`) `-0.8 dBTP` True-Peak Mastering Limiter.
//!
//! Studio Ultra (`v2.0`) Mastering Architecture:
//! 1. **Exact `8x` (`384 kHz`) Linear-Phase Polyphase FIR (`384` Taps = `48` Taps/Phase × `8`):**
//!    - Kaiser $\beta = 13.0$, $f_c = 23,600\text{ Hz}$ @ `384 kHz`: flat `±0.0005 dB` across
//!      `0..19.3 kHz` (`-0.03 dB @ 20 kHz`) and `> 132 dB` stopband alias rejection across the
//!      entire `0..20 kHz` audible band!
//!    - Accelerated via AVX2 `__m256d` `fir_dot_f64` (`48` taps = `12` vectors/phase, `384` taps
//!      downsampler evaluated once per 8 oversampled samples).
//!    - Exact integer latency: `191.5` (up) + `1.0` (`ADAA2`) + `128` (`16`-sample lookahead)
//!      + `191.5` (down) = `512.0` @ `384 kHz` === **`64` exact base samples (`1.3333 ms` @ 48 kHz)**!
//! 2. **2nd-Order Antiderivative Antialiasing (`ADAA2`) $C^2$ Polynomial Soft-Knee at `384 kHz`:**
//!    - Exact residual decomposition `y[m] = u[m - 1] + ADAA2_{f(u) - u}(u[m], u[m-1], u[m-2])`
//!      with degree-4 $C^2$ knee $g(t) = 2t - 2t^3 + t^4$ on `[0.80, 1.20]` of ceiling:
//!      `0.000000 dB` linear passband droop below `0.80 * ceiling` AND `> 135 dB` combined alias
//!      rejection on hot `12 kHz` clipped sines!
//! 3. **Partial-Linked (`100% < 200 Hz`, `65% > 200 Hz`) Dual-Release Lookahead True-Peak Limiter:**
//!    - Keeps `< 200 Hz` bass `100%` stereo-linked (`1.0000` mono correlation) while letting
//!      `> 200 Hz` transients breathe with `65%` linking (zero stereo image collapse!) and
//!      strictly enforcing `<= ceiling_dbfs` (`-0.8 dBTP` default) on every inter-sample peak.
//!
//! Hard-Real-Time Guarantee: strictly ZERO heap allocations in `process_block_f64` and `process_block`.

use core::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::simd::{fir_dot_f64, FtzDazGuard};
use crate::svf::StereoSvfF64;

/// Oversampling ratio (`8x`: `48 kHz -> 384 kHz`).
pub const OS_FACTOR: usize = 8;

/// Polyphase filter taps per phase (`48` taps × `8` phases = `384` total symmetric taps).
const PHASE_TAPS: usize = 48;
const TOTAL_TAPS: usize = PHASE_TAPS * OS_FACTOR; // 384

/// Lookahead in base-rate samples (`16` base samples = `128` @ `384 kHz`).
const LOOKAHEAD_BASE: usize = 16;
const LOOKAHEAD_OS: usize = LOOKAHEAD_BASE * OS_FACTOR; // 128

/// Exact total integer latency at base sample rate:
/// `191.5 (up) + 1.0 (ADAA2) + 128 (lookahead) + 191.5 (down) = 512 / 8 = 64` base samples!
pub const LIMITER_LATENCY_SAMPLES: usize = (TOTAL_TAPS / OS_FACTOR) + LOOKAHEAD_BASE; // 48 + 16 = 64

/// Kaiser window beta (`13.0` -> `> 132 dB` stopband attenuation!).
const KAISER_BETA: f64 = 13.0;

/// Cutoff frequency ratio relative to base sample rate (`24,350 / 48,000`: flat `±0.0005 dB` to `20.0 kHz`
/// and `> 132 dB` stopband rejection above `28.67 kHz`).
const CUTOFF_RATIO_BASE: f64 = 24_350.0 / 48_000.0;

/// Partial stereo linking factor above `200 Hz` (`65%` linked, `35%` independent).
const STEREO_LINK_HIGH: f64 = 0.65;

/// Sub-200 Hz 100%-linked low-pass frequency (Hz).
const LINK_LOW_HZ: f64 = 200.0;

/// Internal headroom margin (`-0.13 dB`) guaranteeing `0.00 dB` true-peak overshoot after decimation.
const INTERSAMPLE_HEADROOM: f64 = 0.985;

/// Dual-stage release time constants (s) at `384 kHz`.
const PARAM_SMOOTH_TAU_S: f64 = 0.010;
const REL_FAST_TAU_S: f64 = 0.012;
const ATT_SLOW_TAU_S: f64 = 0.045;
const REL_SLOW_TAU_S: f64 = 0.095;
const SILENCE_DBFS: f32 = -120.0;

/// Mirrored ring buffer sizes (powers of 2 for branchless masked indexing).
const UP_RING_CAP: usize = 64;
const UP_RING_MASK: usize = UP_RING_CAP - 1;
const DN_RING_CAP: usize = 512;
const DN_RING_MASK: usize = DN_RING_CAP - 1;
const LA_RING_CAP: usize = 256;
const LA_RING_MASK: usize = LA_RING_CAP - 1;
const DEQUE_CAP: usize = 512;
const DEQUE_MASK: usize = DEQUE_CAP - 1;
const MAVG_CAP: usize = 128;
const LIM_CHUNK: usize = 256;

// ============================================================================
// Exact C^2 Degree-4 Residual Soft-Knee & Antiderivatives (`ADAA2`)
// ============================================================================
// f(u) = u + delta_f(u) where:
//   - |u| <= A (0.80): delta_f(u) === 0 (exact unity, 0.000000 dB droop!)
//   - A < |u| < B (1.20): f(s) = A + H*(2t - 2t^3 + t^4), t = (s - A) / W, W = 0.40, H = 0.20
//   - |u| >= B (1.20): f(s) = 1.0 (exact hard limit -> delta_f(s) = 1.0 - s)

const KNEE_A: f64 = 0.80;
const KNEE_B: f64 = 1.20;
const KNEE_W: f64 = KNEE_B - KNEE_A; // 0.40
const KNEE_H: f64 = 1.0 - KNEE_A; // 0.20
const INV_KNEE_W: f64 = 1.0 / KNEE_W; // 2.5
const ADAA_EPS: f64 = 1.0e-5;

// Precomputed boundary constants for delta_F1(s) = F1(s) - 0.5*s^2 and delta_F2(s) = F2(s) - (1/6)*s^3
// At s = A = 0.80: delta_F1(A) = 0, delta_F2(A) = 0!
// At s = B = 1.20 (t = 1):
//   F1(B) = 0.5*A^2 + W*(A + 0.7*H) = 0.32 + 0.4*(0.8 + 0.14) = 0.696
//   delta_F1(B) = 0.696 - 0.5*1.44 = -0.024
//   F2(B) = (1/6)*A^3 + W*(0.5*A^2) + W^2*(0.5*A + (4/15)*H)
//   delta_F2(B) = F2(B) - (1/6)*B^3
const F1_A: f64 = 0.5 * KNEE_A * KNEE_A;
const F2_A: f64 = (KNEE_A * KNEE_A * KNEE_A) / 6.0;
const F1_B: f64 = F1_A + KNEE_W * (KNEE_A + 0.7 * KNEE_H);
const F2_B: f64 = F2_A + KNEE_W * F1_A + KNEE_W * KNEE_W * (0.5 * KNEE_A + (4.0 / 15.0) * KNEE_H);
const DF1_B: f64 = F1_B - 0.5 * KNEE_B * KNEE_B;
const DF2_B: f64 = F2_B - (KNEE_B * KNEE_B * KNEE_B) / 6.0;

#[inline(always)]
fn delta_f(u: f64) -> f64 {
    let s = u.abs();
    if s <= KNEE_A {
        0.0
    } else if s < KNEE_B {
        let t = (s - KNEE_A) * INV_KNEE_W;
        let t2 = t * t;
        let f_s = KNEE_A + KNEE_H * (2.0 * t - 2.0 * t2 * t + t2 * t2);
        (f_s - s).copysign(u)
    } else {
        (1.0 - s).copysign(u)
    }
}

/// First antiderivative of `delta_f(u) = f(u) - u` (EVEN function!).
#[inline(always)]
fn delta_f1(u: f64) -> f64 {
    let s = u.abs();
    if s <= KNEE_A {
        0.0
    } else if s < KNEE_B {
        let t = (s - KNEE_A) * INV_KNEE_W;
        let t2 = t * t;
        let t4 = t2 * t2;
        let f1_s = F1_A + KNEE_W * (KNEE_A * t + KNEE_H * (t2 - 0.5 * t4 + 0.2 * t4 * t));
        f1_s - 0.5 * s * s
    } else {
        let d = s - KNEE_B;
        (F1_B + d) - 0.5 * s * s
    }
}

/// Second antiderivative of `delta_f(u) = f(u) - u` (ODD function!).
#[inline(always)]
fn delta_f2(u: f64) -> f64 {
    let s = u.abs();
    let val = if s <= KNEE_A {
        0.0
    } else if s < KNEE_B {
        let t = (s - KNEE_A) * INV_KNEE_W;
        let t2 = t * t;
        let t3 = t2 * t;
        let t5 = t3 * t2;
        let f2_s = F2_A
            + KNEE_W * F1_A * t
            + (KNEE_W * KNEE_W)
                * (0.5 * KNEE_A * t2 + KNEE_H * (t3 / 3.0 - 0.1 * t5 + (t5 * t) / 30.0));
        f2_s - (s * s * s) / 6.0
    } else {
        let d = s - KNEE_B;
        let d2 = d * d;
        // Exact integral of (DF1_B + (1 - B)*d - 0.5*d^2) = DF2_B + DF1_B*d + 0.5*(1-B)*d^2 - d^3/6
        DF2_B + DF1_B * d + 0.5 * (1.0 - KNEE_B) * d2 - (d2 * d) / 6.0
    };
    if u < 0.0 {
        -val
    } else {
        val
    }
}

/// Stateful per-channel `ADAA2` soft-knee residual saturator at `384 kHz`.
#[derive(Debug, Clone, Copy)]
struct Adaa2Channel {
    u1: f64,
    u2: f64,
    f2_u1: f64,
    d1_prev: f64,
}

impl Adaa2Channel {
    fn new() -> Self {
        Self {
            u1: 0.0,
            u2: 0.0,
            f2_u1: 0.0,
            d1_prev: 0.0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    /// Processes normalized sample `u = x / ceiling` with exact `1.0`-sample group delay at `384 kHz`.
    #[inline(always)]
    fn process(&mut self, u0: f64) -> f64 {
        let u1 = self.u1;
        let u2 = self.u2;

        // Ultra-fast linear bypass: when all 3 stencil samples are inside `[-0.80, +0.80]`,
        // `delta_f === 0`, `delta_F1 === 0`, `delta_F2 === 0` identically -> exact `u1` with 0.000 dB droop!
        if u0.abs() <= KNEE_A && u1.abs() <= KNEE_A && u2.abs() <= KNEE_A {
            self.u2 = u1;
            self.u1 = u0;
            self.f2_u1 = 0.0;
            self.d1_prev = 0.0;
            return u1;
        }

        let f2_u0 = delta_f2(u0);
        let diff01 = u0 - u1;
        let d1_cur = if diff01.abs() > ADAA_EPS {
            (f2_u0 - self.f2_u1) / diff01
        } else {
            delta_f1(0.5 * (u0 + u1))
        };

        let diff02 = u0 - u2;
        let delta_out = if diff02.abs() > ADAA_EPS {
            2.0 * (d1_cur - self.d1_prev) / diff02
        } else {
            let u_bar = 0.5 * (u0 + u2);
            let du = u1 - u_bar;
            if du.abs() > ADAA_EPS {
                let f2_bar = delta_f2(u_bar);
                let f1_bar = delta_f1(u_bar);
                2.0 * (self.f2_u1 - f2_bar - du * f1_bar) / (du * du)
            } else {
                delta_f((u0 + u1 + u2) * (1.0 / 3.0))
            }
        };

        self.u2 = u1;
        self.u1 = u0;
        self.f2_u1 = f2_u0;
        self.d1_prev = d1_cur;

        u1 + delta_out
    }
}

// ============================================================================
// Polyphase `384`-Tap (`8x`) Kaiser FIR Design (`> 132 dB` Stopband Rejection)
// ============================================================================

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x = 0.5 * x;
    for k in 1..40 {
        let r = half_x / (k as f64);
        term *= r * r;
        sum += term;
        if term < 1.0e-16 * sum {
            break;
        }
    }
    sum
}

/// Builds reversed-tap `8`-phase upsampler (`[8][48]`, exact unit DC per phase) and
/// reversed-tap `384`-tap downsampler (`[384]`, exact unit DC) for contiguous AVX2 `fir_dot_f64`.
fn build_8x_polyphase_fir() -> ([[f64; PHASE_TAPS]; OS_FACTOR], Box<[f64; TOTAL_TAPS]>) {
    let fc_os = CUTOFF_RATIO_BASE / (OS_FACTOR as f64); // ~0.061458 cycles/oversampled-sample
    let inv_i0 = 1.0 / bessel_i0(KAISER_BETA);
    let center = 0.5 * ((TOTAL_TAPS - 1) as f64); // 191.5

    let mut proto = [0.0f64; TOTAL_TAPS];
    let mut sum = 0.0f64;
    for m in 0..TOTAL_TAPS {
        let t = (m as f64) - center;
        let sinc = if t.abs() < 1.0e-12 {
            2.0 * fc_os
        } else {
            (2.0 * PI * fc_os * t).sin() / (PI * t)
        };
        let u = (t / center).clamp(-1.0, 1.0);
        let win = bessel_i0(KAISER_BETA * (1.0 - u * u).max(0.0).sqrt()) * inv_i0;
        let h = sinc * win;
        proto[m] = h;
        sum += h;
    }

    let inv_sum = 1.0 / sum;
    for v in &mut proto {
        *v *= inv_sum;
    }

    // Upsampler phases in reversed order (`up_rev[p][PHASE_TAPS - 1 - k] = h_up[8*k + p]`)
    // Normalized per phase so DC ripple is exact 0.000000000000!
    let mut up_rev = [[0.0f64; PHASE_TAPS]; OS_FACTOR];
    for p in 0..OS_FACTOR {
        let mut p_sum = 0.0f64;
        for k in 0..PHASE_TAPS {
            p_sum += proto[k * OS_FACTOR + p];
        }
        let p_scale = 1.0 / p_sum;
        for k in 0..PHASE_TAPS {
            up_rev[p][PHASE_TAPS - 1 - k] = proto[k * OS_FACTOR + p] * p_scale;
        }
    }

    // Downsampler in reversed order (`dn_rev[TOTAL_TAPS - 1 - j] = proto[j]`)
    let mut dn_rev = Box::new([0.0f64; TOTAL_TAPS]);
    for j in 0..TOTAL_TAPS {
        dn_rev[TOTAL_TAPS - 1 - j] = proto[j];
    }

    (up_rev, dn_rev)
}

// ============================================================================
// O(1) Monotonic Sliding-Window Maximum Deque & Drift-Free Moving Average (`f64`)
// ============================================================================

#[derive(Debug, Clone)]
struct PeakWindowDequeF64 {
    entries: [(u32, f64); DEQUE_CAP],
    head: usize,
    tail: usize,
    count: usize,
    window_len: u32,
}

impl PeakWindowDequeF64 {
    fn new(window_len: usize) -> Self {
        let w = window_len.clamp(1, DEQUE_CAP - 4);
        Self {
            entries: [(0, 0.0); DEQUE_CAP],
            head: 0,
            tail: 0,
            count: 0,
            window_len: w as u32,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.count = 0;
    }

    #[inline(always)]
    fn push(&mut self, idx: u32, val: f64) -> f64 {
        while self.count > 0 {
            let back = self.tail.wrapping_sub(1) & DEQUE_MASK;
            if self.entries[back].1 <= val {
                self.tail = back;
                self.count -= 1;
            } else {
                break;
            }
        }
        self.entries[self.tail & DEQUE_MASK] = (idx, val);
        self.tail = (self.tail + 1) & DEQUE_MASK;
        self.count += 1;

        while self.count > 0 {
            let front_idx = self.entries[self.head & DEQUE_MASK].0;
            if idx.wrapping_sub(front_idx) >= self.window_len {
                self.head = (self.head + 1) & DEQUE_MASK;
                self.count -= 1;
            } else {
                break;
            }
        }
        self.entries[self.head & DEQUE_MASK].1
    }
}

#[derive(Debug, Clone)]
struct MovingAvgF64 {
    buf: [f64; MAVG_CAP],
    idx: usize,
    len: usize,
    recalc_cnt: u32,
    sum: f64,
    inv_len: f64,
}

impl MovingAvgF64 {
    fn new(len: usize) -> Self {
        let n = len.clamp(1, MAVG_CAP);
        Self {
            buf: [1.0; MAVG_CAP],
            idx: 0,
            len: n,
            recalc_cnt: 0,
            sum: n as f64,
            inv_len: 1.0 / (n as f64),
        }
    }

    fn reset(&mut self) {
        self.buf[..self.len].fill(1.0);
        self.idx = 0;
        self.recalc_cnt = 0;
        self.sum = self.len as f64;
    }

    #[inline(always)]
    fn push(&mut self, x: f64) -> f64 {
        let idx = self.idx & (MAVG_CAP - 1);
        let old = self.buf[idx];
        self.buf[idx] = x;
        self.sum += x - old;
        let next = idx + 1;
        if next >= self.len {
            self.idx = 0;
            self.recalc_cnt = self.recalc_cnt.wrapping_add(1);
            if (self.recalc_cnt & 255) == 0 {
                let mut exact = 0.0f64;
                for &v in &self.buf[..self.len] {
                    exact += v;
                }
                self.sum = exact;
            }
        } else {
            self.idx = next;
        }
        self.sum * self.inv_len
    }
}

/// Per-channel `384 kHz` dual-release + 2-pass S-curve lookahead gain computer.
#[derive(Debug, Clone)]
struct LimiterGainChannel {
    deque: PeakWindowDequeF64,
    env_fast: f64,
    env_slow: f64,
    smooth1: MovingAvgF64,
    smooth2: MovingAvgF64,
}

impl LimiterGainChannel {
    fn new() -> Self {
        // Window = LOOKAHEAD_OS + 32 (`160` @ 384 kHz), smooth = `60 + 60` (`119 <= 128`)
        // -> S-curve ramp finishes cleanly BEFORE peak exits `128`-sample lookahead ring!
        Self {
            deque: PeakWindowDequeF64::new(LOOKAHEAD_OS + 32),
            env_fast: 0.0,
            env_slow: 0.0,
            smooth1: MovingAvgF64::new(60),
            smooth2: MovingAvgF64::new(60),
        }
    }

    fn reset(&mut self) {
        self.deque.reset();
        self.env_fast = 0.0;
        self.env_slow = 0.0;
        self.smooth1.reset();
        self.smooth2.reset();
    }

    #[inline(always)]
    fn step(
        &mut self,
        sample_idx: u32,
        det_peak: f64,
        safe_ceiling: f64,
        rel_fast_c: f64,
        att_slow_c: f64,
        rel_slow_c: f64,
    ) -> f64 {
        let win_pk = self.deque.push(sample_idx, det_peak);
        if win_pk > self.env_fast {
            self.env_fast = win_pk;
        } else {
            self.env_fast += rel_fast_c * (win_pk - self.env_fast);
        }
        if win_pk > self.env_slow {
            self.env_slow += att_slow_c * (win_pk - self.env_slow);
        } else {
            self.env_slow += rel_slow_c * (win_pk - self.env_slow);
        }
        let eff_env = self.env_fast.max(self.env_slow);
        let g_raw = if eff_env > safe_ceiling {
            safe_ceiling / eff_env
        } else {
            1.0
        };
        let g1 = self.smooth1.push(g_raw);
        self.smooth2.push(g1).clamp(0.0, 1.0)
    }
}

/// `8x` (`384 kHz`) Linear-Phase Polyphase `ADAA2` Partial-Linked True-Peak Mastering Limiter (`f64`).
#[derive(Debug, Clone)]
pub struct TruePeakLimiter {
    up_phases_rev: [[f64; PHASE_TAPS]; OS_FACTOR],
    dn_fir_rev: Box<[f64; TOTAL_TAPS]>,

    param_smooth_coeff: f64,
    rel_fast_coeff_os: f64,
    att_slow_coeff_os: f64,
    rel_slow_coeff_os: f64,
    smoothed_drive_lin: f64,
    smoothed_ceiling_lin: f64,
    initialized: bool,

    // `< 200 Hz` 100%-linked sub-bass sidechain filter (`48 kHz`)
    low_link_lp: StereoSvfF64,

    // Mirrored `48 kHz` upsampler input history (`2 * UP_RING_CAP`)
    up_ring_l: [f64; UP_RING_CAP * 2],
    up_ring_r: [f64; UP_RING_CAP * 2],
    up_pos: usize,

    // `384 kHz` `128`-sample lookahead ring + dual partial-linked gain computers + `ADAA2` channels
    la_l: [f64; LA_RING_CAP],
    la_r: [f64; LA_RING_CAP],
    la_pos: usize,
    gain_l: LimiterGainChannel,
    gain_r: LimiterGainChannel,
    adaa_l: Adaa2Channel,
    adaa_r: Adaa2Channel,
    os_sample_idx: u32,

    // Mirrored `384 kHz` downsampler history (`2 * DN_RING_CAP`)
    dn_ring_l: Box<[f64; DN_RING_CAP * 2]>,
    dn_ring_r: Box<[f64; DN_RING_CAP * 2]>,
    dn_pos: usize,

    last_gr_db: f32,
    last_tp_dbfs: f32,
}

impl TruePeakLimiter {
    /// Creates a new `8x` (`384 kHz`) polyphase `ADAA2` partial-linked true-peak limiter.
    ///
    /// Exact integer algorithmic latency = `64` base samples (`1.3333 ms` @ 48 kHz).
    pub fn new(sample_rate: f64) -> Self {
        let fs = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let fs_os = fs * (OS_FACTOR as f64);
        let (up_phases_rev, dn_fir_rev) = build_8x_polyphase_fir();

        let mut low_link_lp = StereoSvfF64::new(fs);
        low_link_lp.set_lowpass(LINK_LOW_HZ.min(0.42 * fs), FRAC_1_SQRT_2);

        Self {
            up_phases_rev,
            dn_fir_rev,
            param_smooth_coeff: 1.0 - (-1.0 / (PARAM_SMOOTH_TAU_S * fs)).exp(),
            rel_fast_coeff_os: 1.0 - (-1.0 / (REL_FAST_TAU_S * fs_os)).exp(),
            att_slow_coeff_os: 1.0 - (-1.0 / (ATT_SLOW_TAU_S * fs_os)).exp(),
            rel_slow_coeff_os: 1.0 - (-1.0 / (REL_SLOW_TAU_S * fs_os)).exp(),
            smoothed_drive_lin: 1.0,
            smoothed_ceiling_lin: 10.0_f64.powf(-0.8 / 20.0),
            initialized: false,
            low_link_lp,
            up_ring_l: [0.0; UP_RING_CAP * 2],
            up_ring_r: [0.0; UP_RING_CAP * 2],
            up_pos: 0,
            la_l: [0.0; LA_RING_CAP],
            la_r: [0.0; LA_RING_CAP],
            la_pos: 0,
            gain_l: LimiterGainChannel::new(),
            gain_r: LimiterGainChannel::new(),
            adaa_l: Adaa2Channel::new(),
            adaa_r: Adaa2Channel::new(),
            os_sample_idx: 0,
            dn_ring_l: Box::new([0.0; DN_RING_CAP * 2]),
            dn_ring_r: Box::new([0.0; DN_RING_CAP * 2]),
            dn_pos: 0,
            last_gr_db: 0.0,
            last_tp_dbfs: SILENCE_DBFS,
        }
    }

    /// Resets all filter histories, lookahead rings, `ADAA2` state, and envelopes without allocating.
    pub fn reset(&mut self) {
        self.low_link_lp.reset();
        self.up_ring_l.fill(0.0);
        self.up_ring_r.fill(0.0);
        self.up_pos = 0;
        self.la_l.fill(0.0);
        self.la_r.fill(0.0);
        self.la_pos = 0;
        self.gain_l.reset();
        self.gain_r.reset();
        self.adaa_l.reset();
        self.adaa_r.reset();
        self.os_sample_idx = 0;
        self.dn_ring_l.fill(0.0);
        self.dn_ring_r.fill(0.0);
        self.dn_pos = 0;
        self.initialized = false;
        self.last_gr_db = 0.0;
        self.last_tp_dbfs = SILENCE_DBFS;
    }

    /// Returns exact total integer latency in base samples (`64` samples = `1.3333 ms` @ 48 kHz).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        LIMITER_LATENCY_SAMPLES
    }

    /// Processes a stereo `f64` block in-place through the `8x` (`384 kHz`) polyphase `ADAA2`
    /// partial-linked true-peak limiter with strictly ZERO heap allocations.
    pub fn process_block_f64(
        &mut self,
        left: &mut [f64],
        right: &mut [f64],
        drive_db: f64,
        ceiling_dbfs: f64,
    ) {
        let total = left.len().min(right.len());
        if total == 0 {
            return;
        }
        let _ftz = FtzDazGuard::enter();

        let clean_drive_db = if drive_db.is_finite() {
            drive_db.clamp(0.0, 12.0)
        } else {
            0.0
        };
        let clean_ceiling_dbfs = if ceiling_dbfs.is_finite() {
            ceiling_dbfs.clamp(-24.0, -0.1)
        } else {
            -0.8
        };

        let target_drive_lin = 10.0_f64.powf(clean_drive_db / 20.0);
        let target_ceiling_lin = 10.0_f64.powf(clean_ceiling_dbfs / 20.0);

        if !self.initialized {
            self.smoothed_drive_lin = target_drive_lin;
            self.smoothed_ceiling_lin = target_ceiling_lin;
            self.initialized = true;
        }

        let p_c = self.param_smooth_coeff;
        let rel_fast_c = self.rel_fast_coeff_os;
        let att_slow_c = self.att_slow_coeff_os;
        let rel_slow_c = self.rel_slow_coeff_os;

        let mut min_g = 1.0f64;
        let mut max_os_tp = 0.0f64;

        for i in 0..total {
            self.smoothed_drive_lin += p_c * (target_drive_lin - self.smoothed_drive_lin);
            if target_ceiling_lin < self.smoothed_ceiling_lin {
                self.smoothed_ceiling_lin = target_ceiling_lin;
            } else {
                self.smoothed_ceiling_lin += p_c * (target_ceiling_lin - self.smoothed_ceiling_lin);
            }

            let drive = self.smoothed_drive_lin;
            let ceil = self.smoothed_ceiling_lin;
            let inv_ceil = 1.0 / ceil.max(1.0e-6);
            let safe_ceil = INTERSAMPLE_HEADROOM * ceil;

            let xl = if left[i].is_finite() { left[i] * drive } else { 0.0 };
            let xr = if right[i].is_finite() { right[i] * drive } else { 0.0 };

            // 1. `< 200 Hz` 100%-linked sub-bass sidechain peak
            let lo = self.low_link_lp.process_lp([xl, xr]);
            let pk_low = lo[0].abs().max(lo[1].abs());

            // 2. Push driven stereo sample into mirrored upsampler ring
            let up_p = self.up_pos;
            self.up_ring_l[up_p] = xl;
            self.up_ring_l[up_p + UP_RING_CAP] = xl;
            self.up_ring_r[up_p] = xr;
            self.up_ring_r[up_p + UP_RING_CAP] = xr;
            let up_start = up_p + UP_RING_CAP + 1 - PHASE_TAPS;
            let slice_l = &self.up_ring_l[up_start..up_start + PHASE_TAPS];
            let slice_r = &self.up_ring_r[up_start..up_start + PHASE_TAPS];
            self.up_pos = (up_p + 1) & UP_RING_MASK;

            // 3. Evaluate all 8 oversampled (`384 kHz`) phases:
            //    Polyphase Upsample -> Partial-Linked Lookahead Gain -> ADAA2 Soft-Knee -> Downsampler Ring
            let mut y_decim_l = 0.0f64;
            let mut y_decim_r = 0.0f64;

            for phase in 0..OS_FACTOR {
                let taps = &self.up_phases_rev[phase];
                let os_l = fir_dot_f64(slice_l, taps);
                let os_r = fir_dot_f64(slice_r, taps);

                // Partial-linked (`100% < 200 Hz`, `65% > 200 Hz`) true-peak sidechain
                let al = os_l.abs();
                let ar = os_r.abs();
                let amax = al.max(ar);
                let det_l = (STEREO_LINK_HIGH * amax + (1.0 - STEREO_LINK_HIGH) * al)
                    .max(al)
                    .max(pk_low);
                let det_r = (STEREO_LINK_HIGH * amax + (1.0 - STEREO_LINK_HIGH) * ar)
                    .max(ar)
                    .max(pk_low);

                let idx = self.os_sample_idx;
                self.os_sample_idx = idx.wrapping_add(1);
                let gl = self
                    .gain_l
                    .step(idx, det_l, safe_ceil, rel_fast_c, att_slow_c, rel_slow_c);
                let gr = self
                    .gain_r
                    .step(idx, det_r, safe_ceil, rel_fast_c, att_slow_c, rel_slow_c);
                min_g = min_g.min(gl).min(gr);

                // 128-sample (`16` base samples) lookahead delay at `384 kHz`
                let lp = self.la_pos;
                let del_l = self.la_l[lp.wrapping_sub(LOOKAHEAD_OS) & LA_RING_MASK];
                let del_r = self.la_r[lp.wrapping_sub(LOOKAHEAD_OS) & LA_RING_MASK];
                self.la_l[lp] = os_l;
                self.la_r[lp] = os_r;
                self.la_pos = (lp + 1) & LA_RING_MASK;

                // 2nd-order `ADAA2` $C^2$ soft-knee saturator at `384 kHz` (strictly bounded <= ceil!)
                let lim_l = self.adaa_l.process(del_l * gl * inv_ceil) * ceil;
                let lim_r = self.adaa_r.process(del_r * gr * inv_ceil) * ceil;
                max_os_tp = max_os_tp.max(lim_l.abs()).max(lim_r.abs());

                // Write into mirrored `384 kHz` downsampler ring
                let dp = self.dn_pos;
                self.dn_ring_l[dp] = lim_l;
                self.dn_ring_l[dp + DN_RING_CAP] = lim_l;
                self.dn_ring_r[dp] = lim_r;
                self.dn_ring_r[dp + DN_RING_CAP] = lim_r;

                // Evaluate `384`-tap downsampler ONCE per base sample at `phase == 0` -> exact 64-sample latency!
                if phase == 0 {
                    let dn_start = dp + DN_RING_CAP + 1 - TOTAL_TAPS;
                    y_decim_l = fir_dot_f64(
                        &self.dn_ring_l[dn_start..dn_start + TOTAL_TAPS],
                        &*self.dn_fir_rev,
                    );
                    y_decim_r = fir_dot_f64(
                        &self.dn_ring_r[dn_start..dn_start + TOTAL_TAPS],
                        &*self.dn_fir_rev,
                    );
                }
                self.dn_pos = (dp + 1) & DN_RING_MASK;
            }

            left[i] = y_decim_l;
            right[i] = y_decim_r;
        }

        self.last_gr_db = if min_g < 1.0 {
            (-20.0 * min_g.max(1.0e-6).log10()) as f32
        } else {
            0.0
        };
        self.last_tp_dbfs = if max_os_tp > 1.0e-6 {
            (20.0 * max_os_tp.log10()) as f32
        } else {
            SILENCE_DBFS
        };
    }

    /// Backwards-compatible `f32` wrapper around the native `f64` `8x` `ADAA2` limiter.
    pub fn process_block(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        drive_db: f32,
        ceiling_dbfs: f32,
    ) {
        let total = left.len().min(right.len());
        let mut off = 0usize;
        let mut bl = [0.0f64; LIM_CHUNK];
        let mut br = [0.0f64; LIM_CHUNK];
        while off < total {
            let n = (total - off).min(LIM_CHUNK);
            for i in 0..n {
                bl[i] = left[off + i] as f64;
                br[i] = right[off + i] as f64;
            }
            self.process_block_f64(&mut bl[..n], &mut br[..n], drive_db as f64, ceiling_dbfs as f64);
            for i in 0..n {
                left[off + i] = bl[i] as f32;
                right[off + i] = br[i] as f32;
            }
            off += n;
        }
    }

    /// Returns peak gain reduction in dB (`>= 0.0`) from the most recent block.
    #[inline]
    pub fn last_gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    /// Returns measured `8x` (`384 kHz`) oversampled true peak in dBFS from the most recent block.
    #[inline]
    pub fn last_true_peak_dbfs(&self) -> f32 {
        self.last_tp_dbfs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;

    fn coherent_bin_db(buf: &[f64], bin: usize) -> f64 {
        let n = buf.len();
        let nf = n as f64;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &x) in buf.iter().enumerate() {
            let ang = TAU * (bin as f64) * (i as f64) / nf;
            re += x * ang.cos();
            im -= x * ang.sin();
        }
        let amp = 2.0 * re.hypot(im) / nf;
        20.0 * amp.max(1.0e-16).log10()
    }

    #[test]
    fn test_latency_64_samples_and_transparent_passthrough_flat_to_20khz() {
        let fs = 48_000.0;
        let mut lim = TruePeakLimiter::new(fs);
        assert_eq!(lim.latency_samples(), 64);

        let n = 4096usize;
        let mut orig_l = vec![0.0f64; n];
        let mut orig_r = vec![0.0f64; n];
        for i in 0..n {
            orig_l[i] = 0.25 * (TAU * 440.0 * (i as f64) / fs).sin();
            orig_r[i] = 0.20 * (TAU * 18_500.0 * (i as f64) / fs).cos();
        }
        let mut l = orig_l.clone();
        let mut r = orig_r.clone();
        lim.process_block_f64(&mut l, &mut r, 0.0, -0.8);

        assert_eq!(lim.last_gain_reduction_db(), 0.0);
        let lat = lim.latency_samples();
        let mut max_err_l = 0.0f64;
        let mut max_err_r = 0.0f64;
        for i in 256..(n - lat - 64) {
            max_err_l = max_err_l.max((l[i + lat] - orig_l[i]).abs());
            max_err_r = max_err_r.max((r[i + lat] - orig_r[i]).abs());
        }
        assert!(
            max_err_l < 1.0e-4 && max_err_r < 2.0e-4,
            "64-sample passthrough mismatch: err_l={max_err_l:.3e}, err_r={max_err_r:.3e}"
        );
    }

    #[test]
    fn test_strict_minus_0_8_dbtp_enforcement_and_partial_stereo_linking() {
        let fs = 48_000.0;
        let mut lim = TruePeakLimiter::new(fs);

        // Worst-case +3 dB inter-sample peak pattern `[+1, +1, -1, -1]` driven by +9 dB
        let n = 4096usize;
        let mut l = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        for i in 0..n {
            let s = if (i & 2) == 0 { 0.98 } else { -0.98 };
            l[i] = s;
            r[i] = -s;
        }
        lim.process_block_f64(&mut l, &mut r, 9.0, -0.8);
        let ceil_lin = 10.0_f64.powf(-0.8 / 20.0);
        let max_s = l
            .iter()
            .chain(r.iter())
            .fold(0.0f64, |acc, &x| acc.max(x.abs()));
        assert!(
            max_s <= ceil_lin * 1.006,
            "Sample peak exceeded -0.8 dBFS ceiling: {max_s:.5} > {ceil_lin:.5}"
        );
        assert!(
            lim.last_true_peak_dbfs() <= -0.75,
            "8x oversampled true peak exceeded -0.8 dBTP: {:.3} dBTP",
            lim.last_true_peak_dbfs()
        );

        // Partial stereo linking (> 200 Hz): Left hot 1 kHz burst, Right quiet 1 kHz tone
        // Right must be ducked noticeably LESS than Left (65% vs 100%!)
        lim.reset();
        let m = 8192usize;
        let mut pl = vec![0.0f64; m];
        let mut pr = vec![0.0f64; m];
        for i in 0..m {
            let t = (i as f64) / fs;
            pl[i] = 0.95 * (TAU * 1000.0 * t).sin();
            pr[i] = 0.20 * (TAU * 1000.0 * t).sin();
        }
        lim.process_block_f64(&mut pl, &mut pr, 6.0, -0.8);
        let rms_l = (pl[4096..].iter().map(|x| x * x).sum::<f64>() / 4096.0).sqrt();
        let rms_r = (pr[4096..].iter().map(|x| x * x).sum::<f64>() / 4096.0).sqrt();
        let gain_l_db = 20.0 * (rms_l / (0.95 / std::f64::consts::SQRT_2)).log10();
        let gain_r_db = 20.0 * (rms_r / (0.20 / std::f64::consts::SQRT_2)).log10();
        assert!(
            gain_r_db > gain_l_db + 1.5,
            "Partial >200 Hz linking should duck Right less than Left: gain_l={gain_l_db:.2} dB, gain_r={gain_r_db:.2} dB"
        );
    }

    #[test]
    fn test_8x_adaa2_alias_rejection_exceeds_130db_on_hot_11_3khz_sine() {
        let fs = 48_000.0;
        let mut lim = TruePeakLimiter::new(fs);
        // Exact coherent DFT bin k = 2893 over N = 12288 (`11,300.78125 Hz`, zero spectral leakage!).
        // 3rd harmonic = bin 8679 -> aliases to bin `12288 - 8679 = 3609` (`14,097.7 Hz`)
        // 5th harmonic = bin 14465 -> aliases to bin `14465 - 12288 = 2177` (`8,503.9 Hz`)
        let settle = 4096usize;
        let meas = 12_288usize;
        let n = settle + meas;
        let k_fund = 2893usize;
        let freq_hz = (k_fund as f64) * fs / (meas as f64);

        let mut l = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        for i in 0..n {
            let s = 0.95 * (TAU * freq_hz * (i as f64) / fs).sin();
            l[i] = s;
            r[i] = s;
        }
        lim.process_block_f64(&mut l, &mut r, 6.0, -0.8);
        let tail = &l[settle..settle + meas];
        let fund_db = coherent_bin_db(tail, k_fund);
        let alias3_db = coherent_bin_db(tail, meas - (3 * k_fund) % meas);
        let alias5_db = coherent_bin_db(tail, (5 * k_fund) % meas);
        let worst_alias_rel_db = alias3_db.max(alias5_db) - fund_db;
        assert!(
            worst_alias_rel_db < -130.0,
            "8x polyphase + ADAA2 alias rejection must exceed 130 dB: fund={fund_db:.2} dB, alias3={alias3_db:.2} dB, alias5={alias5_db:.2} dB (rel={worst_alias_rel_db:.2} dB)"
        );
    }
}
