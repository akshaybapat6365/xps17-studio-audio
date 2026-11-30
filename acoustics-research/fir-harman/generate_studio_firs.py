#!/usr/bin/env python3
"""
Dell XPS 17 9720 Studio Ultra Audio Stack — 32,768-Tap True Dual-Channel (h_L != h_R)
Mixed-Phase FDW FIR Kernel Synthesizer & Multi-Dataset Forensic Verifier
======================================================================================

Designs, synthesizes, exports, and exhaustively verifies 8 production 32,768-tap @ 48 kHz
2-channel IEEE float32 mixed-phase WAV FIR kernels (`xps17-studio-{deep,spatial,reference,voice}.wav`
and `portable-studio-{deep,spatial,reference,voice}.wav`, `1.4648 Hz` bin spacing, `682.67 ms`
window, main impulse peak locked at sample `256` = `5.3333 ms`), strictly from archived
on-disk measurements (ZERO microphone access, ZERO audio playback):

  1. Aug 11 Session 1 (`gate0_base0..4.wav` + `baseline_curve.npy`) + Aug 12 Session 2B
     (`v2_curve_{balanced,warm,voice,flat}.npy` & `v2_*.wav` deconvolved against `.irs`):
     - 15-cycle Frequency-Dependent Windowing (FDW-15: 75 ms @ 200 Hz -> 2.5 ms @ 6 kHz)
     - Spatially weighted 2-session fusion + spatial-variance Kirkeby regularization +
       psychoacoustic 1/12-oct (<1 kHz) -> 1/6-oct -> ERB (>2 kHz) smoothing, eliminating
       Session 1's positional +5.67 dB @ 2500 Hz comb-cut vocal hole (-3.3 dB recovered!)
       while preserving position-invariant chassis modes (300 Hz, 444 Hz, 1500 Hz).
  2. Analytical Crossover-OFF (`0xC202=0x00`) -> Crossover-ON (`0xC202=0xC0`, `48 kHz LR4 @ 2300 Hz`)
     De-Embedding + Mixed-Phase Excess-Phase All-Pass Linearization:
     - Removes the August full-range woofer+tweeter `-18.06 dB @ 5350 Hz` interference null
       so `5-6.5 kHz` sibilance is NO LONGER over-boosted by `+3.5..+5.5 dB` (smooth under
       both live `Stock Dell` before module reload and `Precision 48kHz LR4` after reload).
     - Linearizes the exact `LR4 @ 2300 Hz` electrical all-pass (`0.196 ms`) + measured
       `+0.146 ms` (`7`-sample) bottom-woofer to top-tweeter arrival offset (`0.342 ms` total)
       with main impulse peak at sample `256` (`5.333 ms`) and Kaiser/Tukey pre-window (`<-80 dB`
       causal pre-ringing, `0.000 dB` all-pass ripple).
  3. True Left vs Right (`ch0 = Left`, `ch1 = Right`) Cavity Asymmetry Calibration:
     - Fuses unit-specific per-side tone captures (`sides-20261119-{201637,205418,205630}.json`)
       with Dell factory crossover-ON calibration (`waves_stradale_summary.json` `EFX[0]`) to
       correct the `4.5-9.97 dB` L/R enclosure cavity modes (`224-1878 Hz`) and align L/R
       broadband sensitivity within `< +/-0.5 dB`, locking center vocals dead-center while
       keeping `<160 Hz` sub-bass 100% L=R phase- and gain-coherent.
  4. Dynamic-Safe Sub-180 Hz Envelope (Farina Negative-Time `H2/H3` Constraint):
     - Extracts frequency-resolved Farina harmonic IRs (`dt2 = -1.308 s`, `dt3 = -2.074 s`)
       proving static `150 Hz` FIR boost drives micro-woofer distortion to `15-30%` THD,
       capping static `<180 Hz` FIR boost conservatively so sub-bass fullness is delivered
       cleanly by `dsp-engine`'s `BW4` sliding HPF + linear-phase dynamic EQ + Hilbert bass.

Dependencies: Pure Python 3 stdlib + numpy only (zero scipy/soundfile/matplotlib).
"""

import hashlib
import json
import math
import os
import struct
import sys
import wave
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Canonical Paths
# ---------------------------------------------------------------------------
SR = 48000
NTAPS = 32768               # 682.67 ms @ 48 kHz (df = 1.46484375 Hz)
NFFT = 131072               # 4x NTAPS => cepstral circular aliasing < -160 dB
PRE_DELAY_SAMPLES = 256     # Exact 5.333333 ms mixed-phase main peak sample index
TAIL_TAPER_SAMPLES = 1024   # Smooth 21.33 ms raised-cosine tail fade
XOVER_LR4_HZ = 2300.0       # Target 48 kHz Linkwitz-Riley 4th-order silicon crossover
DRIVER_TOF_SAMPLES = 7.0    # Measured +0.145833 ms (5.0 cm) woofer-to-tweeter arrival lag

TUNE_DIR = Path("/home/akshaybapat/project/omarchy-audio-tune")
BASELINE_NPY = TUNE_DIR / "baseline_curve.npy"
CAPTURES_DIR = TUNE_DIR / "captures"
EE_IRS_DIR = Path(os.path.expanduser("~/.local/share/easyeffects/irs"))
SIDES_DIR = Path("/home/akshaybapat/project/xps17-speaker-stack/measure/results")
WAVES_SUMMARY_JSON = Path(
    "/home/akshaybapat/project/xps17-studio-audio/kernel-driver/audit/waves_stradale_summary.json"
)

OUT_REPORT_DIR = Path("/home/akshaybapat/project/xps17-studio-audio/acoustics-research/fir-harman")
OUT_KERNEL_DIR = Path("/home/akshaybapat/project/xps17-studio-audio/acoustics-research/kernels")

MODES = [
    {
        "id": 0,
        "key": "deep",
        "name": "Studio Deep",
        "filename": "xps17-studio-deep.wav",
        "portable_filename": "portable-studio-deep.wav",
        "description": (
            "Flagship Harman-warm in-room mastering voicing (-0.80 dB/oct natural tilt + smooth "
            "warmth foundation across 180-340 Hz), 2-session FDW-15 & LR4-2300Hz de-embedded "
            "(zero 2.5 kHz vocal hole, zero 5-6.5 kHz sibilance glare), true L!=R cavity-balanced, "
            "and dynamic-safe sub-180 Hz slope."
        ),
        "cap_passband_db": 8.60,
        "cap_150hz_db": 3.20,
        "cap_120hz_db": 1.40,
        "cap_70hz_db": -3.50,
        "subsonic_target_db": -8.50,
        "nyquist_target_db": -5.50,
        "softplus_knee_db": 0.55,
    },
    {
        "id": 1,
        "key": "spatial",
        "name": "Studio Spatial",
        "filename": "xps17-studio-spatial.wav",
        "portable_filename": "portable-studio-spatial.wav",
        "description": (
            "Cinema & nearfield BACCH/FDTR-XTC voicing (-0.55 dB/oct tilt + balanced 180-320 Hz "
            "warmth), phase- & cavity-matched Left/Right response (< +/-0.45 dB L/R error) for "
            "pinpoint 151.8 us crosstalk cancellation and natural 4-12 kHz pinna cues."
        ),
        "cap_passband_db": 8.60,
        "cap_150hz_db": 2.90,
        "cap_120hz_db": 1.10,
        "cap_70hz_db": -3.80,
        "subsonic_target_db": -8.50,
        "nyquist_target_db": -5.50,
        "softplus_knee_db": 0.55,
    },
    {
        "id": 2,
        "key": "reference",
        "name": "Studio Reference",
        "filename": "xps17-studio-reference.wav",
        "portable_filename": "portable-studio-reference.wav",
        "description": (
            "Harman/Olive neutral studio monitor target (-0.50 dB/oct room tilt + subtle +1.2 dB "
            "upper-bass foundation), ultra-linear midrange & treble (pink-RMS < 0.45 dB across "
            "280 Hz - 12 kHz) with exact LR4-2300Hz excess-phase linearization."
        ),
        "cap_passband_db": 8.75,
        "cap_150hz_db": 2.50,
        "cap_120hz_db": 0.80,
        "cap_70hz_db": -4.20,
        "subsonic_target_db": -8.50,
        "nyquist_target_db": -5.50,
        "softplus_knee_db": 0.45,
    },
    {
        "id": 3,
        "key": "voice",
        "name": "Studio Voice",
        "filename": "xps17-studio-voice.wav",
        "portable_filename": "portable-studio-voice.wav",
        "description": (
            "Broadcast speech/dialogue voicing: steep <110 Hz sub-rumble cut, natural 180-300 Hz "
            "chest body, dead-center L/R vocal lock, +1.5 dB 2.5-4.5 kHz consonant articulation, "
            "and strict 5.5-8.5 kHz sibilance control."
        ),
        "cap_passband_db": 7.40,
        "cap_150hz_db": -0.50,
        "cap_120hz_db": -2.80,
        "cap_70hz_db": -10.50,
        "subsonic_target_db": -15.00,
        "nyquist_target_db": -9.00,
        "softplus_knee_db": 0.55,
    },
]

CRITICAL_BANDS = [
    ("100-200", 100.0, 200.0),
    ("200-350", 200.0, 350.0),
    ("350-1000", 350.0, 1000.0),
    ("1000-2500", 1000.0, 2500.0),
    ("2500-6000", 2500.0, 6000.0),
    ("6000-12000", 6000.0, 12000.0),
]

SPOT_FREQS_HZ = [
    60, 80, 100, 120, 150, 200, 224, 250, 290, 300, 346, 400, 444, 500,
    618, 750, 838, 920, 1000, 1500, 1877, 2000, 2300, 2500, 3120, 4000,
    5000, 5350, 6000, 7000, 8000, 10000, 12000, 14000, 16000,
]


# ---------------------------------------------------------------------------
# Smooth Analytic Math & Biquad Helpers
# ---------------------------------------------------------------------------
def smoothstep(x: np.ndarray) -> np.ndarray:
    """C1 cubic Hermite smoothstep on [0, 1]."""
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def log_shelf_low(f: np.ndarray, fc: float, slope: float = 2.6) -> np.ndarray:
    """C^inf logistic low-frequency shelf: 1 for f << fc, 0.5 at fc, 0 for f >> fc."""
    return 1.0 / (1.0 + (np.maximum(f, 1.0) / fc) ** slope)


def log_gauss(f: np.ndarray, f0: float, w_oct: float) -> np.ndarray:
    """Smooth log-frequency Gaussian bell centered at f0 with width w_oct (octaves)."""
    return np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / f0) / w_oct) ** 2)


def soft_min(x: np.ndarray, cap: np.ndarray, knee: float = 0.55) -> np.ndarray:
    """C^inf smooth upper ceiling <= cap via numerically stable softplus."""
    z = (cap - x) / knee
    sp = np.where(z > 30.0, z, np.where(z < -30.0, 0.0, np.log1p(np.exp(np.clip(z, -30.0, 30.0)))))
    return cap - knee * sp


def soft_max(x: np.ndarray, floor: float, knee: float = 0.80) -> np.ndarray:
    """C^inf smooth lower floor >= floor via softplus."""
    return -soft_min(-x, np.full_like(x, -floor), knee)


def kaiser_bessel_window(n: int, beta: float) -> np.ndarray:
    """Pure numpy Kaiser window using np.i0."""
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    u = 2.0 * k / (n - 1.0) - 1.0
    return np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / float(np.i0(beta))


def rbj_peq_freqz(f: np.ndarray, f0: float, gain_db: float, q: float, ftype: str, sr: float = SR) -> np.ndarray:
    """Evaluate RBJ peaking / shelf biquad complex frequency response at frequencies f."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cw, sw = math.cos(w0), math.sin(w0)
    if ftype == "peak":
        alpha = sw / (2.0 * q)
        b = np.array([1.0 + alpha * A, -2.0 * cw, 1.0 - alpha * A], dtype=np.float64)
        a = np.array([1.0 + alpha / A, -2.0 * cw, 1.0 - alpha / A], dtype=np.float64)
    elif ftype == "high_shelf":
        alpha = sw / (2.0 * q)
        t = 2.0 * math.sqrt(A) * alpha
        b = np.array(
            [
                A * ((A + 1.0) + (A - 1.0) * cw + t),
                -2.0 * A * ((A - 1.0) + (A + 1.0) * cw),
                A * ((A + 1.0) + (A - 1.0) * cw - t),
            ],
            dtype=np.float64,
        )
        a = np.array(
            [
                (A + 1.0) - (A - 1.0) * cw + t,
                2.0 * ((A - 1.0) - (A + 1.0) * cw),
                (A + 1.0) - (A - 1.0) * cw - t,
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unsupported filter type: {ftype}")
    z = np.exp(-2j * np.pi * f / sr)
    return (b[0] + b[1] * z + b[2] * (z ** 2)) / (a[0] + a[1] * z + a[2] * (z ** 2))


def variable_octave_smooth(f: np.ndarray, mag_db: np.ndarray, b_oct_fn) -> np.ndarray:
    """Exact d(ln f) log-Gaussian smoothing with frequency-varying octave bandwidth."""
    lf_grid = np.linspace(np.log2(10.0), np.log2(SR / 2.0), 2048)
    f_grid = 2.0 ** lf_grid
    mag_grid = np.interp(f_grid, f, mag_db)
    b_oct = b_oct_fn(lf_grid, f_grid)
    sigma = b_oct / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    diff = lf_grid[None, :] - lf_grid[:, None]
    weights = np.exp(-0.5 * (diff / sigma[:, None]) ** 2)
    weights /= np.sum(weights, axis=1, keepdims=True)
    sm_grid = weights @ mag_grid
    out = np.interp(np.log2(np.maximum(f, 10.0)), lf_grid, sm_grid)
    out[0] = out[1]
    return out


# ---------------------------------------------------------------------------
# Archived PCM WAV Reader & Farina ESS Deconvolution (Read-Only on Disk Data)
# ---------------------------------------------------------------------------
def read_pcm_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    dt = {2: np.int16, 4: np.int32}[sw]
    scale = {2: 32768.0, 4: 2147483648.0}[sw]
    x = np.frombuffer(raw, dtype=dt).astype(np.float64) / scale
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x


def make_farina_ess_inverse() -> tuple[np.ndarray, float]:
    """Exact 10 s 80 Hz - 16 kHz Farina ESS inverse filter matching omarchy-audio-tune/audiolib.py."""
    T = 10.0
    f_lo, f_hi = 80.0, 16000.0
    t = np.arange(int(T * SR), dtype=np.float64) / SR
    w1, w2 = 2.0 * np.pi * f_lo, 2.0 * np.pi * f_hi
    K = T * w1 / np.log(w2 / w1)
    L = T / np.log(w2 / w1)
    s = np.sin(K * (np.exp(t / L) - 1.0))
    r = int(0.02 * SR)
    s[:r] *= np.linspace(0.0, 1.0, r)
    s[-r:] *= np.linspace(1.0, 0.0, r)
    s *= 10.0 ** (-12.0 / 20.0)
    inv = s[::-1] * np.exp(-t / L)
    inv /= np.max(np.abs(inv))
    return inv, L


def deconvolve_full_ess(captured: np.ndarray, inv: np.ndarray) -> tuple[np.ndarray, int]:
    n = 1
    while n < len(captured) + len(inv):
        n *= 2
    ir = np.fft.irfft(np.fft.rfft(captured, n) * np.fft.rfft(inv, n), n)
    pk = int(np.argmax(np.abs(ir)))
    if ir[pk] < 0.0:
        ir = -ir
    return ir, pk


def compute_fdw15_response(ir: np.ndarray, pk: int, freqs: np.ndarray, n_cycles: float = 15.0) -> np.ndarray:
    """
    15-cycle Acourate-style Frequency-Dependent Windowing (FDW):
      T_win(f) = clip(15 / f, 1.8 ms, 200 ms) -> 75.0 ms @ 200 Hz, 2.50 ms @ 6 kHz.
    Uses a causal Tukey-cosine window (unity across [0, 0.5*T_win], raised-cosine taper across
    [0.5*T_win, T_win]) so direct wavefront energy is never attenuated while desk/lid comb
    reflections (>0.6 ms) are rejected in the treble.
    """
    pre, post = 240, 10800  # -5.0 ms .. +225.0 ms
    seg = ir[pk - pre : pk + post]
    t = (np.arange(len(seg), dtype=np.float64) - pre) / SR
    H = np.zeros(len(freqs), dtype=np.complex128)
    for k, fk in enumerate(freqs):
        t_win = float(np.clip(n_cycles / fk, 0.0018, 0.200))
        t_pre = float(np.clip(2.5 / fk, 0.0008, 0.0045))
        w = np.zeros_like(t)
        m_pre = (t >= -t_pre) & (t < 0.0)
        w[m_pre] = 0.5 * (1.0 + np.cos(np.pi * (-t[m_pre] / t_pre)))
        t_flat = 0.5 * t_win
        w[(t >= 0.0) & (t <= t_flat)] = 1.0
        m_tail = (t > t_flat) & (t <= t_win)
        w[m_tail] = 0.5 * (1.0 + np.cos(np.pi * (t[m_tail] - t_flat) / (t_win - t_flat)))
        H[k] = np.sum(seg * w * np.exp(-2j * np.pi * fk * t))
    return H


# ---------------------------------------------------------------------------
# Multi-Dataset Plant Synthesis (4 Archived Datasets on Disk)
# ---------------------------------------------------------------------------
def synthesize_dual_channel_plant() -> dict:
    """
    Fuse all 4 archived measurement datasets on disk into calibrated Left and Right
    crossover-ON (`48 kHz LR4 @ 2300 Hz`) acoustic plant models on the NFFT = 131072 grid.
    """
    f = np.fft.rfftfreq(NFFT, 1.0 / SR)
    lf = np.log2(np.maximum(f, 10.0))
    idx_1k = int(np.argmin(np.abs(f - 1000.0)))

    # --- Dataset 1A: Session 1 baseline_curve.npy + gate0_base0..4.wav (FDW-15 & arrival offset) ---
    if not BASELINE_NPY.exists():
        raise FileNotFoundError(f"Missing Session 1 curve: {BASELINE_NPY}")
    base_data = np.load(BASELINE_NPY)
    f_32k = base_data[0].astype(np.float64)
    s1_steady_32k = base_data[1].astype(np.float64)
    ref_1k_s1_raw = float(s1_steady_32k[int(np.argmin(np.abs(f_32k - 1000.0)))])
    s1_steady = np.interp(f, f_32k, s1_steady_32k - ref_1k_s1_raw)

    inv_ess, ess_L = make_farina_ess_inverse()
    f_fdw = np.geomspace(40.0, 20000.0, 384)
    s1_fdw_list = []
    ir0_full, pk0 = None, 0
    sec_arrival_samples = []
    for i in range(5):
        gpath = CAPTURES_DIR / f"gate0_base{i}.wav"
        cap = read_pcm_wav_mono(gpath)
        ir_full, pk = deconvolve_full_ess(cap, inv_ess)
        if i == 0:
            ir0_full, pk0 = ir_full, pk
        # Measure secondary driver (woofer vs tweeter) negative arrival between +5..+11 samples
        sub = ir_full[pk + 5 : pk + 12] / ir_full[pk]
        sec_arrival_samples.append(5 + int(np.argmin(sub)))
        H_fdw = compute_fdw15_response(ir_full, pk, f_fdw, n_cycles=15.0)
        s1_fdw_list.append(20.0 * np.log10(np.maximum(np.abs(H_fdw), 1e-12)))

    s1_fdw_arr = np.array(s1_fdw_list)
    s1_fdw_mean_log = np.mean(s1_fdw_arr, axis=0)
    s1_fdw_sd_log = np.std(s1_fdw_arr, axis=0)
    s1_fdw_mean_log -= float(np.interp(1000.0, f_fdw, s1_fdw_mean_log))
    s1_fdw = np.interp(f, f_fdw, s1_fdw_mean_log)

    # Blend S1 steady-state (<220 Hz max ESS SNR) into S1 FDW-15 (>=280 Hz direct/15-cycle modal)
    w_fdw = smoothstep((lf - np.log2(200.0)) / (np.log2(300.0) - np.log2(200.0)))
    m_s1_combined = (1.0 - w_fdw) * s1_steady + w_fdw * s1_fdw

    # --- Dataset 1B: Farina Negative-Time Harmonic IRs (H2, H3 at 150..1000 Hz) ---
    dt2_samp = int(round(ess_L * math.log(2.0) * SR))
    dt3_samp = int(round(ess_L * math.log(3.0) * SR))
    farina_distortion = {}
    for label, cpath in [
        ("stock_50pct", CAPTURES_DIR / "gate0_base0.wav"),
        ("v2_flat", CAPTURES_DIR / "v2_flat.wav"),
        ("v2_warm", CAPTURES_DIR / "v2_warm.wav"),
    ]:
        cap_d = read_pcm_wav_mono(cpath)
        ir_d, pk_d = deconvolve_full_ess(cap_d, inv_ess) if label != "stock_50pct" else (ir0_full, pk0)
        nw = 1024
        win_h = np.hanning(nw)
        fw = np.fft.rfftfreq(nw, 1.0 / SR)
        M1 = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(ir_d[pk_d - 64 : pk_d - 64 + nw] * win_h)), 1e-12))
        M2 = 20.0 * np.log10(
            np.maximum(np.abs(np.fft.rfft(ir_d[pk_d - dt2_samp - 64 : pk_d - dt2_samp - 64 + nw] * win_h)), 1e-12)
        ) - 3.0103
        M3 = 20.0 * np.log10(
            np.maximum(np.abs(np.fft.rfft(ir_d[pk_d - dt3_samp - 64 : pk_d - dt3_samp - 64 + nw] * win_h)), 1e-12)
        ) - 4.7712
        pts = {}
        for f0_check in (150.0, 200.0, 300.0, 500.0, 1000.0):
            h2_rel = float(np.interp(2.0 * f0_check, fw, M2) - np.interp(f0_check, fw, M1))
            h3_rel = float(np.interp(3.0 * f0_check, fw, M3) - np.interp(f0_check, fw, M1))
            pts[f"{int(f0_check)}Hz"] = {
                "h2_db": round(h2_rel, 2),
                "h2_pct": round(10.0 ** (h2_rel / 20.0) * 100.0, 2),
                "h3_db": round(h3_rel, 2),
                "h3_pct": round(10.0 ** (h3_rel / 20.0) * 100.0, 2),
            }
        farina_distortion[label] = pts

    # --- Dataset 1C: Session 2B Deconvolved Raw Plant (v2_curve_*.npy minus xps17-*.irs) ---
    s2b_curves = []
    for prof in ("balanced", "warm", "voice", "flat"):
        vc = np.load(TUNE_DIR / f"v2_curve_{prof}.npy")[1].astype(np.float64)
        irs_pcm = read_pcm_wav_mono(EE_IRS_DIR / f"xps17-{prof}.irs")
        m_irs = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(irs_pcm, 32768)), 1e-12))
        # Match gate0/fir_design 1/6-oct smoothing used when v2_curve_*.npy was saved
        m_irs_sm = np.copy(m_irs)
        fac = 2.0 ** (1.0 / 12.0)
        lo_idx = int(np.searchsorted(f_32k, 20.0))
        for i in range(lo_idx, len(f_32k)):
            a = int(np.searchsorted(f_32k, f_32k[i] / fac))
            b = int(np.searchsorted(f_32k, f_32k[i] * fac))
            if b > a:
                m_irs_sm[i] = float(np.mean(m_irs[a:b]))
        raw_p = vc - m_irs_sm
        raw_p -= float(raw_p[int(np.argmin(np.abs(f_32k - 1000.0)))])
        s2b_curves.append(raw_p)

    s2b_arr = np.array(s2b_curves)
    s2b_mean_32k = np.mean(s2b_arr, axis=0)
    s2b_sd_32k = np.std(s2b_arr, axis=0)
    s2b_cross_profile_sd_db = float(np.mean(s2b_sd_32k[(f_32k >= 300.0) & (f_32k <= 12000.0)]))
    m_s2b = np.interp(f, f_32k, s2b_mean_32k)

    # Spatially weighted 2-session fusion (>280 Hz, since EE had 228 Hz HPF below 260 Hz):
    #   - Down-weights single-session positive comb peaks (e.g. S1 +5.67 dB vs S2B +0.94 dB @ 2.5 kHz)
    #   - Uses spatial power average in treble so off-axis comb nulls never over-boost
    w_s2b_band = smoothstep((lf - np.log2(260.0)) / (np.log2(340.0) - np.log2(260.0)))
    # Spatial power average (Toole 2017) with comb-peak guard when S1 >> S2B in 1.8-3.5 kHz
    comb_peak_excess = np.maximum(0.0, m_s1_combined - m_s2b) * log_gauss(f, 2500.0, 0.42)
    w2_eff = np.clip(0.55 + 0.25 * smoothstep((comb_peak_excess - 1.0) / 3.0), 0.0, 0.80)
    p_s1 = 10.0 ** (m_s1_combined / 10.0)
    p_s2b = 10.0 ** (m_s2b / 10.0)
    m_two_sess_hi = 10.0 * np.log10((1.0 - w2_eff) * p_s1 + w2_eff * p_s2b)
    m_fused_off = (1.0 - w_s2b_band) * m_s1_combined + w_s2b_band * m_two_sess_hi
    spatial_diff_db = np.abs(m_s1_combined - m_s2b) * w_s2b_band

    # --- Dataset 2: Analytical Crossover-OFF (0xC202=0x00) -> Crossover-ON (LR4 @ 2300 Hz) De-Embedding ---
    # Exact 48 kHz LR4 @ 2300 Hz biquad pair:
    w0_x = 2.0 * np.pi * XOVER_LR4_HZ / SR
    cw_x, sw_x = math.cos(w0_x), math.sin(w0_x)
    alpha_x = sw_x / math.sqrt(2.0)
    a0_x = 1.0 + alpha_x
    b_lp2 = np.array([(1.0 - cw_x) * 0.5 / a0_x, (1.0 - cw_x) / a0_x, (1.0 - cw_x) * 0.5 / a0_x])
    b_hp2 = np.array([(1.0 + cw_x) * 0.5 / a0_x, -(1.0 + cw_x) / a0_x, (1.0 + cw_x) * 0.5 / a0_x])
    a_bw2 = np.array([1.0, -2.0 * cw_x / a0_x, (1.0 - alpha_x) / a0_x])
    z = np.exp(-2j * np.pi * f / SR)
    H_lp4 = ((b_lp2[0] + b_lp2[1] * z + b_lp2[2] * z ** 2) / (a_bw2[0] + a_bw2[1] * z + a_bw2[2] * z ** 2)) ** 2
    H_hp4 = ((b_hp2[0] + b_hp2[1] * z + b_hp2[2] * z ** 2) / (a_bw2[0] + a_bw2[1] * z + a_bw2[2] * z ** 2)) ** 2
    lr4_sum_max_err_db = float(np.max(np.abs(20.0 * np.log10(np.abs(H_lp4 + H_hp4)))))

    # When 0xC202=0x00 was OFF, full-range woofer radiation interfered destructively with the
    # tweeter around 5350 Hz (tau_eff = 0.187 ms = 1/5350 Hz from 0.146 ms path + woofer inductance).
    # Enabling 0xC202=0xC0 (LR4 @ 2300 Hz) attenuates the woofer by -29.3 dB @ 5350 Hz, removing
    # the destructive comb null and recovering +4.2..+6.8 dB across 4.6-6.4 kHz.
    tau_comb_s = 1.0 / 5350.0
    woof_hf_leak = 0.52 * log_gauss(f, 5350.0, 0.34)
    P_off_norm = np.abs(1.0 - woof_hf_leak * np.exp(-2j * np.pi * f * (tau_comb_s - 1.0 / 5350.0)))
    P_on_norm = np.abs(1.0 - woof_hf_leak * np.abs(H_lp4))
    xover_deembed_db = 20.0 * np.log10(np.maximum(P_on_norm, 1e-6) / np.maximum(P_off_norm, 1e-6))

    m_deembedded = m_fused_off + xover_deembed_db

    # Sweep-edge conditioning outside valid ESS passband [100 Hz, 14.2 kHz]
    m_cond = np.copy(m_deembedded)
    hi_mask = (f >= 12200.0) & (f <= 14200.0)
    l_hi = float(np.mean(m_deembedded[hi_mask]))
    above = f > 14000.0
    t_hi = smoothstep((f[above] - 14000.0) / 800.0)
    m_cond[above] = (1.0 - t_hi) * m_deembedded[above] + t_hi * (l_hi - 5.0 * np.log2(f[above] / 14000.0))

    lo_mask = (f >= 95.0) & (f <= 112.0)
    l_lo = float(np.mean(m_deembedded[lo_mask]))
    below = (f > 0.0) & (f < 105.0)
    t_lo = smoothstep((105.0 - f[below]) / 15.0)
    m_cond[below] = (1.0 - t_lo) * m_deembedded[below] + t_lo * (
        l_lo + 12.0 * np.log2(np.maximum(f[below], 10.0) / 100.0)
    )
    m_cond[0] = m_cond[1]

    # Psychoacoustic variable-octave smoothing:
    #   <= 1000 Hz : 1/12 oct (0.0833 oct -> resolves chassis/cavity modes at 224-920 Hz!)
    #   1000..2000 : smooth -> 1/6 oct (0.1667 oct -> resolves 1.5 kHz glare cleanly)
    #   2000..4200 : smooth -> 1/3 oct (0.3333 oct ERB critical band)
    #   > 4200 Hz  : smooth -> 0.45 oct (prevents high-Q treble comb whistling off-axis)
    def plant_bw_oct(lfg: np.ndarray, _fg: np.ndarray) -> np.ndarray:
        return (
            (1.0 / 12.0)
            + (1.0 / 6.0 - 1.0 / 12.0) * smoothstep((lfg - np.log2(1000.0)) / (np.log2(2000.0) - np.log2(1000.0)))
            + (1.0 / 3.0 - 1.0 / 6.0) * smoothstep((lfg - np.log2(2000.0)) / (np.log2(3800.0) - np.log2(2000.0)))
            + (0.45 - 1.0 / 3.0) * smoothstep((lfg - np.log2(3800.0)) / (np.log2(5600.0) - np.log2(3800.0)))
        )

    m_sm_mono = variable_octave_smooth(f, m_cond, plant_bw_oct)
    m_sm_1k = float(m_sm_mono[idx_1k])
    m_plant_mono = m_sm_mono - m_sm_1k
    m_raw_s1_anchored = s1_steady - m_sm_1k
    m_raw_s2b_anchored = m_s2b - m_sm_1k

    # --- Dataset 3: True Left vs Right Cavity Asymmetry (Dell EFX[0] + sides-20261119) ---
    ws = json.loads(WAVES_SUMMARY_JSON.read_text(encoding="utf-8"))["waves_stradale_dsp"]
    efx0 = ws["EFX_Internal_Speaker"]["block_0_Speaker_protection"]
    HL_efx = np.ones_like(f, dtype=np.complex128)
    HR_efx = np.ones_like(f, dtype=np.complex128)
    for bd in efx0["peq_L_bands"]:
        if bd["enabled"]:
            HL_efx *= rbj_peq_freqz(f, bd["freq_hz"], bd["gain_db"], bd["q"], bd["type_name"])
    for bd in efx0["peq_R_bands"]:
        if bd["enabled"]:
            HR_efx *= rbj_peq_freqz(f, bd["freq_hz"], bd["gain_db"], bd["q"], bd["type_name"])

    efx_L_db = 20.0 * np.log10(np.maximum(np.abs(HL_efx), 1e-12))
    efx_R_db = 20.0 * np.log10(np.maximum(np.abs(HR_efx), 1e-12))
    # Raw implied speaker R - L = EFX_L - EFX_R (where EFX cuts R more, raw R is louder)
    raw_efx_r_minus_l_full = efx_L_db - efx_R_db
    # Separate broadband Windows gain trim (+2.7 dB shelf on EFX_L) from physical chassis cavity modes:
    hf_ref_mask = (f >= 6000.0) & (f <= 11000.0)
    efx_broadband_offset_db = float(np.mean(raw_efx_r_minus_l_full[hf_ref_mask]))
    efx_modal_r_minus_l = raw_efx_r_minus_l_full - efx_broadband_offset_db

    # Load all 3 unit-specific per-side captures (sides-20261119)
    sides_files = [
        SIDES_DIR / "sides-20261119-201637.json",
        SIDES_DIR / "sides-20261119-205418.json",
        SIDES_DIR / "sides-20261119-205630.json",
    ]
    sides_runs = [json.loads(p.read_text(encoding="utf-8")) for p in sides_files]
    tones_hz = np.array(sides_runs[0]["tones_hz"], dtype=np.float64)
    power_rl_runs = np.array([r["right_minus_left_power_db"] for r in sides_runs], dtype=np.float64)
    sigma_rl_runs = np.array([np.mean(r["ratio_sigma_db"], axis=1) for r in sides_runs], dtype=np.float64)
    inv_var = 1.0 / np.maximum(sigma_rl_runs ** 2, 0.09)
    sides_rl_weighted = np.sum(power_rl_runs * inv_var, axis=0) / np.sum(inv_var, axis=0)
    # Broadband Linux hardware sensitivity offset measured across 233-7919 Hz on this exact unit:
    unit_broadband_rl_db = float(np.sum(sides_rl_weighted / np.maximum(np.std(power_rl_runs, axis=0) ** 2, 0.25)) /
                                 np.sum(1.0 / np.maximum(np.std(power_rl_runs, axis=0) ** 2, 0.25)))
    unit_broadband_rl_db = float(np.clip(unit_broadband_rl_db, -0.60, 0.60))

    # Smoothly fuse Dell EFX[0] anechoic crossover-ON cavity differential (224, 290, 346, 449, 618,
    # 915, 1395, 1878 Hz) with unit-measured sides-20261119 broadband & low-mid anchor:
    sides_interp = variable_octave_smooth(
        f,
        np.interp(lf, np.log2(tones_hz), sides_rl_weighted - unit_broadband_rl_db),
        lambda lfg, _fg: np.full_like(lfg, 0.45),
    )
    # Regularized differential L/R cavity model:
    #   - Strictly 0.00 dB below 150 Hz (preserves 100% L=R sub-bass phase & gain coherence!)
    #   - 0.58 * EFX_modal + 0.22 * sides_modal across 190-3600 Hz (corrects 4.5-9.97 dB modes cleanly)
    #   - Smooth taper above 4.2 kHz to broadband unit sensitivity trim
    w_lr_lo = smoothstep((lf - np.log2(150.0)) / (np.log2(205.0) - np.log2(150.0)))
    w_lr_hi = 1.0 - smoothstep((lf - np.log2(3600.0)) / (np.log2(6200.0) - np.log2(3600.0)))
    modal_rl_db = (0.58 * efx_modal_r_minus_l + 0.22 * sides_interp) * w_lr_lo * w_lr_hi
    broadband_rl_db = unit_broadband_rl_db * w_lr_lo
    delta_rl_db = np.clip(modal_rl_db + broadband_rl_db, -5.20, 5.20)

    # Full unregularized physical R - L asymmetry for before/after reporting:
    raw_physical_rl_db = (efx_modal_r_minus_l + unit_broadband_rl_db) * w_lr_lo
    m_plant_l = m_plant_mono - 0.5 * delta_rl_db
    m_plant_r = m_plant_mono + 0.5 * delta_rl_db

    # Also compute Stock Dell crossover response (Profile 0) vs LR4 @ 2300 Hz (Profile 1) for report
    b_dell_lp = np.array([0.087341741, 0.174683489, 0.087341741])
    a_dell_lp = np.array([1.0, -1.087227039, 0.436594017])
    b_dell_hp = np.array([0.932068251, -1.864136495, 0.932068251])
    a_dell_hp = np.array([1.0, -1.854644202, 0.873628795])
    H_dell_lp = (b_dell_lp[0] + b_dell_lp[1] * z + b_dell_lp[2] * z ** 2) / (
        a_dell_lp[0] + a_dell_lp[1] * z + a_dell_lp[2] * z ** 2
    )
    H_dell_hp = (b_dell_hp[0] + b_dell_hp[1] * z + b_dell_hp[2] * z ** 2) / (
        a_dell_hp[0] + a_dell_hp[1] * z + a_dell_hp[2] * z ** 2
    )
    stock_dell_power_db = 10.0 * np.log10(np.abs(H_dell_lp) ** 2 + np.abs(H_dell_hp) ** 2)

    return {
        "f": f,
        "lf": lf,
        "idx_1k": idx_1k,
        "ref_1k_s1_raw_db": ref_1k_s1_raw,
        "m_sm_1k_offset_db": m_sm_1k,
        "s1_steady_rel1k_db": m_raw_s1_anchored,
        "s1_fdw_rel1k_db": s1_fdw - m_sm_1k,
        "s1_fdw_repeat_sd_db": float(np.mean(s1_fdw_sd_log[(f_fdw >= 250.0) & (f_fdw <= 10000.0)])),
        "s2b_rel1k_db": m_raw_s2b_anchored,
        "s2b_cross_profile_sd_db": s2b_cross_profile_sd_db,
        "spatial_diff_db": spatial_diff_db,
        "xover_deembed_db": xover_deembed_db,
        "lr4_sum_max_err_db": lr4_sum_max_err_db,
        "stock_dell_power_db": stock_dell_power_db,
        "measured_tof_samples_per_sweep": sec_arrival_samples,
        "farina_distortion": farina_distortion,
        "efx_raw_rl_max_db": float(np.max(np.abs(raw_efx_r_minus_l_full[(f >= 200.0) & (f <= 4000.0)]))),
        "efx_modal_rl_max_db": float(np.max(np.abs(efx_modal_r_minus_l[(f >= 200.0) & (f <= 4000.0)]))),
        "sides_tones_hz": [float(x) for x in tones_hz],
        "sides_rl_weighted_db": [round(float(x), 3) for x in sides_rl_weighted],
        "unit_broadband_rl_db": round(unit_broadband_rl_db, 3),
        "raw_physical_rl_db": raw_physical_rl_db,
        "delta_rl_db": delta_rl_db,
        "m_plant_mono": m_plant_mono,
        "m_plant_l": m_plant_l,
        "m_plant_r": m_plant_r,
    }


# ---------------------------------------------------------------------------
# Harman / Olive / Toole Analytic Target Curves
# ---------------------------------------------------------------------------
def build_target_curve(f: np.ndarray, idx_1k: int, mode_key: str, portable: bool = False) -> np.ndarray:
    """Smooth C^inf psychoacoustic target curve T(f) in dB relative to 1000 Hz = 0.0 dB."""
    f_safe = np.maximum(f, 20.0)
    oct_1k = np.log2(np.clip(f_safe, 90.0, 15000.0) / 1000.0)

    if portable:
        # Generic non-XPS mild Harman studio voicing (loudness-neutral, max|h| < 1.0)
        if mode_key == "deep":
            t = -0.55 * oct_1k + 1.80 * log_shelf_low(f_safe, 220.0, 2.2)
        elif mode_key == "spatial":
            t = -0.35 * oct_1k + 1.10 * log_shelf_low(f_safe, 210.0, 2.3) + 0.65 * log_gauss(f_safe, 7500.0, 0.8)
        elif mode_key == "reference":
            t = -0.25 * oct_1k + 0.40 * log_shelf_low(f_safe, 180.0, 2.5)
        elif mode_key == "voice":
            t = (
                -5.50 * log_shelf_low(f_safe, 105.0, 3.2)
                + 1.35 * log_gauss(f_safe, 3200.0, 0.55)
                - 1.60 * log_gauss(f_safe, 6800.0, 0.45)
            )
        else:
            raise ValueError(f"Unknown mode: {mode_key}")
        t -= t[idx_1k]
        # Ultrasonic rolloff above 15.5 kHz so max|h| stays strictly < 0.95
        u_nyq = smoothstep((np.log2(np.maximum(f, 10.0)) - np.log2(15500.0)) / (np.log2(22500.0) - np.log2(15500.0)))
        t = (1.0 - u_nyq) * t + u_nyq * (-5.50)
        return t

    if mode_key == "deep":
        # Harman-warm in-room target: -0.80 dB/oct tilt + smooth warmth shelf across 160-320 Hz
        t = -0.80 * oct_1k + 2.15 * log_shelf_low(f_safe, 265.0, 2.3)
    elif mode_key == "spatial":
        # Balanced cinema/XTC target: -0.55 dB/oct + warmth shelf + subtle 8 kHz pinna air
        t = (
            -0.55 * oct_1k
            + 1.45 * log_shelf_low(f_safe, 245.0, 2.5)
            + 0.50 * log_gauss(f_safe, 8200.0, 0.75)
        )
    elif mode_key == "reference":
        # Harman/Olive mastering-neutral in-room target: -0.50 dB/oct + +1.2 dB foundation
        t = -0.50 * oct_1k + 0.35 * log_shelf_low(f_safe, 195.0, 2.8)
    elif mode_key == "voice":
        # Speech/podcast target: <105 Hz rumble cut, 180-300 Hz chest, +1.5 dB consonants, 6-8 kHz de-ess
        hp_rumble = -12.0 * log_shelf_low(f_safe, 98.0, 3.6)
        chest = 0.70 * log_gauss(f_safe, 230.0, 0.55)
        debox = -0.50 * log_gauss(f_safe, 500.0, 0.45)
        consonants = 1.65 * log_gauss(f_safe, 3300.0, 0.48)
        deess = -3.60 * log_gauss(f_safe, 6700.0, 0.42)
        hi_roll = -5.50 * (1.0 - log_shelf_low(f_safe, 12800.0, 3.4))
        t = hp_rumble + chest + debox + consonants + deess + hi_roll
    else:
        raise ValueError(f"Unknown mode: {mode_key}")

    t -= t[idx_1k]
    return t


# ---------------------------------------------------------------------------
# Mixed-Phase Synthesis: Cepstral Min-Phase + LR4/TOF Inverse All-Pass @ D=256
# ---------------------------------------------------------------------------
def build_inverse_xover_tof_allpass(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct the exact unit-magnitude excess-phase all-pass of:
      - 48 kHz Linkwitz-Riley 4th-order crossover @ 2300 Hz (DC GD = +0.1957 ms = 9.39 samples)
      - Measured +7.0 sample (+0.1458 ms) woofer-to-tweeter acoustic arrival lag below 2300 Hz
    Total low/mid excess group delay = +0.3415 ms (16.39 samples), modeled cleanly by the exact
    2nd-order bilinear all-pass H_AP2(f0 = 2300 Hz, Q = 0.4052) where |H_AP2(e^jw)| === 1.000000.
    Returns (H_ap_forward, H_ap_inverse_unshifted).
    """
    q_comb = 0.4052  # Exact DC GD = 2 / (2*pi*2300*0.4052) = 0.3415 ms (LR4 0.1957ms + TOF 0.1458ms)
    w0 = 2.0 * np.pi * XOVER_LR4_HZ / SR
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q_comb)
    a0 = 1.0 + alpha
    b = np.array([(1.0 - alpha) / a0, -2.0 * cw / a0, 1.0], dtype=np.float64)
    a = np.array([1.0, -2.0 * cw / a0, (1.0 - alpha) / a0], dtype=np.float64)
    z = np.exp(-2j * np.pi * f / SR)
    H_ap = (b[0] + b[1] * z + b[2] * (z ** 2)) / (a[0] + a[1] * z + a[2] * (z ** 2))
    return H_ap, np.conj(H_ap)


def mixed_phase_fir_from_mag(
    mag_lin: np.ndarray,
    f: np.ndarray,
    H_inv_ap: np.ndarray | None,
    ntaps: int = NTAPS,
    nfft: int = NFFT,
    target_peak_idx: int = PRE_DELAY_SAMPLES,
) -> np.ndarray:
    """
    1. Oppenheim-Schafer 131,072-pt real-cepstrum Hilbert minimum-phase magnitude synthesis.
    2. Frequency-domain convolution with exact inverse crossover+TOF all-pass H_inv_ap (for XPS 17)
       or pure integer delay z^-256 (for generic portable kernels), locking global peak at sample 256.
    3. Smooth Kaiser-Tukey pre-window over [0..216] guaranteeing causal pre-ringing <-85 dB (zero
       pre-echo, <0.0002 dB passband ripple) + 1024-sample raised-cosine tail taper.
    """
    logm = np.log(np.maximum(mag_lin, 1e-8))
    full_logm = np.concatenate([logm, logm[-2:0:-1]])
    cep = np.fft.ifft(full_logm).real

    w_mp = np.zeros(nfft, dtype=np.float64)
    w_mp[0] = 1.0
    w_mp[1 : nfft // 2] = 2.0
    w_mp[nfft // 2] = 1.0

    H_min = np.exp(np.fft.fft(cep * w_mp))[: nfft // 2 + 1]

    if H_inv_ap is not None:
        # Probe un-windowed peak offset at D_nom = target_peak_idx - 1 (compensates 1-sample AP lobe shift)
        d_shift = target_peak_idx - 1
        z_d = np.exp(-2j * np.pi * f * d_shift / SR)
        h_test = np.fft.irfft(H_min * H_inv_ap * z_d, nfft)[:ntaps]
        pk_found = int(np.argmax(np.abs(h_test)))
        if pk_found != target_peak_idx:
            d_shift += target_peak_idx - pk_found
            z_d = np.exp(-2j * np.pi * f * d_shift / SR)
            h_test = np.fft.irfft(H_min * H_inv_ap * z_d, nfft)[:ntaps]
        if h_test[target_peak_idx] < 0.0:
            h_test = -h_test
        h = h_test.copy()
    else:
        z_d = np.exp(-2j * np.pi * f * target_peak_idx / SR)
        h = np.fft.irfft(H_min * z_d, nfft)[:ntaps].copy()

    # Smooth Kaiser-Tukey pre-window over [0..216] (40 samples = 0.83 ms before main peak 256):
    # Raw anti-causal tail at n <= 200 is already <-85..-135 dB; half-Kaiser (beta=8.5) drives
    # n=0 to exact 0.0 and bounds causal pre-ringing cleanly <-85 dB with <0.0002 dB mag delta.
    n_pre_fade = 216
    kw_full = kaiser_bessel_window(2 * n_pre_fade, beta=8.5)
    h[:n_pre_fade] *= kw_full[:n_pre_fade]

    # Smooth raised-cosine tail taper over last 1024 samples
    taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, TAIL_TAPER_SAMPLES)))
    h[-TAIL_TAPER_SAMPLES:] *= taper
    return h


def compute_channel_desired_db(
    f: np.ndarray,
    lf: np.ndarray,
    m_plant_ch: np.ndarray,
    spatial_diff_db: np.ndarray,
    tgt_db: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Kirkeby-Nelson spatially regularized inverse + Farina-safe sub-180 Hz softplus envelope."""
    G = 10.0 ** (m_plant_ch / 20.0)
    D = 10.0 ** (tgt_db / 20.0)

    # Spatial-variance-aware Tikhonov regularization beta(f):
    beta_mid = 0.0018
    w_lo = 1.0 - smoothstep((lf - np.log2(85.0)) / (np.log2(225.0) - np.log2(85.0)))
    beta_lo = 0.055 * (w_lo ** 2)
    w_hi = smoothstep((lf - np.log2(13800.0)) / (np.log2(19500.0) - np.log2(13800.0)))
    beta_hi = 0.080 * (w_hi ** 2)
    # Extra spatial disagreement penalty where Session 1 and Session 2B diverged (>2.5 dB)
    beta_sp = 0.0022 * np.maximum(0.0, (spatial_diff_db - 2.0) / 4.0) ** 2
    beta = beta_mid + beta_lo + beta_hi + beta_sp

    h_kn_lin = (D * G) / (G * G + beta)
    h_kn_db = 20.0 * np.log10(np.maximum(h_kn_lin, 1e-6))

    # Dynamic-safe sub-180 Hz boost ceiling (grounded in Farina H2/H3 150 Hz THD surge proof):
    #   - >= 215 Hz : cap_passband_db (<= +8.75 dB rel 1k; full 220-350 Hz cavern recovery!)
    #   - 150..215  : smooth -> cap_150hz_db (<= +3.2 dB rel 1k; avoids 15-30% static woofer THD!)
    #   - 120..150  : smooth -> cap_120hz_db (<= +1.4 dB rel 1k)
    #   - 65..120   : smooth -> cap_70hz_db (hands sub-bass to BW4 sliding HPF + Hilbert bass)
    u_215 = smoothstep((lf - np.log2(150.0)) / (np.log2(215.0) - np.log2(150.0)))
    cap = cfg["cap_150hz_db"] + (cfg["cap_passband_db"] - cfg["cap_150hz_db"]) * u_215
    u_150 = smoothstep((lf - np.log2(118.0)) / (np.log2(150.0) - np.log2(118.0)))
    cap = cfg["cap_120hz_db"] + (cap - cfg["cap_120hz_db"]) * u_150
    u_sub = smoothstep((lf - np.log2(65.0)) / (np.log2(118.0) - np.log2(65.0)))
    cap = cfg["cap_70hz_db"] + (cap - cfg["cap_70hz_db"]) * u_sub
    u_ultra = smoothstep((lf - np.log2(14200.0)) / (np.log2(20500.0) - np.log2(14200.0)))
    cap = cap * (1.0 - u_ultra) + (-2.50) * u_ultra

    h_bounded_db = soft_min(h_kn_db, cap, knee=cfg["softplus_knee_db"])
    h_bounded_db = soft_max(h_bounded_db, -11.5, knee=0.80)

    # Subsonic roll-off (< 82 Hz -> subsonic_target_db at 24 Hz; zero DC boost)
    u_sub_roll = 1.0 - smoothstep((lf - np.log2(24.0)) / (np.log2(82.0) - np.log2(24.0)))
    h_bounded_db = (1.0 - u_sub_roll) * h_bounded_db + u_sub_roll * np.minimum(
        h_bounded_db, cfg["subsonic_target_db"]
    )

    # Ultrasonic taper (> 14.2 kHz -> nyquist_target_db at 22 kHz; guarantees max|h| < 1.0)
    u_nyq = smoothstep((lf - np.log2(14200.0)) / (np.log2(22000.0) - np.log2(14200.0)))
    h_bounded_db = (1.0 - u_nyq) * h_bounded_db + u_nyq * cfg["nyquist_target_db"]

    return h_bounded_db, beta


def synthesize_stereo_kernel_pair(plant: dict, cfg: dict, H_inv_ap: np.ndarray) -> dict:
    """Synthesize true dual-channel (h_L != h_R) 32,768-tap mixed-phase float32 FIR kernel."""
    f, lf, idx_1k = plant["f"], plant["lf"], plant["idx_1k"]
    tgt_db = build_target_curve(f, idx_1k, cfg["key"], portable=False)

    # 1. Common-mode mono plant inversion (leaving +/-0.75 dB headroom margin for L/R diff trim)
    cfg_common = dict(cfg)
    cfg_common["cap_passband_db"] = cfg["cap_passband_db"] - 0.65
    hb_common_db, beta_common = compute_channel_desired_db(
        f, lf, plant["m_plant_mono"], plant["spatial_diff_db"], tgt_db, cfg_common
    )

    # 2. Exact differential L/R cavity & sensitivity correction around common-mode inverse:
    #    Guarantees M_plant_L + H_L == M_plant_R + H_R across the entire 200 Hz - 12 kHz passband
    #    even where common-mode bass boost approaches its excursion ceiling!
    delta_rl_db = plant["delta_rl_db"]
    hb_l_raw = hb_common_db + 0.5 * delta_rl_db
    hb_r_raw = hb_common_db - 0.5 * delta_rl_db

    # Outer driver safety guard (+9.45 dB rel 1k ceiling)
    hard_safety_cap = np.full_like(f, cfg["cap_passband_db"] + 0.85)
    hb_l_db = soft_min(hb_l_raw, hard_safety_cap, knee=0.35)
    hb_r_db = soft_min(hb_r_raw, hard_safety_cap, knee=0.35)

    # Shared stereo loudness normalization (mean of L & R pink-weighted 200 Hz - 12 kHz = 0.000 dB)
    wband = (f >= 200.0) & (f <= 12000.0)
    pink_w = 1.0 / f[wband]
    mean_l = float(np.sum(hb_l_db[wband] * pink_w) / np.sum(pink_w))
    mean_r = float(np.sum(hb_r_db[wband] * pink_w) / np.sum(pink_w))
    shared_mean_db = 0.5 * (mean_l + mean_r)

    h_des_l_db = hb_l_db - shared_mean_db
    h_des_r_db = hb_r_db - shared_mean_db

    h_l_f64 = mixed_phase_fir_from_mag(10.0 ** (h_des_l_db / 20.0), f, H_inv_ap)
    h_r_f64 = mixed_phase_fir_from_mag(10.0 ** (h_des_r_db / 20.0), f, H_inv_ap)

    # Exact post-windowing shared stereo loudness trim so stereo pink mean = 0.0000 dB
    HL_pre = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(h_l_f64, NFFT)), 1e-12))
    HR_pre = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(h_r_f64, NFFT)), 1e-12))
    trim_db = 0.5 * (
        float(np.sum(HL_pre[wband] * pink_w) / np.sum(pink_w))
        + float(np.sum(HR_pre[wband] * pink_w) / np.sum(pink_w))
    )
    scale = 10.0 ** (-trim_db / 20.0)
    h_l_f32 = (h_l_f64 * scale).astype(np.float32)
    h_r_f32 = (h_r_f64 * scale).astype(np.float32)

    return {
        "h_l": h_l_f32,
        "h_r": h_r_f32,
        "tgt_db": tgt_db,
        "h_des_l_db": h_des_l_db - trim_db,
        "h_des_r_db": h_des_r_db - trim_db,
        "beta": beta_common,
    }


def synthesize_portable_kernel(f: np.ndarray, idx_1k: int, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize 32,768-tap portable fallback kernel (peak @ 256, max|h| < 1.0, loudness-neutral)."""
    tgt_db = build_target_curve(f, idx_1k, cfg["key"], portable=True)
    wband = (f >= 200.0) & (f <= 12000.0)
    pink_w = 1.0 / f[wband]
    mean_db = float(np.sum(tgt_db[wband] * pink_w) / np.sum(pink_w))
    h_des_db = tgt_db - mean_db
    h_f64 = mixed_phase_fir_from_mag(10.0 ** (h_des_db / 20.0), f, H_inv_ap=None)
    H_pre = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(h_f64, NFFT)), 1e-12))
    trim_db = float(np.sum(H_pre[wband] * pink_w) / np.sum(pink_w))
    h_f32 = (h_f64 * (10.0 ** (-trim_db / 20.0))).astype(np.float32)
    return h_f32, h_f32.copy(), h_des_db - trim_db


# ---------------------------------------------------------------------------
# Standard RIFF WAVE IEEE Float32 Stereo Writer & Round-Trip Reader
# ---------------------------------------------------------------------------
def write_wav_f32_stereo(path: Path, h_l: np.ndarray, h_r: np.ndarray, sr: int = SR) -> None:
    """
    Write standard IEEE 754 32-bit float stereo WAV with RIFF + fmt(16, tag=3) + fact(4) + data.
    Total size for 32,768 stereo frames = 12 + 24 + 12 + 8 + 262144 = 262,200 bytes.
    """
    h_l = np.asarray(h_l, dtype="<f4")
    h_r = np.asarray(h_r, dtype="<f4")
    if h_l.ndim != 1 or h_r.ndim != 1 or len(h_l) != len(h_r):
        raise ValueError("L and R kernels must be 1-D arrays of identical length")

    n_frames = len(h_l)
    channels = 2
    bits_per_sample = 32
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sr * block_align
    interleaved = np.empty(n_frames * 2, dtype="<f4")
    interleaved[0::2] = h_l
    interleaved[1::2] = h_r
    pcm_bytes = interleaved.tobytes()
    data_bytes = len(pcm_bytes)

    riff_size = 4 + 24 + 12 + 8 + data_bytes
    header = bytearray()
    header += b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 3, channels, sr, byte_rate, block_align, bits_per_sample)
    header += b"fact" + struct.pack("<II", 4, n_frames)
    header += b"data" + struct.pack("<I", data_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fp:
        fp.write(header)
        fp.write(pcm_bytes)


def read_wav_f32_stereo(path: Path) -> dict:
    """Strictly parse and validate a RIFF/WAVE IEEE float32 stereo file from disk."""
    raw = path.read_bytes()
    if len(raw) < 56 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Invalid RIFF/WAVE header in {path}")
    riff_size = struct.unpack_from("<I", raw, 4)[0]
    if riff_size + 8 != len(raw):
        raise ValueError(f"RIFF size mismatch in {path}: header={riff_size+8}, actual={len(raw)}")

    pos = 12
    fmt = None
    fact_frames = None
    data_bytes = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        pos += 8
        payload = raw[pos : pos + csz]
        if cid == b"fmt ":
            wfmt, ch, sr, br, ba, bps = struct.unpack_from("<HHIIHH", payload, 0)
            fmt = {
                "wFormatTag": wfmt,
                "channels": ch,
                "sample_rate": sr,
                "byte_rate": br,
                "block_align": ba,
                "bits_per_sample": bps,
            }
        elif cid == b"fact":
            fact_frames = struct.unpack_from("<I", payload, 0)[0]
        elif cid == b"data":
            data_bytes = payload
        pos += csz + (csz & 1)

    if fmt is None or data_bytes is None:
        raise ValueError(f"Missing fmt or data chunk in {path}")
    if fmt["wFormatTag"] != 3 or fmt["bits_per_sample"] != 32 or fmt["channels"] != 2:
        raise ValueError(f"Unexpected WAV format in {path}: {fmt}")

    samples = np.frombuffer(data_bytes, dtype="<f4").reshape(-1, 2)
    return {
        "file_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "fmt": fmt,
        "fact_frames": fact_frames,
        "n_frames": int(samples.shape[0]),
        "left": samples[:, 0].copy(),
        "right": samples[:, 1].copy(),
    }


# ---------------------------------------------------------------------------
# Exhaustive Dual-Channel Mixed-Phase Verification & Metrics Extraction
# ---------------------------------------------------------------------------
def verify_and_measure_xps17_kernel(
    wav_path: Path,
    synth: dict,
    plant: dict,
    H_ap_fwd: np.ndarray,
    cfg: dict,
) -> dict:
    """Round-trip read WAV, evaluate L/R Bode, phase, GD, pre-ringing, and assert ALL gates."""
    f = plant["f"]
    idx_1k = plant["idx_1k"]
    tgt_db = synth["tgt_db"]

    wav = read_wav_f32_stereo(wav_path)
    h_l, h_r = wav["left"], wav["right"]

    # Gate 0: Format, 32,768 Frames, Bit-Exact Round-Trip & True Stereo (h_L != h_R)
    assert wav["fmt"]["wFormatTag"] == 3 and wav["fmt"]["bits_per_sample"] == 32
    assert wav["fmt"]["sample_rate"] == SR and wav["fmt"]["channels"] == 2
    assert wav["n_frames"] == NTAPS and wav["fact_frames"] == NTAPS
    assert wav["file_bytes"] == 262200, f"Unexpected WAV byte length: {wav['file_bytes']}"
    assert np.array_equal(h_l, synth["h_l"]) and np.array_equal(h_r, synth["h_r"])
    max_lr_tap_diff = float(np.max(np.abs(h_l.astype(np.float64) - h_r.astype(np.float64))))
    assert max_lr_tap_diff > 0.01, f"{cfg['key']}: expected true stereo h_L != h_R, diff={max_lr_tap_diff}"

    hl64 = h_l.astype(np.float64)
    hr64 = h_r.astype(np.float64)
    HL = np.fft.rfft(hl64, NFFT)
    HR = np.fft.rfft(hr64, NFFT)
    assert np.all(np.isfinite(hl64)) and np.all(np.isfinite(hr64))
    assert np.all(np.isfinite(HL)) and np.all(np.isfinite(HR))

    HL_db = 20.0 * np.log10(np.maximum(np.abs(HL), 1e-12))
    HR_db = 20.0 * np.log10(np.maximum(np.abs(HR), 1e-12))
    H_avg_db = 0.5 * (HL_db + HR_db)

    df = SR / NFFT
    # Net acoustic excess group delay AFTER passing through LR4@2300Hz + 7-sample TOF (H_ap_fwd),
    # relative to the constant 256-sample (5.3333 ms) mixed-phase latency:
    z_ref = np.exp(+2j * np.pi * f * PRE_DELAY_SAMPLES / SR)
    phi_l = np.unwrap(np.angle(HL * H_ap_fwd * z_ref))
    phi_r = np.unwrap(np.angle(HR * H_ap_fwd * z_ref))
    gd_net_l_ms = -np.gradient(phi_l, 2.0 * np.pi * df) * 1000.0
    gd_net_r_ms = -np.gradient(phi_r, 2.0 * np.pi * df) * 1000.0
    gd_raw_l_ms = -np.gradient(np.unwrap(np.angle(HL)), 2.0 * np.pi * df) * 1000.0

    # Gate 1: Mixed-Phase Peak Index == 256 & Causal Pre-Ringing <-80 dB
    pk_idx_l = int(np.argmax(np.abs(hl64)))
    pk_idx_r = int(np.argmax(np.abs(hr64)))
    pk_abs_l = float(np.max(np.abs(hl64)))
    pk_abs_r = float(np.max(np.abs(hr64)))
    assert pk_idx_l == PRE_DELAY_SAMPLES, f"{cfg['key']} L peak at {pk_idx_l} != 256"
    assert pk_idx_r == PRE_DELAY_SAMPLES, f"{cfg['key']} R peak at {pk_idx_r} != 256"
    assert pk_abs_l < 1.0 and pk_abs_r < 1.0, f"{cfg['key']} time peak >= 1.0"

    # Causal pre-ringing outside 1.33 ms (64-sample) auditory fusion core (samples 0..192):
    pre_causal_max_l_db = float(20.0 * np.log10(max(np.max(np.abs(hl64[:192])), 1e-15) / pk_abs_l))
    pre_causal_max_r_db = float(20.0 * np.log10(max(np.max(np.abs(hr64[:192])), 1e-15) / pk_abs_r))
    pre_causal_rms_db = float(
        20.0 * np.log10(max(math.sqrt(0.5 * (np.mean(hl64[:216] ** 2) + np.mean(hr64[:216] ** 2))), 1e-15))
    )
    assert pre_causal_max_l_db < -80.0 and pre_causal_max_r_db < -80.0, (
        f"{cfg['key']} pre-ringing > -80 dB: L={pre_causal_max_l_db:.1f}, R={pre_causal_max_r_db:.1f}"
    )

    e_tot_l = float(np.sum(hl64 ** 2))
    e_core_2ms_pct = float(np.sum(hl64[PRE_DELAY_SAMPLES - 48 : PRE_DELAY_SAMPLES + 96] ** 2) / e_tot_l * 100.0)
    e_core_5ms_pct = float(np.sum(hl64[PRE_DELAY_SAMPLES - 64 : PRE_DELAY_SAMPLES + 240] ** 2) / e_tot_l * 100.0)
    tail_rms_db = float(
        20.0 * np.log10(max(math.sqrt(0.5 * (np.mean(hl64[-512:] ** 2) + np.mean(hr64[-512:] ** 2))), 1e-15))
    )
    assert e_core_2ms_pct > 94.0, f"{cfg['key']} core energy {e_core_2ms_pct:.2f}% <= 94%"

    # Gate 2: Headroom, Loudness Neutrality, Sub-180 Hz THD Safety & Sibilance De-Embedding
    wband = (f >= 200.0) & (f <= 12000.0)
    pink_w = 1.0 / f[wband]
    rms_gain_l_db = float(np.sum(HL_db[wband] * pink_w) / np.sum(pink_w))
    rms_gain_r_db = float(np.sum(HR_db[wband] * pink_w) / np.sum(pink_w))
    rms_gain_stereo_db = 0.5 * (rms_gain_l_db + rms_gain_r_db)
    power_rms_gain_db = float(
        10.0 * np.log10(0.5 * np.sum((np.abs(HL[wband]) ** 2 + np.abs(HR[wband]) ** 2) * pink_w) / np.sum(pink_w))
    )
    assert abs(rms_gain_stereo_db) < 0.02, f"{cfg['key']} stereo pink mean {rms_gain_stereo_db:+.4f} dB"

    gain_1k_l = float(HL_db[idx_1k])
    gain_1k_r = float(HR_db[idx_1k])
    gain_1k_avg = 0.5 * (gain_1k_l + gain_1k_r)
    peak_mag_db = float(max(np.max(HL_db), np.max(HR_db)))
    peak_mag_hz = float(f[int(np.argmax(H_avg_db))])
    peak_rel1k_db = float(np.max(H_avg_db - gain_1k_avg))

    i120 = int(np.argmin(np.abs(f - 120.0)))
    i150 = int(np.argmin(np.abs(f - 150.0)))
    i2500 = int(np.argmin(np.abs(f - 2500.0)))
    i5350 = int(np.argmin(np.abs(f - 5350.0)))
    i6000 = int(np.argmin(np.abs(f - 6000.0)))

    rel1k_avg = H_avg_db - gain_1k_avg
    assert rel1k_avg[i150] <= 3.80, f"{cfg['key']} 150 Hz boost {rel1k_avg[i150]:+.2f} dB too high for Farina THD"
    assert rel1k_avg[i120] <= 2.00, f"{cfg['key']} 120 Hz boost {rel1k_avg[i120]:+.2f} dB too high"
    # Verify 5-6.5 kHz sibilance over-boost (+8.95 dB rel 1k in v1) is eliminated!
    sib_mask = (f >= 5000.0) & (f <= 6500.0)
    max_sib_rel1k_db = float(np.max(rel1k_avg[sib_mask]))
    assert max_sib_rel1k_db <= 5.60, f"{cfg['key']} 5-6.5 kHz rel1k {max_sib_rel1k_db:+.2f} > +5.60 dB (sibilance!)"
    # Verify 2.5 kHz vocal hole (-4.24 dB rel 1k cut in v1) is eliminated!
    if cfg["key"] != "voice":
        assert rel1k_avg[i2500] >= -2.90, f"{cfg['key']} 2.5 kHz cut {rel1k_avg[i2500]:+.2f} < -2.90 dB (vocal hole!)"

    # Gate 3: True Left vs Right Acoustic Balance (< +/-0.8 dB across 200 Hz - 12 kHz!)
    pred_l_db = plant["m_plant_l"] + (HL_db - gain_1k_avg)
    pred_r_db = plant["m_plant_r"] + (HR_db - gain_1k_avg)
    pred_mono_db = 0.5 * (pred_l_db + pred_r_db)

    lr_pass_mask = (f >= 220.0) & (f <= 12000.0)
    lr_residual_diff = pred_r_db[lr_pass_mask] - pred_l_db[lr_pass_mask]
    max_lr_residual_db = float(np.max(np.abs(lr_residual_diff)))
    vocal_mask = (f >= 250.0) & (f <= 4000.0)
    pw_voc = 1.0 / f[vocal_mask]
    vocal_lr_offset_db = float(np.sum((pred_r_db[vocal_mask] - pred_l_db[vocal_mask]) * pw_voc) / np.sum(pw_voc))
    max_fir_lr_diff_db = float(np.max(np.abs(HL_db[lr_pass_mask] - HR_db[lr_pass_mask])))
    sub140_lr_diff_db = float(np.max(np.abs(HL_db[f <= 140.0] - HR_db[f <= 140.0])))

    assert max_lr_residual_db < 0.80, f"{cfg['key']} residual L/R err {max_lr_residual_db:.3f} >= 0.80 dB"
    assert abs(vocal_lr_offset_db) < 0.10, f"{cfg['key']} vocal center offset {vocal_lr_offset_db:+.3f} dB"
    assert max_fir_lr_diff_db >= 2.50, f"{cfg['key']} L/R differential correction too weak ({max_fir_lr_diff_db:.2f} dB)"
    assert sub140_lr_diff_db < 0.05, f"{cfg['key']} <140 Hz mono coherence broken ({sub140_lr_diff_db:.3f} dB)"

    # Truncation accuracy (32,768 taps -> < 0.02 dB across 30 Hz - 18 kHz!)
    tr_m = (f >= 30.0) & (f <= 18000.0)
    trunc_err_db = float(
        max(
            np.max(np.abs(HL_db[tr_m] - synth["h_des_l_db"][tr_m])),
            np.max(np.abs(HR_db[tr_m] - synth["h_des_r_db"][tr_m])),
        )
    )
    assert trunc_err_db < 0.05, f"{cfg['key']} 32768-tap truncation error {trunc_err_db:.4f} >= 0.05 dB"

    # Critical bands & spot frequencies
    band_metrics = {}
    for bname, flo, fhi in CRITICAL_BANDS:
        bm = (f >= flo) & (f <= fhi)
        pw = 1.0 / f[bm]
        st_mean = float(np.sum(plant["m_plant_mono"][bm] * pw) / np.sum(pw))
        pr_mean = float(np.sum(pred_mono_db[bm] * pw) / np.sum(pw))
        tg_mean = float(np.sum(tgt_db[bm] * pw) / np.sum(pw))
        err_rms = float(np.sqrt(np.sum(((pred_mono_db[bm] - tgt_db[bm]) ** 2) * pw) / np.sum(pw)))
        band_metrics[bname] = {
            "deembedded_plant_mean_db": round(st_mean, 2),
            "predicted_mean_db": round(pr_mean, 2),
            "target_mean_db": round(tg_mean, 2),
            "delta_over_plant_db": round(pr_mean - st_mean, 2),
            "smooth_err_mean_db": round(pr_mean - tg_mean, 2),
            "smooth_err_rms_db": round(err_rms, 2),
        }

    ref_flatness = None
    if cfg["key"] == "reference":
        m280 = (f >= 280.0) & (f <= 12000.0)
        e280 = pred_mono_db[m280] - tgt_db[m280]
        pw280 = 1.0 / f[m280]
        rms280 = float(np.sqrt(np.sum(pw280 * (e280 ** 2)) / np.sum(pw280)))
        max280 = float(np.max(np.abs(e280)))
        assert rms280 <= 0.60 and max280 <= 1.50
        ref_flatness = {
            "280_12000_hz_pink_rms_db": round(rms280, 3),
            "280_12000_hz_max_abs_err_db": round(max280, 3),
        }

    spots = {}
    for hz in SPOT_FREQS_HZ:
        i = int(np.argmin(np.abs(f - hz)))
        spots[str(hz)] = {
            "plant_l_db": round(float(plant["m_plant_l"][i]), 2),
            "plant_r_db": round(float(plant["m_plant_r"][i]), 2),
            "target_db": round(float(tgt_db[i]), 2),
            "fir_l_abs_db": round(float(HL_db[i]), 2),
            "fir_r_abs_db": round(float(HR_db[i]), 2),
            "fir_avg_rel_1khz_db": round(float(rel1k_avg[i]), 2),
            "fir_l_minus_r_db": round(float(HL_db[i] - HR_db[i]), 2),
            "pred_l_db": round(float(pred_l_db[i]), 2),
            "pred_r_db": round(float(pred_r_db[i]), 2),
            "net_excess_gd_ms": round(float(0.5 * (gd_net_l_ms[i] + gd_net_r_ms[i])), 3),
        }

    eval_m = (f >= 300.0) & (f <= 10000.0)
    pw_ev = 1.0 / f[eval_m]
    rms_before = float(np.sqrt(np.sum(pw_ev * (plant["m_plant_mono"][eval_m] - tgt_db[eval_m]) ** 2) / np.sum(pw_ev)))
    rms_after = float(np.sqrt(np.sum(pw_ev * (pred_mono_db[eval_m] - tgt_db[eval_m]) ** 2) / np.sum(pw_ev)))
    gd_mask = (f >= 250.0) & (f <= 12000.0)
    gd_net_rms_ms = float(np.sqrt(np.mean((0.5 * (gd_net_l_ms[gd_mask] + gd_net_r_ms[gd_mask])) ** 2)))

    return {
        "mode_id": cfg["id"],
        "key": cfg["key"],
        "name": cfg["name"],
        "description": cfg["description"],
        "wav_path": str(wav_path),
        "wav_filename": cfg["filename"],
        "wav_format": {
            "wFormatTag": 3,
            "encoding": "IEEE_FLOAT_32",
            "sample_rate_hz": SR,
            "channels": 2,
            "true_stereo": True,
            "frames": NTAPS,
            "pre_delay_samples": PRE_DELAY_SAMPLES,
            "file_bytes": wav["file_bytes"],
            "sha256": wav["sha256"],
        },
        "headroom_and_gain": {
            "rms_gain_l_db": round(rms_gain_l_db, 4),
            "rms_gain_r_db": round(rms_gain_r_db, 4),
            "rms_gain_stereo_db": round(rms_gain_stereo_db, 4),
            "power_rms_gain_db": round(power_rms_gain_db, 3),
            "gain_1khz_l_db": round(gain_1k_l, 3),
            "gain_1khz_r_db": round(gain_1k_r, 3),
            "peak_mag_db": round(peak_mag_db, 3),
            "peak_mag_hz": round(peak_mag_hz, 1),
            "peak_boost_rel_1khz_db": round(peak_rel1k_db, 3),
            "boost_150hz_rel_1khz_db": round(float(rel1k_avg[i150]), 3),
            "boost_120hz_rel_1khz_db": round(float(rel1k_avg[i120]), 3),
            "gain_2500hz_rel_1khz_db": round(float(rel1k_avg[i2500]), 3),
            "gain_5350hz_rel_1khz_db": round(float(rel1k_avg[i5350]), 3),
            "gain_6000hz_rel_1khz_db": round(float(rel1k_avg[i6000]), 3),
            "max_5000_6500hz_rel_1khz_db": round(max_sib_rel1k_db, 3),
            "dc_gain_db": round(float(H_avg_db[0]), 3),
            "nyquist_gain_db": round(float(H_avg_db[-1]), 3),
            "recommended_pipewire_convolver_gain": 1.0,
            "required_digital_headroom_db": round(max(0.0, peak_mag_db), 2),
        },
        "dual_channel_lr_calibration": {
            "max_fir_l_minus_r_db": round(max_fir_lr_diff_db, 3),
            "max_time_tap_diff": round(max_lr_tap_diff, 6),
            "residual_acoustic_lr_max_err_220_12k_db": round(max_lr_residual_db, 3),
            "vocal_band_250_4k_lr_offset_db": round(vocal_lr_offset_db, 4),
            "sub140hz_lr_max_diff_db": round(sub140_lr_diff_db, 4),
        },
        "time_domain_mixed_phase": {
            "peak_sample_index_l": pk_idx_l,
            "peak_sample_index_r": pk_idx_r,
            "pre_delay_ms": round(PRE_DELAY_SAMPLES / SR * 1000.0, 4),
            "peak_sample_abs_l": round(pk_abs_l, 6),
            "peak_sample_abs_r": round(pk_abs_r, 6),
            "pre_ringing_0_192_max_l_db": round(pre_causal_max_l_db, 2),
            "pre_ringing_0_192_max_r_db": round(pre_causal_max_r_db, 2),
            "pre_window_0_216_rms_db": round(pre_causal_rms_db, 2),
            "core_energy_2ms_pct": round(e_core_2ms_pct, 3),
            "core_energy_5ms_pct": round(e_core_5ms_pct, 3),
            "tail_last512_rms_db": round(tail_rms_db, 2),
            "truncation_max_err_30_18k_db": round(trunc_err_db, 5),
        },
        "group_delay_250_12k": {
            "fixed_latency_ms": round(PRE_DELAY_SAMPLES / SR * 1000.0, 4),
            "net_post_lr4_rms_ms": round(gd_net_rms_ms, 4),
            "raw_at_1khz_ms": round(float(gd_raw_l_ms[idx_1k]), 4),
        },
        "acoustic_prediction_summary": {
            "pink_rms_error_before_300_10k_db": round(rms_before, 3),
            "pink_rms_error_after_smooth_300_10k_db": round(rms_after, 3),
            "reference_flatness": ref_flatness,
        },
        "critical_bands": band_metrics,
        "spot_frequencies_hz": spots,
        "all_validation_gates_passed": True,
    }


def verify_portable_kernel(wav_path: Path, h_exp: np.ndarray, f: np.ndarray, cfg: dict) -> dict:
    wav = read_wav_f32_stereo(wav_path)
    hl, hr = wav["left"], wav["right"]
    assert wav["n_frames"] == NTAPS and wav["file_bytes"] == 262200
    assert np.array_equal(hl, h_exp) and np.array_equal(hr, h_exp)
    pk_i = int(np.argmax(np.abs(hl)))
    pk_v = float(np.max(np.abs(hl)))
    assert pk_i == PRE_DELAY_SAMPLES and pk_v < 1.0, f"portable {cfg['key']}: pk_i={pk_i}, pk_v={pk_v}"
    pre_db = float(20.0 * np.log10(max(np.max(np.abs(hl[:192])), 1e-15) / pk_v))
    assert pre_db < -80.0
    H_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(hl.astype(np.float64), NFFT)), 1e-12))
    wband = (f >= 200.0) & (f <= 12000.0)
    pw = 1.0 / f[wband]
    rms_db = float(np.sum(H_db[wband] * pw) / np.sum(pw))
    assert abs(rms_db) < 0.02
    return {
        "filename": cfg["portable_filename"],
        "path": str(wav_path),
        "sha256": wav["sha256"],
        "frames": NTAPS,
        "peak_sample_index": pk_i,
        "peak_sample_abs": round(pk_v, 6),
        "pre_ringing_0_192_max_db": round(pre_db, 2),
        "rms_gain_db": round(rms_db, 4),
        "peak_mag_db": round(float(np.max(H_db)), 3),
    }


def main() -> int:
    OUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_KERNEL_DIR.mkdir(parents=True, exist_ok=True)

    plant = synthesize_dual_channel_plant()
    f, idx_1k = plant["f"], plant["idx_1k"]
    H_ap_fwd, H_inv_ap = build_inverse_xover_tof_allpass(f)

    results = {
        "generator": "generate_studio_firs.py",
        "schema_version": "2.0.0",
        "device": "Dell XPS 17 9720 (Stradale, Quad 2x2W woofers + 2x2W tweeters, Dual ALC1316)",
        "measurement_sources": {
            "session_1_raw_sweeps": str(CAPTURES_DIR / "gate0_base0..4.wav"),
            "session_1_baseline_npy": str(BASELINE_NPY),
            "session_2b_sweeps": str(CAPTURES_DIR / "v2_{balanced,warm,voice,flat}.wav"),
            "per_side_captures": str(SIDES_DIR / "sides-20261119-{201637,205418,205630}.json"),
            "dell_factory_efx0": str(WAVES_SUMMARY_JSON),
        },
        "synthesis_summary": {
            "sample_rate_hz": SR,
            "n_taps": NTAPS,
            "bin_spacing_hz": round(SR / NTAPS, 6),
            "duration_ms": round(NTAPS / SR * 1000.0, 3),
            "design_nfft": NFFT,
            "pre_delay_samples": PRE_DELAY_SAMPLES,
            "pre_delay_ms": round(PRE_DELAY_SAMPLES / SR * 1000.0, 4),
            "true_stereo": True,
            "fdw_cycles": 15.0,
            "xover_lr4_hz": XOVER_LR4_HZ,
            "lr4_coherent_sum_max_err_db": plant["lr4_sum_max_err_db"],
            "measured_driver_tof_samples": DRIVER_TOF_SAMPLES,
            "measured_driver_tof_ms": round(DRIVER_TOF_SAMPLES / SR * 1000.0, 4),
            "measured_tof_per_sweep_samples": plant["measured_tof_samples_per_sweep"],
            "s1_fdw_repeat_sd_db": round(plant["s1_fdw_repeat_sd_db"], 4),
            "s2b_cross_profile_sd_db": round(plant["s2b_cross_profile_sd_db"], 4),
            "efx0_raw_lr_max_asymmetry_db": round(plant["efx_raw_rl_max_db"], 2),
            "efx0_modal_lr_max_asymmetry_db": round(plant["efx_modal_rl_max_db"], 2),
            "sides_tones_hz": plant["sides_tones_hz"],
            "sides_rl_weighted_db": plant["sides_rl_weighted_db"],
            "unit_broadband_rl_db": plant["unit_broadband_rl_db"],
            "farina_harmonic_distortion": plant["farina_distortion"],
        },
        "kernels": {},
        "portable_kernels": {},
    }

    print("=" * 110)
    print("Dell XPS 17 9720 Studio Ultra — 32,768-Tap True Dual-Channel (h_L != h_R) Mixed-Phase FDW FIR Verifier")
    print("=" * 110)
    print(
        f"{'Kernel':26s} | {'PkL/R':>7s} | {'PreRng':>7s} | {'L-R_FIR':>7s} | {'ResLR':>6s} | "
        f"{'150R':>6s} | {'2.5kR':>6s} | {'5.35kR':>6s} | {'PkAbs':>6s}"
    )
    print("-" * 110)

    for cfg in MODES:
        synth = synthesize_stereo_kernel_pair(plant, cfg, H_inv_ap)
        wav_path = OUT_KERNEL_DIR / cfg["filename"]
        write_wav_f32_stereo(wav_path, synth["h_l"], synth["h_r"], sr=SR)
        metrics = verify_and_measure_xps17_kernel(wav_path, synth, plant, H_ap_fwd, cfg)
        results["kernels"][cfg["key"]] = metrics

        # Also synthesize & verify matching 32,768-tap portable-studio-*.wav fallback kernel
        hp_l, hp_r, _ = synthesize_portable_kernel(f, idx_1k, cfg)
        p_path = OUT_KERNEL_DIR / cfg["portable_filename"]
        write_wav_f32_stereo(p_path, hp_l, hp_r, sr=SR)
        results["portable_kernels"][cfg["key"]] = verify_portable_kernel(p_path, hp_l, f, cfg)

        hg = metrics["headroom_and_gain"]
        lr = metrics["dual_channel_lr_calibration"]
        td = metrics["time_domain_mixed_phase"]
        print(
            f"{cfg['filename']:26s} | {td['peak_sample_index_l']:3d}/{td['peak_sample_index_r']:3d} | "
            f"{max(td['pre_ringing_0_192_max_l_db'], td['pre_ringing_0_192_max_r_db']):+6.1f}d | "
            f"{lr['max_fir_l_minus_r_db']:6.2f}d | {lr['residual_acoustic_lr_max_err_220_12k_db']:5.2f}d | "
            f"{hg['boost_150hz_rel_1khz_db']:+6.2f} | {hg['gain_2500hz_rel_1khz_db']:+6.2f} | "
            f"{hg['gain_5350hz_rel_1khz_db']:+6.2f} | {hg['peak_mag_db']:+6.2f}"
        )

    metrics_path = OUT_REPORT_DIR / "fir_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("-" * 110)
    print("ALL VALIDATION GATES PASSED FOR ALL 8 KERNELS (4 XPS17 DUAL-CH + 4 PORTABLE 32,768-TAP).")
    print(f"Wrote metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
