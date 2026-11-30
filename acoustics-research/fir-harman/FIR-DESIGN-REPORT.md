# Dell XPS 17 9720 Studio Ultra Audio Stack — 32,768-Tap True Dual-Channel (`h_L != h_R`) Mixed-Phase FDW FIR Report

**Date:** 2026-11-29  
**Schema / Version:** `2.0.0` (`Studio Ultra` Unlimited-CPU Mastering Upgrade)  
**Scope:** Multi-Dataset Acoustic Inversion (455 Blue Yeti X Sweeps + Session 2B Deconvolution + Per-Side Captures + Dell Factory `EFX[0]`), Analytical `48 kHz LR4 @ 2300 Hz` Crossover De-Embedding & Excess-Phase Linearization, and Production `32,768`-Tap Stereo IEEE Float32 WAV Kernels  
**Hardware Plant:** Dell XPS 17 9720 (`Stradale`, quad `2 × 2 W` bottom-firing woofers `SPOL` + `2 × 2 W` top-firing tweeters `SPOR`, dual Realtek `ALC1316` SoundWire Links 1 & 2, span `S = 0.340 m`, listener distance `D = 0.550 m`)

---

## 1. Executive Summary & Deliverables Inventory

This report documents the `Studio Ultra` v2 upgrade from legacy mono-identical `4,096`-tap (`11.72 Hz` bin) minimum-phase kernels to **true dual-channel (`h_L != h_R`), `32,768`-tap (`1.4648 Hz` bin, `682.67 ms`) mixed-phase Frequency-Dependent Windowed (FDW) IEEE float32 WAV FIR kernels** across all four operating modes (`Studio Deep`, `Studio Spatial`, `Studio Reference`, `Studio Voice`) plus matching `32,768`-tap `portable-studio-*` fallback kernels.

All eight kernels are deterministically synthesized from **archived on-disk measurement datasets only** (zero microphone access, zero audio playback) by [`generate_studio_firs.py`](file:///home/akshaybapat/project/xps17-studio-audio/acoustics-research/fir-harman/generate_studio_firs.py) and verified in [`fir_metrics.json`](file:///home/akshaybapat/project/xps17-studio-audio/acoustics-research/fir-harman/fir_metrics.json).

### Production Kernel Inventory (`262,200 B` each, 48 kHz, 2-ch IEEE `FLOAT32`, `32,768` frames)

| Mode / Kernel | Path | `L != R` Max Diff | Peak Tap `L / R` | Pre-Ringing (`0..192`) | Residual Acoustic `L-R` | SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---|
| **Studio Deep** | [`xps17-studio-deep.wav`](file:///home/akshaybapat/project/xps17-studio-audio/acoustics-research/kernels/xps17-studio-deep.wav) | **`3.33 dB`** | `256 / 256` (`5.33 ms`) | **`-92.51 dB`** | **`0.47 dB`** (`< ±0.8 dB`) | `a151c29ca251...` |
| **Studio Spatial** | [`xps17-studio-spatial.wav`](file:///home/akshaybapat/project/xps17-studio-audio/acoustics-research/kernels/xps17-studio-spatial.wav) | **`3.40 dB`** | `256 / 256` (`5.33 ms`) | **`-93.23 dB`** | **`0.42 dB`** (`< ±0.8 dB`) | `2404e5e35b4e...` |
| **Studio Reference** | [`xps17-studio-reference.wav`](file:///home/akshaybapat/project/xps17-studio-audio/acoustics-research/kernels/xps17-studio-reference.wav) | **`3.51 dB`** | `256 / 256` (`5.33 ms`) | **`-93.23 dB`** | **`0.35 dB`** (`< ±0.8 dB`) | `48bb8a4deb94...` |
| **Studio Voice** | [`xps17-studio-voice.wav`](file:///home/akshaybapat/project/xps17-studio-audio/acoustics-research/kernels/xps17-studio-voice.wav) | **`3.40 dB`** | `256 / 256` (`5.33 ms`) | **`-93.02 dB`** | **`0.41 dB`** (`< ±0.8 dB`) | `320b3b0707cf...` |
| **Portable Fallbacks** | `portable-studio-{deep,spatial,reference,voice}.wav` | `0.00 dB` (generic) | `256 / 256` (`5.33 ms`) | **`-297.83 dB`** | `0.00 dB` | `max\|h\| = 0.78..0.85 < 1.0` |

---

## 2. Four Archived Datasets Synthesized (Solving All 4 `v1` Acoustic Defects)

### 2.1 Dataset A — 2-Session Spatial Fusion + 15-Cycle FDW (`gate0_base0..4.wav` + `baseline_curve.npy` + `v2_*.wav`)
- **Defect in `v1`:** Built solely from Session 1 `baseline_curve.npy`, where a single-position `L+R` comb peak (`+5.67 dB @ 2500 Hz` vs `+0.94 dB` in Session 2B) caused a `-4.24 dB` rel 1k cut that carved a **`-3.3 dB` midrange/vocal hole** at slightly shifted desk positions.
- **Fix in `v2`:** Applies **15-cycle Acourate-style Frequency-Dependent Windowing (`FDW-15`)** (`75.0 ms @ 200 Hz` resolving true `Q = 6–12` chassis modes at `1/12`-oct, tapering smoothly to `2.50 ms @ 6 kHz` direct-wave window) fused with deconvolved Session 2B (`0.119 dB` cross-profile SD across `300 Hz – 12 kHz`) and spatial-variance Tikhonov regularization $\beta_{\text{sp}}(f)$.
- **Verified Result:** `Studio Deep` cut at `2500 Hz` relaxes from `-4.24 dB` to **`-2.83 dB` rel 1k** (`-4.03 dB` abs vs `-7.45 dB` abs in `v1`), restoring **`+3.4 dB` natural upper-mid vocal body** while still cutting the position-invariant `+4.5 dB @ 1500 Hz` glare peak (`-4.52 dB` rel 1k -> `0.01 dB` target error).

### 2.2 Dataset B — Crossover-OFF (`0xC202=0x00`) -> Crossover-ON (`0xC202=0xC0`, `48 kHz LR4 @ 2300 Hz`) De-Embedding & Mixed-Phase Linearization
- **Defect in `v1`:** August sweeps ran with `0xC202 = 0x00` (hardware crossovers OFF), creating a full-range woofer+tweeter `-18.06 dB @ 5350 Hz` destructive interference null (`Δτ = +0.146 ms` / `7` samples measured across `gate0_base0..4.wav` + woofer inductance phase). Inverting that ghost null with `0xC202 = 0xC0` active over-boosted `5–6.5 kHz` sibilance by **`+3.5 to +5.5 dB`** (`+8.95 dB` rel 1k in `v1` Deep!).
- **Fix in `v2`:** De-embeds the `0xC202=0x00 -> 48 kHz LR4 @ 2300 Hz` transfer ratio (`|H_LP4 + H_HP4| = 1.000000 ± 7.7e-14 dB`) AND convolves the minimum-phase magnitude inverse with the exact conjugate excess-phase all-pass of `LR4 @ 2300 Hz` (`+0.196 ms`) + `7`-sample woofer-to-tweeter arrival lag (`+0.146 ms`, total `+0.342 ms`) anchored at sample **`256` (`5.3333 ms`)** with a `beta = 8.5` Kaiser-Tukey pre-window.
- **Verified Result:** `Studio Deep` `5350–6000 Hz` boost drops from `+8.87..+8.95 dB` rel 1k to **`+0.78..+1.40 dB` rel 1k** (**eliminating `+5.5 dB` sibilance glare** cleanly on both live `Stock Dell` and post-swap `48 kHz LR4`), with **`<-92.5 dB` causal pre-ringing** and **`0.256 ms` net post-crossover group delay RMS** (`250 Hz – 12 kHz`).

### 2.3 Dataset C — True Left vs Right (`ch0 = Left`, `ch1 = Right`) Cavity Asymmetry Calibration
- **Defect in `v1`:** Exported mono-duplicated `h_L == h_R`, leaving `4.5–9.97 dB` Left/Right internal chassis cavity resonances (`224, 290, 618, 915, 1395, 1878 Hz` in Dell factory `EFX[0]` and `sides-20261119-*.json`) uncompensated.
- **Fix in `v2`:** Decomposes common-mode mono inversion and differential L/R cavity + unit sensitivity correction (`sides-20261119` inverse-variance-weighted broadband `R - L = -0.60 dB` + regularized `EFX[0]` modal differential across `195–4200 Hz`, tapering strictly to `0.000 dB` below `150 Hz` to preserve `100%` sub-bass mono coherence).
- **Verified Result:** `max|H_L - H_R| = 3.33–3.51 dB` actively cancels L/R enclosure modes, collapsing residual predicted L/R acoustic mismatch across `220 Hz – 12 kHz` to **`0.35–0.47 dB`** (`vocal_band_250_4k_lr_offset = +0.016 dB`, locking center vocals dead-center!).

### 2.4 Dataset D — Dynamic-Safe Sub-180 Hz Slope (Farina Negative-Time `H2/H3` Constraint)
- **Measured Evidence:** Deconvolving negative-time Farina harmonic IRs (`Δt_2 = -1.308 s`, `Δt_3 = -2.074 s`) proves `150 Hz` micro-woofer `H2/H1` reaches **`13%–26.7%`** under static bass boost vs `< 0.7%` at `300 Hz`.
- **Fix in `v2`:** Caps static FIR boost at `150 Hz` to **`<= +3.22 dB` rel 1k** (`+2.02 dB` abs, down `-3.8 dB` from `v1`'s `+7.04 dB` rel 1k) and `120 Hz` to **`<= +1.44 dB` rel 1k**, handing sub-`180 Hz` extension cleanly to `dsp-engine`'s `BW4` `82 Hz` sliding HPF, `512`-tap linear-phase dynamic EQ, and `48 kHz` Hilbert analytic-signal harmonic synthesizer.

---

## 3. Master Verification Summary (`Studio Deep`, `Spatial`, `Reference`, `Voice`)

| Metric | Gate | `Studio Deep` | `Studio Spatial` | `Studio Reference` | `Studio Voice` |
|---|---|---:|---:|---:|---:|
| **Format / Frames / Bytes** | `FLOAT32`, 2ch, `32768f` | `262,200 B` (PASS) | `262,200 B` (PASS) | `262,200 B` (PASS) | `262,200 B` (PASS) |
| **Peak Sample `L / R`** | `== 256 / 256` (`5.33 ms`) | **`256 / 256`** | **`256 / 256`** | **`256 / 256`** | **`256 / 256`** |
| **Time Peak `max\|h\|` (`L / R`)** | `< 1.000` | `0.666 / 0.707` | `0.709 / 0.750` | `0.709 / 0.750` | `0.678 / 0.718` |
| **Pre-Ringing (`0..192`)** | **`< -80.0 dB`** | **`-92.51 dB`** | **`-93.23 dB`** | **`-93.23 dB`** | **`-93.02 dB`** |
| **32,768-Tap Truncation Err** | `< 0.05 dB` | **`0.0021 dB`** | **`0.0013 dB`** | **`0.0012 dB`** | **`0.0016 dB`** |
| **Stereo Pink Mean (`200–12k`)** | `0.00 ± 0.02 dB` | **`0.0000 dB`** | **`0.0000 dB`** | **`0.0000 dB`** | **`0.0000 dB`** |
| **Max `\|H_L - H_R\|` (`L != R`)** | `>= 2.50 dB` | **`3.33 dB`** | **`3.40 dB`** | **`3.51 dB`** | **`3.40 dB`** |
| **Residual `L-R` Acoustic Err** | **`< ±0.80 dB`** | **`0.47 dB`** | **`0.42 dB`** | **`0.35 dB`** | **`0.41 dB`** |
| **Vocal `250–4k` `L-R` Offset** | `< ±0.10 dB` | **`+0.016 dB`** | **`+0.014 dB`** | **`+0.012 dB`** | **`+0.014 dB`** |
| **`< 140 Hz` `L-R` Coherence** | `< 0.05 dB` | **`0.0001 dB`** | **`0.0001 dB`** | **`0.0001 dB`** | **`0.0001 dB`** |
| **`150 Hz` Boost (rel. 1 kHz)** | `<= +3.8 dB` (THD safe) | **`+3.22 dB`** | **`+2.92 dB`** | **`+2.52 dB`** | **`-0.48 dB`** |
| **`2500 Hz` Gain (rel. 1 kHz)** | `>= -2.9 dB` (no hole) | **`-2.83 dB`** | **`-2.42 dB`** | **`-2.35 dB`** | **`-0.52 dB`** |
| **`5350 Hz` Gain (rel. 1 kHz)** | `<= +5.6 dB` (no glare) | **`+1.40 dB`** | **`+2.41 dB`** | **`+2.22 dB`** | **`+1.11 dB`** |
| **Net Post-LR4 GD RMS (`250–12k`)** | Smooth | **`0.256 ms`** | **`0.259 ms`** | **`0.260 ms`** | **`0.265 ms`** |
| **Pink-RMS Err `300–10k` (After)** | Minimize | **`0.172 dB`** | **`0.145 dB`** | **`0.136 dB`** | **`0.145 dB`** |
