//! Dell XPS 17 9720 `Studio Ultra` (`v2.0`) End-to-End `f64` Audio DSP Engine.
//!
//! Hard-real-time audio engine combining:
//! - Hand-tuned x86_64 AVX2/FMA (`__m256d` + `__m256`) GNU Assembly kernels (`asm/xps17_avx2_kernels.S`)
//! - `f64` Cytomic ZDF-SVF, `BW4`, `LR4/AP2`, and 11th-order Cauer EMQF all-pass matrices (`svf`)
//! - Closed-loop `ITU-R BS.1770-5` gated LUFS + 10-band `ISO 226:2023` + bounded auto-drive (`loudness`)
//! - Zero-delay 4-tier NUPOLS `f64` `32,768`-tap true-stereo (`h_L != h_R`) FIR convolver (`convolver`)
//! - `48 kHz` native `f64` `BW8` analytic-signal Hilbert `I/Q` bass + YIN chord-IMD gate (`bass`)
//! - `512`-tap (`256`-sample delay) `f64` linear-phase 5-band Dynamic EQ (`dynamics`)
//! - Post-dynamics phase-matched `<160 Hz` mono matrix + `512`-tap `151.8 µs` BACCH/FDTR XTC + 8-tap Haas (`spatial`)
//! - `192 kHz` (`4x`) RK4 nonlinear Klippel (`f_tc=390 Hz`) + `BW4` sliding HPF + `342.5 Hz` notch + 2-node thermal guard (`excursion`)
//! - `8x` (`384 kHz`) polyphase FIR `f64` `ADAA2` partial-linked `-0.8 dBTP` true-peak limiter (`limiter`)
//! - LADSPA v1.1 hard-RT shared library ABI with Port 14 `"latency"` output (`ladspa`)

pub mod simd;
pub mod svf;
pub mod excursion;
pub mod bass;
pub mod convolver;
pub mod loudness;
pub mod dynamics;
pub mod spatial;
pub mod limiter;
pub mod config;
pub mod engine;
pub mod ladspa;

pub use config::{ControlParams, StudioMode};
pub use engine::StudioDspEngine;
