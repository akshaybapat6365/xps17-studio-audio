//! Hard-Real-Time End-to-End `f64` 7-Stage `Studio Ultra` (`v2.0`) DSP Engine (`StudioDspEngine`).
//!
//! Scientifically ordered zero-allocation `f64` signal chain (with `f32` LADSPA boundary & NO
//! internal dither so downstream PipeWire `softVolumes` + `S24_32LE triangular-hf` operates cleanly):
//! 0. AVX2 `f32 -> f64` boundary conversion (`cvt_f32_to_f64`) + NaN/Inf sanitization
//! 1. Closed-loop `ITU-R BS.1770-5` gated LUFS (`-58 LUFS` silence freeze) + physical volume ->
//!    `72 phon` ref 10-band `ISO 226:2023` contours + bounded `[-3.0, +8.5 dB]` auto-drive (`loudness`)
//! 2. Zero-delay 4-tier NUPOLS `f64` `32,768`-tap true-stereo (`h_L != h_R`) FIR convolver (`convolver`)
//! 3. `48 kHz` native `f64` `BW8` analytic-signal (Hilbert `I/Q`) harmonic bass (`-1.0` Band-3 polarity)
//!    + YIN chord-IMD gate + live SPL/HPF coupling + dynamic `195 Hz` chest warmth (`bass`)
//! 4. `512`-tap (`513`-tap symmetric, `256`-sample delay) `f64` linear-phase 5-band Dynamic EQ
//!    (`140 / 380 / 1800 / 5200 Hz`, `0.00 dB` vocal pumping!) (`dynamics`)
//! 5. Post-dynamics phase-matched `<160 Hz` Cauer/AP2 mono matrix (ZERO `415 Hz` panning inversion!)
//!    + `512`-tap `f64` head-shadowed nearfield `BACCH/FDTR` XTC (`151.8 µs`) + 8-tap Haas (`spatial`)
//! 6. `192 kHz` (`4x`) RK4 nonlinear Klippel woofer observer (`f_tc = 390 Hz, Q_tc = 1.48`)
//!    + per-sample slewed `BW4` sliding HPF (`82..158 Hz`) + dynamic `342.54 Hz` notch
//!    + `1.0 ms` (`48`-sample) lookahead + 2-node thermal guard (`excursion`)
//! 7. `8x` (`384 kHz`) linear-phase polyphase FIR `f64` 2nd-order `ADAA2` soft-knee + partial-linked
//!    (`100% <200 Hz`, `65% >200 Hz`) `-0.8 dBTP` true-peak mastering limiter (`limiter`)
//! 8. AVX2 `f64 -> f32` boundary conversion (`cvt_f64_to_f32`, NO internal dither!) + safety ceiling guard

use std::time::Instant;

use crate::bass::BassEngine;
use crate::config::{load_acoustics_bundle, ControlParams, StudioMode};
use crate::convolver::PartitionedConvolver;
use crate::dynamics::MultibandDynamics;
use crate::excursion::ExcursionGuard;
use crate::limiter::TruePeakLimiter;
use crate::loudness::Iso226Loudness;
use crate::simd::{cvt_f32_to_f64, cvt_f64_to_f32, FtzDazGuard};
use crate::spatial::SpatialEngine;

/// Fixed preallocated chunk size used for zero-allocation out-of-place & aliased stereo I/O.
pub const ENGINE_CHUNK_SIZE: usize = 256;

struct DspChain {
    loudness: Iso226Loudness,
    convolver: PartitionedConvolver,
    bass: BassEngine,
    dynamics: MultibandDynamics,
    spatial: SpatialEngine,
    excursion: ExcursionGuard,
    limiter: TruePeakLimiter,
    buf_l: [f64; ENGINE_CHUNK_SIZE],
    buf_r: [f64; ENGINE_CHUNK_SIZE],
    raw_mono: [f64; ENGINE_CHUNK_SIZE],
    voice_target_lufs: f64,
    default_target_lufs: f64,
}

impl DspChain {
    #[inline]
    fn mode_loudness_cfg(&self, mode: StudioMode) -> (f64, f64, bool) {
        match mode {
            StudioMode::Deep => (1.0, self.default_target_lufs, true),
            StudioMode::Spatial => (0.90, self.default_target_lufs, true),
            StudioMode::Reference => (0.65, self.default_target_lufs, false),
            StudioMode::Voice => (0.35, self.voice_target_lufs, true),
        }
    }

    #[inline]
    fn process_block_in_place(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        params: &ControlParams,
    ) {
        let total = left.len().min(right.len());
        if total == 0 {
            return;
        }

        let _ftz = FtzDazGuard::enter();
        let p = params.sanitized();

        let is_voice = p.mode == StudioMode::Voice;
        let (loudness_amount, target_lufs, auto_drive_en) = self.mode_loudness_cfg(p.mode);
        let ceiling_lin = 10.0_f32.powf(p.ceiling_dbfs / 20.0);

        self.convolver.select_slot(p.mode as usize);
        self.dynamics.set_mode_profile(p.mode as u8);

        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(ENGINE_CHUNK_SIZE);
            let l32 = &mut left[offset..offset + n];
            let r32 = &mut right[offset..offset + n];

            // Stage 0: AVX2 `f32 -> f64` entry conversion + NaN/Inf sanitization
            cvt_f32_to_f64(l32, &mut self.buf_l[..n]);
            cvt_f32_to_f64(r32, &mut self.buf_r[..n]);
            for i in 0..n {
                let lv = if self.buf_l[i].is_finite() {
                    self.buf_l[i]
                } else {
                    0.0
                };
                let rv = if self.buf_r[i].is_finite() {
                    self.buf_r[i]
                } else {
                    0.0
                };
                self.buf_l[i] = lv;
                self.buf_r[i] = rv;
                self.raw_mono[i] = 0.5 * (lv + rv);
            }

            let l = &mut self.buf_l[..n];
            let r = &mut self.buf_r[..n];

            // Stage 1: Closed-loop BS.1770-5 gated LUFS + 10-band ISO 226:2023 + bounded auto-drive
            self.loudness.process_block_f64(
                l,
                r,
                p.volume_db as f64,
                loudness_amount,
                target_lufs,
                auto_drive_en,
            );
            let live_spl_phon = self.loudness.current_spl_phon();

            // Stage 2: Zero-delay 4-tier NUPOLS `f64` 32,768-tap true-stereo (`h_L != h_R`) FIR
            self.convolver.process_block_f64(l, r);

            // Stage 3: `48 kHz` native `f64` analytic-signal Hilbert bass + YIN chord-IMD gate
            //          (runs strictly BEFORE Stage 6 Klippel sliding HPF!)
            let live_exc_fc = self.excursion.current_cutoff_hz();
            self.bass.process_block_f64(
                l,
                r,
                p.bass_depth as f64,
                p.warmth_body as f64,
                is_voice,
                live_spl_phon,
                live_exc_fc,
            );

            // Stage 4: `512`-tap (`256`-sample delay) `f64` linear-phase 5-band DynEQ
            self.dynamics.process_block_f64(l, r);

            // Stage 5: Post-dynamics phase-matched `<160 Hz` mono matrix + 512-tap BACCH XTC + Haas
            self.spatial
                .process_block_f64(l, r, p.stage_depth as f64, p.spatial_xtc as f64);

            // Stage 6: `192 kHz` RK4 nonlinear Klippel + `BW4` sliding HPF + `342.5 Hz` notch + 2-node thermal
            self.excursion.process_block_stage6_f64(
                l,
                r,
                &self.raw_mono[..n],
                p.excursion_guard as f64,
                p.physical_bass_hz as f64,
                p.volume_db as f64,
                p.drive_db as f64,
                p.ceiling_dbfs as f64,
            );

            // Stage 7: `8x` (`384 kHz`) polyphase FIR `ADAA2` partial-linked `-0.8 dBTP` true-peak limiter
            self.limiter
                .process_block_f64(l, r, p.drive_db as f64, p.ceiling_dbfs as f64);

            // Stage 8: Clean AVX2 `f64 -> f32` cast (NO internal 24-bit dither!) + final safety clamp
            cvt_f64_to_f32(l, l32);
            cvt_f64_to_f32(r, r32);
            for i in 0..n {
                let lv = if l32[i].is_finite() { l32[i] } else { 0.0 };
                let rv = if r32[i].is_finite() { r32[i] } else { 0.0 };
                l32[i] = lv.clamp(-ceiling_lin, ceiling_lin);
                r32[i] = rv.clamp(-ceiling_lin, ceiling_lin);
            }

            offset += n;
        }
    }

    /// Profiles per-stage execution time in nanoseconds across all 7 stages:
    /// `[loud, conv, bass, dyn, spat, exc, lim]`.
    fn process_block_profiled(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        params: &ControlParams,
    ) -> [u64; 7] {
        let n = left.len().min(right.len()).min(ENGINE_CHUNK_SIZE);
        if n == 0 {
            return [0; 7];
        }
        let l32 = &mut left[..n];
        let r32 = &mut right[..n];
        let _ftz = FtzDazGuard::enter();
        let p = params.sanitized();

        cvt_f32_to_f64(l32, &mut self.buf_l[..n]);
        cvt_f32_to_f64(r32, &mut self.buf_r[..n]);
        for i in 0..n {
            let lv = if self.buf_l[i].is_finite() {
                self.buf_l[i]
            } else {
                0.0
            };
            let rv = if self.buf_r[i].is_finite() {
                self.buf_r[i]
            } else {
                0.0
            };
            self.buf_l[i] = lv;
            self.buf_r[i] = rv;
            self.raw_mono[i] = 0.5 * (lv + rv);
        }

        let is_voice = p.mode == StudioMode::Voice;
        let (loudness_amount, target_lufs, auto_drive_en) = self.mode_loudness_cfg(p.mode);
        let l = &mut self.buf_l[..n];
        let r = &mut self.buf_r[..n];

        let mut ns = [0u64; 7];

        let t0 = Instant::now();
        self.loudness.process_block_f64(
            l,
            r,
            p.volume_db as f64,
            loudness_amount,
            target_lufs,
            auto_drive_en,
        );
        ns[0] = t0.elapsed().as_nanos() as u64;
        let live_spl_phon = self.loudness.current_spl_phon();

        let t1 = Instant::now();
        self.convolver.select_slot(p.mode as usize);
        self.convolver.process_block_f64(l, r);
        ns[1] = t1.elapsed().as_nanos() as u64;

        let t2 = Instant::now();
        let live_exc_fc = self.excursion.current_cutoff_hz();
        self.bass.process_block_f64(
            l,
            r,
            p.bass_depth as f64,
            p.warmth_body as f64,
            is_voice,
            live_spl_phon,
            live_exc_fc,
        );
        ns[2] = t2.elapsed().as_nanos() as u64;

        let t3 = Instant::now();
        self.dynamics.set_mode_profile(p.mode as u8);
        self.dynamics.process_block_f64(l, r);
        ns[3] = t3.elapsed().as_nanos() as u64;

        let t4 = Instant::now();
        self.spatial
            .process_block_f64(l, r, p.stage_depth as f64, p.spatial_xtc as f64);
        ns[4] = t4.elapsed().as_nanos() as u64;

        let t5 = Instant::now();
        self.excursion.process_block_stage6_f64(
            l,
            r,
            &self.raw_mono[..n],
            p.excursion_guard as f64,
            p.physical_bass_hz as f64,
            p.volume_db as f64,
            p.drive_db as f64,
            p.ceiling_dbfs as f64,
        );
        ns[5] = t5.elapsed().as_nanos() as u64;

        let t6 = Instant::now();
        self.limiter
            .process_block_f64(l, r, p.drive_db as f64, p.ceiling_dbfs as f64);
        ns[6] = t6.elapsed().as_nanos() as u64;

        cvt_f64_to_f32(l, l32);
        cvt_f64_to_f32(r, r32);
        let ceiling_lin = 10.0_f32.powf(p.ceiling_dbfs / 20.0);
        for i in 0..n {
            let lv = if l32[i].is_finite() { l32[i] } else { 0.0 };
            let rv = if r32[i].is_finite() { r32[i] } else { 0.0 };
            l32[i] = lv.clamp(-ceiling_lin, ceiling_lin);
            r32[i] = rv.clamp(-ceiling_lin, ceiling_lin);
        }
        ns
    }

    fn reset(&mut self) {
        self.loudness.reset();
        self.convolver.reset();
        self.bass.reset();
        self.dynamics.reset();
        self.spatial.reset();
        self.excursion.reset();
        self.limiter.reset();
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.raw_mono.fill(0.0);
    }
}

/// Complete hard-real-time `f64` `Studio Ultra` (`v2.0`) stereo DSP engine for the Dell XPS 17 9720.
pub struct StudioDspEngine {
    sample_rate: f64,
    chain: DspChain,
    scratch_l: [f32; ENGINE_CHUNK_SIZE],
    scratch_r: [f32; ENGINE_CHUNK_SIZE],
    kernel_from_disk: [bool; 4],
    params_from_disk: bool,
}

impl StudioDspEngine {
    /// Creates a new `Studio Ultra v2.0` DSP engine at `sample_rate` Hz.
    pub fn new(sample_rate: f64) -> Self {
        Self::new_with_fir(sample_rate, None, None)
    }

    /// Creates a new `Studio Ultra v2.0` DSP engine with an optional explicit FIR impulse override.
    pub fn new_with_fir(
        sample_rate: f64,
        fir_l: Option<&[f32]>,
        fir_r: Option<&[f32]>,
    ) -> Self {
        let fs = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            48_000.0
        };

        let bundle = load_acoustics_bundle(fs);

        let mut excursion = ExcursionGuard::new(fs);
        excursion.set_params(bundle.excursion_params);

        let mut bass = BassEngine::new(fs);
        bass.set_params(bundle.bass_params);

        let mut loudness = Iso226Loudness::new(fs);
        loudness.set_calibration(bundle.loudness_cal);

        let mut convolver = PartitionedConvolver::new();

        let mut kernel_from_disk = bundle.kernel_from_disk;
        if let Some(override_l) = fir_l {
            let override_r = fir_r.unwrap_or(override_l);
            for mode in StudioMode::ALL {
                convolver.load_impulse_slot(mode as usize, override_l, override_r);
            }
            kernel_from_disk = [true; 4];
        } else {
            for mode in StudioMode::ALL {
                let slot = mode as usize;
                let (ref ir_l, ref ir_r) = bundle.kernels[slot];
                convolver.load_impulse_slot_f64(slot, ir_l, ir_r);
            }
        }
        convolver.select_slot(StudioMode::Deep as usize);
        convolver.set_bypass(false);

        let mut dynamics = MultibandDynamics::new(fs);
        dynamics.set_mode_profile(StudioMode::Deep as u8);

        let spatial = SpatialEngine::new(fs);
        let limiter = TruePeakLimiter::new(fs);

        Self {
            sample_rate: fs,
            chain: DspChain {
                loudness,
                convolver,
                bass,
                dynamics,
                spatial,
                excursion,
                limiter,
                buf_l: [0.0; ENGINE_CHUNK_SIZE],
                buf_r: [0.0; ENGINE_CHUNK_SIZE],
                raw_mono: [0.0; ENGINE_CHUNK_SIZE],
                voice_target_lufs: bundle.loudness_cal.voice_target_lufs,
                default_target_lufs: bundle.loudness_cal.target_lufs,
            },
            scratch_l: [0.0; ENGINE_CHUNK_SIZE],
            scratch_r: [0.0; ENGINE_CHUNK_SIZE],
            kernel_from_disk,
            params_from_disk: bundle.params_from_disk,
        }
    }

    pub fn load_fir_for_mode(&mut self, mode: StudioMode, ir_l: &[f32], ir_r: &[f32]) {
        self.chain
            .convolver
            .load_impulse_slot(mode as usize, ir_l, ir_r);
        self.chain.convolver.set_bypass(false);
    }

    pub fn load_fir_all_modes(&mut self, ir_l: &[f32], ir_r: &[f32]) {
        for mode in StudioMode::ALL {
            self.chain
                .convolver
                .load_impulse_slot(mode as usize, ir_l, ir_r);
        }
        self.chain.convolver.set_bypass(false);
    }

    #[inline]
    pub fn set_convolver_bypass(&mut self, bypass: bool) {
        self.chain.convolver.set_bypass(bypass);
    }

    #[inline]
    pub fn is_convolver_bypassed(&self) -> bool {
        self.chain.convolver.is_bypassed()
    }

    #[inline]
    pub fn convolver_active_partitions(&self) -> usize {
        self.chain.convolver.active_partitions()
    }

    #[inline]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    #[inline]
    pub fn kernels_loaded_from_disk(&self) -> [bool; 4] {
        self.kernel_from_disk
    }

    #[inline]
    pub fn params_loaded_from_disk(&self) -> bool {
        self.params_from_disk
    }

    pub fn reset(&mut self) {
        self.chain.reset();
        self.scratch_l.fill(0.0);
        self.scratch_r.fill(0.0);
    }

    /// Exact total end-to-end sample delay across all stages (exported on LADSPA `"latency"` port!):
    /// `convolver (0 or 256) + dynamics (256) + spatial (64) + excursion (48) + limiter (64)`.
    #[inline]
    pub fn total_latency_samples(&self) -> usize {
        self.chain.convolver.total_delay_samples()
            + self.chain.dynamics.latency_samples()
            + self.chain.spatial.latency_samples()
            + self.chain.excursion.latency_samples()
            + self.chain.limiter.latency_samples()
    }

    #[inline]
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32], params: &ControlParams) {
        self.chain.process_block_in_place(left, right, params);
    }

    /// Profiles per-stage execution time in nanoseconds across all 7 stages:
    /// `[loud, conv, bass, dyn, spat, exc, lim]`.
    #[inline]
    pub fn process_block_profiled(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        params: &ControlParams,
    ) -> [u64; 7] {
        self.chain.process_block_profiled(left, right, params)
    }

    #[inline]
    pub fn process_stereo(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        params: &ControlParams,
    ) {
        let total = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        let mut offset = 0usize;
        while offset < total {
            let chunk = (total - offset).min(ENGINE_CHUNK_SIZE);
            self.scratch_l[..chunk].copy_from_slice(&in_l[offset..offset + chunk]);
            self.scratch_r[..chunk].copy_from_slice(&in_r[offset..offset + chunk]);
            self.chain.process_block_in_place(
                &mut self.scratch_l[..chunk],
                &mut self.scratch_r[..chunk],
                params,
            );
            out_l[offset..offset + chunk].copy_from_slice(&self.scratch_l[..chunk]);
            out_r[offset..offset + chunk].copy_from_slice(&self.scratch_r[..chunk]);
            offset += chunk;
        }
    }

    /// Raw-pointer stereo processing entry point for C/LADSPA hosts.
    ///
    /// # Safety
    /// Caller must ensure `in_l`, `in_r` are valid for reads of `frames` `f32` values and
    /// `out_l`, `out_r` are valid for writes of `frames` `f32` values.
    #[inline]
    pub unsafe fn process_raw_ptrs(
        &mut self,
        in_l: *const f32,
        in_r: *const f32,
        out_l: *mut f32,
        out_r: *mut f32,
        frames: usize,
        params: &ControlParams,
    ) {
        let mut offset = 0usize;
        while offset < frames {
            let chunk = (frames - offset).min(ENGINE_CHUNK_SIZE);
            core::ptr::copy_nonoverlapping(in_l.add(offset), self.scratch_l.as_mut_ptr(), chunk);
            core::ptr::copy_nonoverlapping(in_r.add(offset), self.scratch_r.as_mut_ptr(), chunk);

            self.chain.process_block_in_place(
                &mut self.scratch_l[..chunk],
                &mut self.scratch_r[..chunk],
                params,
            );

            core::ptr::copy_nonoverlapping(self.scratch_l.as_ptr(), out_l.add(offset), chunk);
            core::ptr::copy_nonoverlapping(self.scratch_r.as_ptr(), out_r.add(offset), chunk);
            offset += chunk;
        }
    }

    // ------------------------------------------------------------------------
    // Real-Time Safe Telemetry Getters
    // ------------------------------------------------------------------------

    #[inline]
    pub fn excursion_cutoff_hz(&self) -> f64 {
        self.chain.excursion.current_cutoff_hz()
    }

    #[inline]
    pub fn excursion_ratio(&self) -> f64 {
        self.chain.excursion.current_excursion_ratio()
    }

    #[inline]
    pub fn excursion_coil_temp_c(&self) -> f64 {
        self.chain.excursion.current_coil_temp_c()
    }

    #[inline]
    pub fn excursion_notch_db(&self) -> f64 {
        self.chain.excursion.current_notch_db()
    }

    #[inline]
    pub fn music_gate(&self) -> f32 {
        self.chain.bass.last_music_gate()
    }

    #[inline]
    pub fn chord_gate(&self) -> f32 {
        self.chain.bass.last_chord_gate()
    }

    #[inline]
    pub fn loudness_spl_phon(&self) -> f64 {
        self.chain.loudness.current_spl_phon()
    }

    #[inline]
    pub fn loudness_stream_lufs(&self) -> f64 {
        self.chain.loudness.current_stream_lufs()
    }

    #[inline]
    pub fn loudness_auto_drive_db(&self) -> f64 {
        self.chain.loudness.current_auto_drive_db()
    }

    #[inline]
    pub fn loudness_bass_boost_db(&self) -> f64 {
        self.chain.loudness.current_bass_boost_db()
    }

    #[inline]
    pub fn loudness_air_boost_db(&self) -> f64 {
        self.chain.loudness.current_air_boost_db()
    }

    #[inline]
    pub fn limiter_gr_db(&self) -> f32 {
        self.chain.limiter.last_gain_reduction_db()
    }

    #[inline]
    pub fn limiter_tp_dbfs(&self) -> f32 {
        self.chain.limiter.last_true_peak_dbfs()
    }

    #[inline]
    pub fn band5_gr_db(&self) -> [f32; 5] {
        self.chain.dynamics.band5_gain_reduction_db()
    }

    #[inline]
    pub fn band_gr_db(&self) -> [f32; 4] {
        self.chain.dynamics.band_gain_reduction_db()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;

    /// MANDATORY FULL-CHAIN UNIT TEST (`#73` item 3):
    /// Feeds hard-Left (`L = sin(2*pi*f*t), R = 0`) across `200 Hz .. 20 kHz` (explicitly
    /// including `415.35 Hz`!) through the complete `StudioDspEngine` with `FIR = impulse` and
    /// `XTC = 0`, asserting `|L_out| == 1.0 ± 0.02 dB` AND `|R_out| < -60 dB`!
    #[test]
    fn test_mandatory_full_chain_hard_left_panning_no_415hz_inversion_200hz_to_20khz() {
        let fs = 48_000.0;
        let impulse = [1.0f32];
        let mut engine = StudioDspEngine::new_with_fir(fs, Some(&impulse), Some(&impulse));

        // Exact Dirac-impulse chain latency: 0 (FIR) + 256 (DynEQ) + 64 (Spatial) + 48 (Excursion) + 64 (Limiter) = 432
        assert_eq!(engine.total_latency_samples(), 432);

        let params = ControlParams {
            mode: StudioMode::Reference,
            volume_db: -12.0, // 72 phon reference -> 0.000 dB ISO 226 contour
            bass_depth: 0.0,
            physical_bass_hz: 82.0,
            warmth_body: 0.0,
            stage_depth: 0.0,
            spatial_xtc: 0.0,
            drive_db: 0.0,
            ceiling_dbfs: -0.8,
            excursion_guard: 1.0, // BW4 @ 82 Hz active (restoring +3.01 dB vs LR4, -0.0035 dB @ 200 Hz!)
        };

        // Amplitude 0.10 (-20 dBFS, strictly linear below -16 dBFS Reference DynEQ knee & 0.80 limiter knee)
        let amp = 0.10f64;
        let freqs = [
            200.0, 250.0, 350.0, 415.35, 500.0, 1000.0, 2300.0, 5000.0, 10_000.0, 15_000.0,
            20_000.0,
        ];

        for &f in &freqs {
            engine.reset();
            let settle = 12_288usize;
            let meas = 8_192usize;
            let total = settle + meas;
            let mut l = vec![0.0f32; total];
            let mut r = vec![0.0f32; total];
            for i in 0..total {
                l[i] = (amp * (TAU * f * (i as f64) / fs).sin()) as f32;
            }
            engine.process_block(&mut l, &mut r, &params);

            let l_rms = (l[settle..]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                / (meas as f64))
                .sqrt();
            let r_rms = (r[settle..]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                / (meas as f64))
                .sqrt();
            let expected_rms = amp / core::f64::consts::SQRT_2;
            let l_err_db = 20.0 * (l_rms / expected_rms).log10();
            let r_leak_db = 20.0 * (r_rms / expected_rms).max(1.0e-12).log10();

            assert!(
                l_err_db.abs() <= 0.02,
                "Full-chain hard-Left at {f} Hz failed |L_out| == 1.0 ± 0.02 dB: err={l_err_db:+.5} dB"
            );
            assert!(
                r_leak_db < -60.0,
                "Full-chain hard-Left at {f} Hz failed |R_out| < -60 dB: leak={r_leak_db:.2} dB"
            );
        }
    }
}
