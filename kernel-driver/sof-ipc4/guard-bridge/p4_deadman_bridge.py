#!/usr/bin/env python3
"""SOF IPC4 `PCM 3` V/I Thermal Observer & Kernel P4 Deadman Bridge (`v7.2.15.3`).

Zero external dependencies (Python 3 standard library only).

Connects SOF IPC4 4-channel 48 kHz `PCM 3` (`Amp feedback`) V/I sensing and/or
`omarchy-speaker-guard` telemetry to the hardened `snd-soc-rt1316-sdw` v7.2.15.3
250 ms deadman watchdog ALSA controls AND publishes lock-free thermal telemetry
for `Studio Ultra` (`libxps17_studio_dsp.so`):
  - Left amplifier  (SoundWire Link 1): `rt1316-1 Guard Drive Unlock`
  - Right amplifier (SoundWire Link 2): `rt1316-2 Guard Drive Unlock`
  - Unlock heartbeat magic:             `0xdec1be15` (3737239061)
  - Explicit instant lock value:        `0`
  - Kernel deadman watchdog timeout:    `250 ms` (`RT1316_XPS17_GUARD_TIMEOUT_MS`)
  - Unlocked hardware target:           `0xC60F = 0x05` (+9.0 dB HV) +
                                        `0xD002/0xD004 = 0xA5` (-8.4375 dB, 0.00 dB loudness match)
  - Lock-free binary seqlock telemetry: `/dev/shm/xps17_amp_telemetry` (128 bytes)
  - Atomic JSON telemetry snapshot:     `$XDG_RUNTIME_DIR/xps17-amp-telemetry.json`

Fail-closed invariants (ALL must hold simultaneously to emit `0xdec1be15`):
  1. Trusted calibration (`calibration_trusted == True`, no PLACEHOLDER/PROVISIONAL).
  2. Non-colliding 4-channel IV-sense slot tags across Link 1 & Link 2 amps
     (`Amp 1 = 0xA0/0xB1`, `Amp 2 = 0xE4/0xF5`; rejects `0xA0/0xB1` collision).
  3. Valid, fresh `PCM 3` (`DP2`) IV-sense capture (`dp2_capture_active == True`,
     `age <= max_frame_age_ms < 250 ms`, `plausible == True`, `xrun_count == 0`,
     sample rate within `48000 Hz +/- 5%`).
  4. Hardware LR4 crossover active (`xover_reg == 0xC0`) AND IPC4 DRC fence intact
     (`drc_switch_off == True`).
  5. Voice-coil temperature strictly below `T_unlock_ceiling` (`70.0 C`), with
     `3.0 C` hysteresis (`<= 67.0 C` required to re-unlock), continuous healthy
     holdoff (`10.0 s`), and predicted steady-state check.
  6. Woofer excursion strictly below `0.90 * X_max` (re-enable at `<= 0.80 * X_max`).
  7. Playback stream active (`stream_active == True`); silence or missing `PCM 3`
     (`IPC3` boot) immediately locks (`0`) and fails safe without touching any mic.
"""
from __future__ import annotations

import abc
import argparse
import enum
import json
import math
import mmap
import os
import signal
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

# ---- Kernel P4 Interface Constants (synced with rt1316-xps17-policy.h 7.2.15.3) ----
CARD_DEFAULT = "sofsoundwire"
CTL_LEFT = "rt1316-1 Guard Drive Unlock"
CTL_RIGHT = "rt1316-2 Guard Drive Unlock"
GUARD_MAGIC = 0xDEC1BE15           # RT1316_XPS17_GUARD_MAGIC (3737239061)
GUARD_LOCK_VAL = 0                 # Any value != GUARD_MAGIC force-locks immediately
KERNEL_TIMEOUT_MS = 250.0          # RT1316_XPS17_GUARD_TIMEOUT_MS
MAX_HEARTBEAT_MS = 100.0           # Hard upper bound (< 0.5x kernel deadman timeout)
DEFAULT_HEARTBEAT_MS = 50.0        # Matches 50 ms frame cadence

# Hardware IV-sense slot registers (0x3004, 0x3005) and BQ crossover enable (0xC202)
IV_SLOT_AMP1_EXPECTED = (0xA0, 0xB1)
IV_SLOT_AMP2_EXPECTED = (0xE4, 0xF5)
BQ_XOVER_ENABLE_BOTH = 0xC0
BQ_XOVER_DISABLE_ALL = 0x00

# Hardware register targets mirrored in MockAlsaControlBackend (7.2.15.3 loudness-matched 0xA5)
HV_GAIN_STOCK = 0x01
HV_GAIN_UNLOCKED = 0x05
DIG_GAIN_STOCK = 0xBF
DIG_GAIN_UNLOCKED = 0xA5

REQUIRED_DRIVERS = ("left_woofer", "left_tweeter", "right_woofer", "right_tweeter")
WOOFER_DRIVERS = ("left_woofer", "right_woofer")

# ---- Lock-Free Shared Memory Telemetry Layout (128 bytes = 2 cache lines) ----
SHM_TELEMETRY_MAGIC = 0x585053313754454C  # ASCII "XPS17TEL"
SHM_TELEMETRY_VERSION = 1
SHM_TELEMETRY_SIZE = 128
DEFAULT_SHM_PATH = Path("/dev/shm/xps17_amp_telemetry")
# Layout: magic(Q), version(I), seq(I), ts(d), r_dc[4](4d), t_vc[4](4d), exc[2](2d), flags[4](4B), xruns(I), pad(16x)
_SHM_BODY_NO_SEQ_FMT = "<d4d4d2d4BI16x"
assert 16 + struct.calcsize(_SHM_BODY_NO_SEQ_FMT) == SHM_TELEMETRY_SIZE


def default_json_telemetry_path() -> Path:
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg) / "xps17-amp-telemetry.json"
    return Path(f"/tmp/xps17-amp-telemetry-{os.getuid()}.json")


class BridgeState(str, enum.Enum):
    LOCKED = "locked"
    UNLOCKED = "unlocked"
    LOCKOUT = "lockout"
    SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class IvSenseSlots:
    """SoundWire IV-sense tag register configuration for both ALC1316 amplifiers."""
    amp1_ch0: int = IV_SLOT_AMP1_EXPECTED[0]  # 0x3004 on Link 1 (0xA0)
    amp1_ch1: int = IV_SLOT_AMP1_EXPECTED[1]  # 0x3005 on Link 1 (0xB1)
    amp2_ch0: int = IV_SLOT_AMP2_EXPECTED[0]  # 0x3004 on Link 2 (0xE4)
    amp2_ch1: int = IV_SLOT_AMP2_EXPECTED[1]  # 0x3005 on Link 2 (0xF5)

    def non_colliding(self) -> tuple[bool, str]:
        """Verify all 4 SoundWire DP2 tag bytes and channel-slot nibbles are distinct."""
        vals = (self.amp1_ch0, self.amp1_ch1, self.amp2_ch0, self.amp2_ch1)
        if any(not (0 <= v <= 0xFF) for v in vals):
            return False, f"iv slot register out of byte range: {vals}"
        if len(set(vals)) != 4:
            return False, (
                f"iv-sense slot collision across amps: "
                f"amp1=(0x{self.amp1_ch0:02x},0x{self.amp1_ch1:02x}) "
                f"amp2=(0x{self.amp2_ch0:02x},0x{self.amp2_ch1:02x})"
            )
        low_slots = [v & 0x07 for v in vals]
        if len(set(low_slots)) != 4:
            return False, f"iv-sense lower slot-id collision: {low_slots}"
        return True, "4 distinct non-colliding IV-sense slots"


@dataclass(frozen=True)
class BridgeConfig:
    """Safety & timing parameters for the userspace P4 deadman bridge."""
    card: str = CARD_DEFAULT
    ctl_left: str = CTL_LEFT
    ctl_right: str = CTL_RIGHT
    heartbeat_interval_ms: float = DEFAULT_HEARTBEAT_MS
    max_frame_age_ms: float = 150.0
    t_unlock_ceiling_c: float = 70.0
    t_hysteresis_c: float = 3.0
    t_ambient_min_c: float = 5.0
    x_max_mm: float = 0.50
    excursion_trip_ratio: float = 0.90
    excursion_release_ratio: float = 0.80
    unlock_holdoff_s: float = 10.0
    max_trips_per_window: int = 3
    trip_window_s: float = 600.0
    lockout_duration_s: float = 600.0
    nominal_rate_hz: float = 48000.0
    rate_tolerance_frac: float = 0.05

    def __post_init__(self) -> None:
        if not (10.0 <= self.heartbeat_interval_ms <= MAX_HEARTBEAT_MS):
            raise ValueError(
                f"heartbeat_interval_ms must be in [10, {MAX_HEARTBEAT_MS}] ms to satisfy "
                f"{KERNEL_TIMEOUT_MS} ms kernel watchdog, got {self.heartbeat_interval_ms}"
            )
        if not (self.heartbeat_interval_ms <= self.max_frame_age_ms < KERNEL_TIMEOUT_MS):
            raise ValueError(
                f"max_frame_age_ms ({self.max_frame_age_ms}) must be >= heartbeat_interval_ms "
                f"({self.heartbeat_interval_ms}) and < kernel timeout ({KERNEL_TIMEOUT_MS})"
            )
        if self.t_hysteresis_c <= 0.0 or self.t_unlock_ceiling_c - self.t_hysteresis_c <= self.t_ambient_min_c:
            raise ValueError("Invalid thermal ceiling / hysteresis bounds")
        if not (0.0 < self.excursion_release_ratio < self.excursion_trip_ratio <= 1.0):
            raise ValueError("Require 0 < excursion_release_ratio < excursion_trip_ratio <= 1.0")
        if self.x_max_mm <= 0.0:
            raise ValueError("x_max_mm must be positive")
        if self.unlock_holdoff_s < 0.0:
            raise ValueError("unlock_holdoff_s must be non-negative")


@dataclass(frozen=True)
class GuardTelemetry:
    """Single-period safety telemetry snapshot from `PCM 3` V/I observer or `speaker_guard`."""
    timestamp_s: float
    calibration_trusted: bool
    iv_slots: IvSenseSlots
    plausible: bool
    xrun_count: int
    sample_rate_hz: float
    drc_switch_off: bool
    stream_active: bool
    t_coil_c: Mapping[str, float]
    excursion_peak_mm: Mapping[str, float]
    t_steady_elevated_c: Mapping[str, float] | None = None
    amp_present: tuple[bool, bool] = (True, True)
    guard_atten_db: Mapping[str, float] | None = None
    dp2_capture_active: bool = True
    xover_reg: int = BQ_XOVER_ENABLE_BOTH
    r_dc_ohm: Mapping[str, float] | None = None

    @classmethod
    def from_speaker_guard_output(
        cls,
        *,
        timestamp_s: float,
        guard_output,
        calibration_trusted: bool,
        iv_slots: IvSenseSlots,
        xrun_count: int,
        sample_rate_hz: float,
        drc_switch_off: bool,
        stream_active: bool,
        excursion_peak_mm: Mapping[str, float],
        t_steady_elevated_c: Mapping[str, float] | None = None,
        dp2_capture_active: bool = True,
        xover_reg: int = BQ_XOVER_ENABLE_BOTH,
        r_dc_ohm: Mapping[str, float] | None = None,
    ) -> "GuardTelemetry":
        """Adapt a `speaker_guard.guard.Output` object directly into `GuardTelemetry`."""
        return cls(
            timestamp_s=timestamp_s,
            calibration_trusted=calibration_trusted,
            iv_slots=iv_slots,
            plausible=(guard_output.health == "healthy" and not guard_output.reasons),
            xrun_count=xrun_count,
            sample_rate_hz=sample_rate_hz,
            drc_switch_off=drc_switch_off,
            stream_active=stream_active,
            t_coil_c=dict(guard_output.temps),
            excursion_peak_mm=dict(excursion_peak_mm),
            t_steady_elevated_c=dict(t_steady_elevated_c) if t_steady_elevated_c is not None else None,
            guard_atten_db=dict(guard_output.atten_db),
            dp2_capture_active=dp2_capture_active,
            xover_reg=xover_reg,
            r_dc_ohm=dict(r_dc_ohm) if r_dc_ohm is not None else None,
        )


@dataclass(frozen=True)
class BridgeDecision:
    """Structured result emitted on every `evaluate_and_drive` call."""
    state: BridgeState
    unlocked: bool
    kicked: bool
    explicit_lock_sent: bool
    reasons: tuple[str, ...]
    max_coil_c: float | None
    max_excursion_ratio: float | None


# ---- Read-Only SOF IPC4 `PCM 3` ("Amp feedback") Discovery (Zero Mic Access!) ----
def probe_pcm3_amp_feedback(
    root_dir: Path | str = "/",
    card: str = CARD_DEFAULT,
) -> tuple[bool, str]:
    """Check whether SOF IPC4 `PCM 3` (`Amp feedback`) is present without touching any mic.

    Strictly inspects `/sys/module/snd_sof/parameters/ipc_type` and
    `/proc/asound/<card>/pcm3c/info`. Returns `(False, reason)` on IPC3 boots so the
    daemon fails safe cleanly.
    """
    root = Path(root_dir)
    ipc_path = root / "sys/module/snd_sof/parameters/ipc_type"
    if ipc_path.is_file():
        try:
            ipc_val = int(ipc_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return False, "ipc_type_unreadable"
        if ipc_val != 1:
            return False, f"sof_ipc_not_ipc4:{ipc_val}"
    else:
        return False, "snd_sof_ipc_type_missing"

    pcm3_info = root / "proc/asound" / card / "pcm3c/info"
    if not pcm3_info.is_file():
        return False, "pcm3c_absent"

    try:
        info_txt = pcm3_info.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, "pcm3c_info_unreadable"

    if "Amp feedback" not in info_txt:
        return False, "pcm3c_not_amp_feedback"

    return True, "ipc4_pcm3_amp_feedback_ready"


# ---- Real-Time 4-Ch 48 kHz `PCM 3` V/I -> R_dc(T) & T_vc Observer -----------
class _BiquadF64:
    """Minimal zero-allocation f64 DF2T biquad for V/I sub-resonance band isolation."""

    __slots__ = ("b0", "b1", "b2", "a1", "a2", "z1", "z2")

    def __init__(self, b0: float, b1: float, b2: float, a1: float, a2: float) -> None:
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
        self.z1 = 0.0
        self.z2 = 0.0

    @classmethod
    def butterworth_lpf(cls, fc_hz: float, fs_hz: float) -> "_BiquadF64":
        w0 = 2.0 * math.pi * fc_hz / fs_hz
        c = math.cos(w0)
        al = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + al
        b0 = (1.0 - c) * 0.5 / a0
        return cls(b0, 2.0 * b0, b0, -2.0 * c / a0, (1.0 - al) / a0)

    @classmethod
    def butterworth_hpf(cls, fc_hz: float, fs_hz: float) -> "_BiquadF64":
        w0 = 2.0 * math.pi * fc_hz / fs_hz
        c = math.cos(w0)
        al = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + al
        b0 = (1.0 + c) * 0.5 / a0
        return cls(b0, -2.0 * b0, b0, -2.0 * c / a0, (1.0 - al) / a0)

    def step(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


@dataclass(frozen=True)
class ViObserverConfig:
    """Electro-thermal & Klippel parameters for XPS 17 9720 RT1316 V/I feedback."""
    fs_hz: float = 48000.0
    r_dc_25c_ohm: float = 5.80          # Nominal 25 C voice-coil DC resistance (Ohms)
    r_tweeter_25c_ohm: float = 5.80     # Nominal tweeter DC resistance (Ohms)
    alpha_cu_per_k: float = 0.00393     # Copper temperature coefficient (1/K at 25 C)
    t_ref_c: float = 25.0
    t_ambient_c: float = 30.0
    tau_vc_s: float = 1.5               # Fast voice-coil thermal time constant (s)
    tau_mag_s: float = 40.0             # Magnet/basket thermal time constant (s)
    r_th_vc_k_per_w: float = 18.0       # Coil-to-magnet thermal resistance (K/W)
    r_th_mag_k_per_w: float = 8.0       # Magnet-to-ambient thermal resistance (K/W)
    l_e_h: float = 0.00018              # Voice-coil inductance (0.18 mH)
    bl_tm: float = 1.85                 # Force factor Bl (T*m) for back-EMF excursion
    v_fullscale_pk: float = 4.00        # Full-scale V-sense peak volts (2.83 Vrms * sqrt(2))
    i_fullscale_pk: float = 1.00        # Full-scale I-sense peak amps
    i_min_rms_a: float = 0.015          # Minimum LF excitation current to update R_dc RLS
    rls_forgetting: float = 0.92        # Per-50ms-block exponential smoothing for S_vi/S_ii
    r_min_plausible_ohm: float = 3.60   # Short-circuit / sensor-fault lower bound
    r_max_plausible_ohm: float = 12.50  # Open-circuit / sensor-fault upper bound


@dataclass(frozen=True)
class ViObservation:
    """Processed 4-driver thermal & excursion state from one `PCM 3` V/I block."""
    timestamp_s: float
    r_dc_ohm: dict[str, float]
    t_vc_c: dict[str, float]
    excursion_peak_mm: dict[str, float]
    power_w: dict[str, float]
    plausible: bool
    stream_active: bool
    reasons: tuple[str, ...]


class Pcm3ViThermalObserver:
    """Tracks real 4-ch 48 kHz `V/I` DC resistance `R_dc(T)` (`T_vc`) & back-EMF excursion.

    Uses a phase-matched sub-resonance (`15..90 Hz`) active-power estimator
    `R_dc = E[v_lf * i_lf] / E[i_lf^2]` (which orthogonally rejects reactive
    inductance `j*w*L_e` and avoids the `390 Hz` sealed-box motional peak) fused
    with a continuous 2-node (`tau_vc = 1.5 s`, `tau_mag = 40 s`) thermal model
    during low-level/high-frequency passages.
    """

    def __init__(self, config: ViObserverConfig | None = None) -> None:
        self.cfg = config or ViObserverConfig()
        fs = self.cfg.fs_hz
        # Matched filter pairs on V and I preserve 0.000 deg relative phase!
        self._v_hpf = [_BiquadF64.butterworth_hpf(15.0, fs) for _ in range(2)]
        self._v_lpf = [_BiquadF64.butterworth_lpf(90.0, fs) for _ in range(2)]
        self._i_hpf = [_BiquadF64.butterworth_hpf(15.0, fs) for _ in range(2)]
        self._i_lpf = [_BiquadF64.butterworth_lpf(90.0, fs) for _ in range(2)]

        r_amb = self.cfg.r_dc_25c_ohm * (
            1.0 + self.cfg.alpha_cu_per_k * (self.cfg.t_ambient_c - self.cfg.t_ref_c)
        )
        self._s_vi = [r_amb * 1e-4, r_amb * 1e-4]
        self._s_ii = [1e-4, 1e-4]
        self._r_est = [r_amb, r_amb]
        self._dt_vc = [0.0, 0.0, 0.0, 0.0]   # L_w, L_t, R_w, R_t coil rise above magnet
        self._dt_mag = [0.0, 0.0, 0.0, 0.0]  # magnet rise above ambient
        self._prev_i = [0.0, 0.0]
        self._x_est_m = [0.0, 0.0]

    def temp_from_rdc(self, r_ohm: float, r0_25c: float | None = None) -> float:
        r0 = self.cfg.r_dc_25c_ohm if r0_25c is None else r0_25c
        return self.cfg.t_ref_c + ((r_ohm / r0) - 1.0) / self.cfg.alpha_cu_per_k

    def rdc_from_temp(self, temp_c: float, r0_25c: float | None = None) -> float:
        r0 = self.cfg.r_dc_25c_ohm if r0_25c is None else r0_25c
        return r0 * (1.0 + self.cfg.alpha_cu_per_k * (temp_c - self.cfg.t_ref_c))

    def process_s32le_bytes(self, pcm_bytes: bytes, timestamp_s: float) -> ViObservation:
        """Decode interleaved 4-channel S32_LE (`V_L, I_L, V_R, I_R`) PCM 3 bytes."""
        if len(pcm_bytes) == 0 or (len(pcm_bytes) % 16) != 0:
            return ViObservation(
                timestamp_s=timestamp_s,
                r_dc_ohm={d: self.rdc_from_temp(self.cfg.t_ambient_c) for d in REQUIRED_DRIVERS},
                t_vc_c={d: self.cfg.t_ambient_c for d in REQUIRED_DRIVERS},
                excursion_peak_mm={"left_woofer": 0.0, "right_woofer": 0.0},
                power_w={d: 0.0 for d in REQUIRED_DRIVERS},
                plausible=False,
                stream_active=False,
                reasons=("invalid_pcm3_buffer_len",),
            )
        scale_v = self.cfg.v_fullscale_pk / 2147483648.0
        scale_i = self.cfg.i_fullscale_pk / 2147483648.0
        frames = [
            (vl * scale_v, il * scale_i, vr * scale_v, ir * scale_i)
            for vl, il, vr, ir in struct.iter_unpack("<4i", pcm_bytes)
        ]
        return self.process_vi_frames(frames, timestamp_s)

    def process_vi_frames(
        self,
        frames: Sequence[tuple[float, float, float, float]],
        timestamp_s: float,
    ) -> ViObservation:
        """Process calibrated `(v_left, i_left, v_right, i_right)` frames in Volts/Amps."""
        n = len(frames)
        if n == 0:
            return ViObservation(
                timestamp_s=timestamp_s,
                r_dc_ohm={d: self.rdc_from_temp(self.cfg.t_ambient_c) for d in REQUIRED_DRIVERS},
                t_vc_c={d: self.cfg.t_ambient_c for d in REQUIRED_DRIVERS},
                excursion_peak_mm={"left_woofer": 0.0, "right_woofer": 0.0},
                power_w={d: 0.0 for d in REQUIRED_DRIVERS},
                plausible=False,
                stream_active=False,
                reasons=("empty_pcm3_block",),
            )

        cfg = self.cfg
        dt_sample = 1.0 / cfg.fs_hz
        dt_block = n * dt_sample
        leak = math.exp(-2.0 * math.pi * 22.0 * dt_sample)  # DC-safe leaky integrator for back-EMF

        sum_vi_lf = [0.0, 0.0]
        sum_ii_lf = [0.0, 0.0]
        sum_p_wide = [0.0, 0.0]
        sum_v2_wide = [0.0, 0.0]
        x_peak_m = [0.0, 0.0]
        rail_clips = 0
        nonfinite = False

        for vl, il, vr, ir in frames:
            if not (math.isfinite(vl) and math.isfinite(il) and math.isfinite(vr) and math.isfinite(ir)):
                nonfinite = True
                break
            if (
                abs(vl) >= 0.998 * cfg.v_fullscale_pk
                or abs(il) >= 0.998 * cfg.i_fullscale_pk
                or abs(vr) >= 0.998 * cfg.v_fullscale_pk
                or abs(ir) >= 0.998 * cfg.i_fullscale_pk
            ):
                rail_clips += 1

            for side, (v, cur) in enumerate(((vl, il), (vr, ir))):
                sum_p_wide[side] += v * cur
                sum_v2_wide[side] += v * v

                vf = self._v_lpf[side].step(self._v_hpf[side].step(v))
                cf = self._i_lpf[side].step(self._i_hpf[side].step(cur))
                sum_vi_lf[side] += vf * cf
                sum_ii_lf[side] += cf * cf

                # Motional back-EMF velocity & leaky displacement observer:
                # e_mot = v - R_dc * i - L_e * di/dt = Bl * dx/dt
                di_dt = (cur - self._prev_i[side]) * cfg.fs_hz
                self._prev_i[side] = cur
                e_mot = v - self._r_est[side] * cur - cfg.l_e_h * di_dt
                vel = e_mot / max(cfg.bl_tm, 0.1)
                x_m = leak * self._x_est_m[side] + vel * dt_sample
                self._x_est_m[side] = x_m
                if abs(x_m) > x_peak_m[side]:
                    x_peak_m[side] = abs(x_m)

        reasons: list[str] = []
        if nonfinite:
            reasons.append("nonfinite_vi_sample")
        if rail_clips > max(4, n // 20):
            reasons.append(f"vi_sensor_saturated:{rail_clips}")

        v_rms_max = math.sqrt(max(sum_v2_wide[0], sum_v2_wide[1]) / n)
        stream_active = v_rms_max >= 1e-4

        a_vc = 1.0 - math.exp(-dt_block / cfg.tau_vc_s)
        a_mag = 1.0 - math.exp(-dt_block / cfg.tau_mag_s)

        for side in (0, 1):
            p_w = max(0.0, sum_p_wide[side] / n)
            i_lf_rms = math.sqrt(sum_ii_lf[side] / n)
            mean_vi_lf = sum_vi_lf[side] / n
            mean_ii_lf = sum_ii_lf[side] / n

            # 2-node open-loop thermal propagation for woofer (2*side) & tweeter (2*side + 1)
            for drv_idx, p_share in ((2 * side, 0.85 * p_w), (2 * side + 1, 0.25 * p_w)):
                self._dt_mag[drv_idx] += a_mag * (p_share * cfg.r_th_mag_k_per_w - self._dt_mag[drv_idx])
                self._dt_vc[drv_idx] += a_vc * (p_share * cfg.r_th_vc_k_per_w - self._dt_vc[drv_idx])

            if not nonfinite and i_lf_rms >= cfg.i_min_rms_a and mean_ii_lf > 1e-12:
                # Real closed-loop V/I measurement active!
                lam = cfg.rls_forgetting
                self._s_vi[side] = lam * self._s_vi[side] + (1.0 - lam) * mean_vi_lf
                self._s_ii[side] = lam * self._s_ii[side] + (1.0 - lam) * mean_ii_lf
                r_meas = self._s_vi[side] / max(self._s_ii[side], 1e-12)
                if not (cfg.r_min_plausible_ohm <= r_meas <= cfg.r_max_plausible_ohm):
                    reasons.append(f"rdc_out_of_bounds_ch{side}:{r_meas:.3f}ohm")
                else:
                    self._r_est[side] = r_meas
                    t_meas = self.temp_from_rdc(r_meas)
                    # Anchor woofer coil state directly to measured R_dc(T)
                    w_idx = 2 * side
                    self._dt_vc[w_idx] = max(0.0, t_meas - cfg.t_ambient_c - self._dt_mag[w_idx])
            else:
                # Decay R_dc smoothly with the 2-node thermal model during quiet/HF passages
                w_idx = 2 * side
                t_model = cfg.t_ambient_c + self._dt_mag[w_idx] + self._dt_vc[w_idx]
                self._r_est[side] = self.rdc_from_temp(t_model)
                self._s_vi[side] = self._r_est[side] * self._s_ii[side]

        t_lw = cfg.t_ambient_c + self._dt_mag[0] + self._dt_vc[0]
        t_lt = cfg.t_ambient_c + self._dt_mag[1] + self._dt_vc[1]
        t_rw = cfg.t_ambient_c + self._dt_mag[2] + self._dt_vc[2]
        t_rt = cfg.t_ambient_c + self._dt_mag[3] + self._dt_vc[3]

        r_dc_map = {
            "left_woofer": self._r_est[0],
            "left_tweeter": self.rdc_from_temp(t_lt, cfg.r_tweeter_25c_ohm),
            "right_woofer": self._r_est[1],
            "right_tweeter": self.rdc_from_temp(t_rt, cfg.r_tweeter_25c_ohm),
        }
        t_vc_map = {
            "left_woofer": self.temp_from_rdc(self._r_est[0]),
            "left_tweeter": t_lt,
            "right_woofer": self.temp_from_rdc(self._r_est[1]),
            "right_tweeter": t_rt,
        }
        p_map = {
            "left_woofer": max(0.0, sum_p_wide[0] / n),
            "left_tweeter": max(0.0, 0.25 * sum_p_wide[0] / n),
            "right_woofer": max(0.0, sum_p_wide[1] / n),
            "right_tweeter": max(0.0, 0.25 * sum_p_wide[1] / n),
        }
        exc_map = {
            "left_woofer": min(5.0, x_peak_m[0] * 1000.0),
            "right_woofer": min(5.0, x_peak_m[1] * 1000.0),
        }

        return ViObservation(
            timestamp_s=timestamp_s,
            r_dc_ohm=r_dc_map,
            t_vc_c=t_vc_map,
            excursion_peak_mm=exc_map,
            power_w=p_map,
            plausible=(len(reasons) == 0),
            stream_active=stream_active,
            reasons=tuple(reasons),
        )

    def to_guard_telemetry(
        self,
        obs: ViObservation,
        *,
        calibration_trusted: bool = True,
        iv_slots: IvSenseSlots | None = None,
        xrun_count: int = 0,
        drc_switch_off: bool = True,
        dp2_capture_active: bool = True,
        xover_reg: int = BQ_XOVER_ENABLE_BOTH,
    ) -> GuardTelemetry:
        return GuardTelemetry(
            timestamp_s=obs.timestamp_s,
            calibration_trusted=calibration_trusted,
            iv_slots=iv_slots or IvSenseSlots(),
            plausible=obs.plausible,
            xrun_count=xrun_count,
            sample_rate_hz=self.cfg.fs_hz,
            drc_switch_off=drc_switch_off,
            stream_active=obs.stream_active,
            t_coil_c=obs.t_vc_c,
            excursion_peak_mm=obs.excursion_peak_mm,
            dp2_capture_active=dp2_capture_active,
            xover_reg=xover_reg,
            r_dc_ohm=obs.r_dc_ohm,
        )


# ---- Lock-Free Seqlock Shared Memory + Atomic JSON Telemetry Publisher -------
class LockFreeAmpTelemetryPublisher:
    """Publishes 128-byte seqlock `/dev/shm/xps17_amp_telemetry` + atomic JSON."""

    def __init__(
        self,
        shm_path: Path | None = DEFAULT_SHM_PATH,
        json_path: Path | None = None,
    ) -> None:
        self.shm_path = shm_path
        self.json_path = default_json_telemetry_path() if json_path is None else json_path
        self._seq = 0
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None

    def _ensure_mmap(self) -> mmap.mmap | None:
        if self.shm_path is None:
            return None
        if self._mm is not None:
            return self._mm
        self.shm_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.shm_path), os.O_CREAT | os.O_RDWR, 0o600)
        os.ftruncate(fd, SHM_TELEMETRY_SIZE)
        mm = mmap.mmap(fd, SHM_TELEMETRY_SIZE, access=mmap.ACCESS_WRITE)
        struct.pack_into("<QII", mm, 0, SHM_TELEMETRY_MAGIC, SHM_TELEMETRY_VERSION, 0)
        self._fd = fd
        self._mm = mm
        return mm

    def publish(
        self,
        *,
        timestamp_s: float,
        r_dc_ohm: Mapping[str, float],
        t_vc_c: Mapping[str, float],
        excursion_mm: Mapping[str, float],
        ipc4_pcm3_active: bool,
        p4_unlocked: bool,
        plausible: bool,
        drc_fenced: bool,
        xrun_count: int = 0,
        state: str = "locked",
        reasons: Sequence[str] = (),
        write_json: bool = True,
    ) -> int:
        r_vec = tuple(float(r_dc_ohm.get(d, 5.80)) for d in REQUIRED_DRIVERS)
        t_vec = tuple(float(t_vc_c.get(d, 30.0)) for d in REQUIRED_DRIVERS)
        x_vec = tuple(float(excursion_mm.get(d, 0.0)) for d in WOOFER_DRIVERS)

        mm = self._ensure_mmap()
        if mm is not None:
            # Seqlock writer protocol: odd seq -> write payload -> even seq
            odd_seq = (self._seq + 1) & 0xFFFFFFFF
            if (odd_seq & 1) == 0:
                odd_seq = (odd_seq + 1) & 0xFFFFFFFF
            struct.pack_into("<I", mm, 12, odd_seq)
            struct.pack_into(
                _SHM_BODY_NO_SEQ_FMT,
                mm,
                16,
                float(timestamp_s),
                *r_vec,
                *t_vec,
                *x_vec,
                1 if ipc4_pcm3_active else 0,
                1 if p4_unlocked else 0,
                1 if plausible else 0,
                1 if drc_fenced else 0,
                max(0, int(xrun_count)) & 0xFFFFFFFF,
            )
            even_seq = (odd_seq + 1) & 0xFFFFFFFF
            struct.pack_into("<I", mm, 12, even_seq)
            self._seq = even_seq
        else:
            self._seq += 2

        if write_json and self.json_path is not None:
            self.json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": SHM_TELEMETRY_VERSION,
                "seq": self._seq,
                "timestamp_mono_s": round(float(timestamp_s), 6),
                "ipc4_pcm3_active": bool(ipc4_pcm3_active),
                "p4_unlocked": bool(p4_unlocked),
                "plausible": bool(plausible),
                "drc_fenced": bool(drc_fenced),
                "xrun_count": int(xrun_count),
                "state": state,
                "reasons": list(reasons),
                "r_dc_ohm": {k: round(v, 4) for k, v in zip(REQUIRED_DRIVERS, r_vec)},
                "t_vc_c": {k: round(v, 2) for k, v in zip(REQUIRED_DRIVERS, t_vec)},
                "excursion_mm": {k: round(v, 4) for k, v in zip(WOOFER_DRIVERS, x_vec)},
            }
            tmp_path = self.json_path.with_suffix(f".tmp.{os.getpid()}")
            tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, self.json_path)

        return self._seq

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def read_shm_amp_telemetry(shm_path: Path = DEFAULT_SHM_PATH, max_retries: int = 8) -> dict | None:
    """Lock-free seqlock reader for `/dev/shm/xps17_amp_telemetry`."""
    if not shm_path.is_file():
        return None
    raw_len = shm_path.stat().st_size
    if raw_len < SHM_TELEMETRY_SIZE:
        return None
    with shm_path.open("rb") as f:
        for _ in range(max_retries):
            f.seek(0)
            hdr1 = f.read(16)
            if len(hdr1) != 16:
                return None
            magic, ver, seq1 = struct.unpack("<QII", hdr1)
            if magic != SHM_TELEMETRY_MAGIC or ver != SHM_TELEMETRY_VERSION:
                return None
            if seq1 & 1:
                continue  # Writer mid-update; retry
            body = f.read(SHM_TELEMETRY_SIZE - 16)
            f.seek(12)
            seq2 = struct.unpack("<I", f.read(4))[0]
            if seq1 == seq2 and len(body) == SHM_TELEMETRY_SIZE - 16:
                unpacked = struct.unpack(_SHM_BODY_NO_SEQ_FMT, body)
                ts = unpacked[0]
                r_vec = unpacked[1:5]
                t_vec = unpacked[5:9]
                x_vec = unpacked[9:11]
                f_ipc4, f_unl, f_plaus, f_drc, xruns = unpacked[11:16]
                return {
                    "seq": seq1,
                    "timestamp_mono_s": ts,
                    "r_dc_ohm": dict(zip(REQUIRED_DRIVERS, r_vec)),
                    "t_vc_c": dict(zip(REQUIRED_DRIVERS, t_vec)),
                    "excursion_mm": dict(zip(WOOFER_DRIVERS, x_vec)),
                    "ipc4_pcm3_active": bool(f_ipc4),
                    "p4_unlocked": bool(f_unl),
                    "plausible": bool(f_plaus),
                    "drc_fenced": bool(f_drc),
                    "xrun_count": xruns,
                }
    return None


# ---- Pluggable ALSA Control Backends -----------------------------------------
class AlsaControlBackend(abc.ABC):
    """Abstract control write/read interface for P4 kernel deadman controls."""

    @abc.abstractmethod
    def write_u32(self, control_name: str, value: int) -> bool:
        """Write unsigned 32-bit value (`GUARD_MAGIC` or `0`) to ALSA control."""

    @abc.abstractmethod
    def read_u32(self, control_name: str) -> int | None:
        """Read current unlock state/value from ALSA control, or None on error."""


class AmixerControlBackend(AlsaControlBackend):
    """Production ALSA control backend invoking `amixer -c <card> cset` (never called in unit tests)."""

    def __init__(self, card: str = CARD_DEFAULT, amixer_bin: str = "amixer", timeout_s: float = 1.0) -> None:
        self.card = card
        self.amixer_bin = amixer_bin
        self.timeout_s = timeout_s

    def write_u32(self, control_name: str, value: int) -> bool:
        if not (0 <= value <= 0xFFFFFFFF):
            return False
        try:
            res = subprocess.run(
                [self.amixer_bin, "-c", self.card, "-q", "cset", f"name={control_name}", str(value)],
                capture_output=True,
                timeout=self.timeout_s,
                check=False,
            )
            return res.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def read_u32(self, control_name: str) -> int | None:
        try:
            res = subprocess.run(
                [self.amixer_bin, "-c", self.card, "cget", f"name={control_name}"],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if res.returncode != 0:
            return None
        for line in res.stdout.splitlines():
            if ": values=" in line:
                raw = line.split("=", 1)[1].strip().split(",")[0]
                try:
                    return int(raw, 0)
                except ValueError:
                    return None
        return None


@dataclass
class _MockKernelAmpGuard:
    """Exact Python mirror of hardened `struct rt1316_xps17_guard_state` (7.2.15.3)."""
    unlocked: bool = False
    generation: int = 0
    last_kick_ms: float = 0.0
    expire_ms: float = 0.0
    dp2_capture_active: bool = True
    xover_reg: int = BQ_XOVER_ENABLE_BOTH
    suspended: bool = False

    def prereqs_ok(self) -> bool:
        return (
            not self.suspended
            and self.dp2_capture_active
            and self.xover_reg == BQ_XOVER_ENABLE_BOTH
        )

    def force_lock(self) -> bool:
        was = self.unlocked
        self.unlocked = False
        self.expire_ms = 0.0
        if was:
            self.generation += 1
        return was

    def kick(self, magic: int, now_ms: float) -> bool:
        if magic != GUARD_MAGIC or not self.prereqs_ok():
            self.force_lock()
            return False
        if not self.unlocked:
            self.unlocked = True
            self.generation += 1
        self.last_kick_ms = now_ms
        self.expire_ms = now_ms + KERNEL_TIMEOUT_MS
        return True

    def tick(self, now_ms: float) -> bool:
        if not self.unlocked:
            return False
        if not self.prereqs_ok() or now_ms >= self.expire_ms or now_ms < self.last_kick_ms:
            return self.force_lock()
        return False

    def target_regs(self) -> tuple[int, int, int]:
        allow = self.unlocked and self.prereqs_ok()
        if allow:
            return (HV_GAIN_UNLOCKED, DIG_GAIN_UNLOCKED, DIG_GAIN_UNLOCKED)
        return (HV_GAIN_STOCK, DIG_GAIN_STOCK, DIG_GAIN_STOCK)


class MockAlsaControlBackend(AlsaControlBackend):
    """Deterministic offline mock simulating BOTH hardened kernel P4 250 ms deadman watchdogs."""

    def __init__(
        self,
        controls: Sequence[str] = (CTL_LEFT, CTL_RIGHT),
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._now_s = 0.0
        self._clock = clock
        self.guards: dict[str, _MockKernelAmpGuard] = {c: _MockKernelAmpGuard() for c in controls}
        self.write_log: list[tuple[float, str, int]] = []
        self.fail_controls: set[str] = set()

    def now_s(self) -> float:
        return self._clock() if self._clock is not None else self._now_s

    def advance_to(self, now_s: float) -> dict[str, bool]:
        """Advance simulated kernel monotonic clock and tick 250 ms deadman watchdogs."""
        self._now_s = now_s
        now_ms = now_s * 1000.0
        return {name: g.tick(now_ms) for name, g in self.guards.items()}

    def set_dp2_capture_active(self, active: bool) -> None:
        for g in self.guards.values():
            g.dp2_capture_active = active
            if not active:
                g.force_lock()

    def set_stream_active(self, active: bool) -> None:
        """Backwards-compatible alias setting DP2 capture active state in mock."""
        self.set_dp2_capture_active(active)

    def set_xover_reg(self, xover_reg: int) -> None:
        for g in self.guards.values():
            g.xover_reg = xover_reg
            if xover_reg != BQ_XOVER_ENABLE_BOTH:
                g.force_lock()

    def set_suspended(self, suspended: bool) -> None:
        for g in self.guards.values():
            g.suspended = suspended
            if suspended:
                g.force_lock()

    def write_u32(self, control_name: str, value: int) -> bool:
        t = self.now_s()
        self.advance_to(t)
        if control_name not in self.guards or control_name in self.fail_controls:
            return False
        self.write_log.append((t, control_name, value))
        self.guards[control_name].kick(value, t * 1000.0)
        return True

    def read_u32(self, control_name: str) -> int | None:
        t = self.now_s()
        self.advance_to(t)
        g = self.guards.get(control_name)
        if g is None or control_name in self.fail_controls:
            return None
        return 1 if g.unlocked else 0

    def all_unlocked(self) -> bool:
        self.advance_to(self.now_s())
        return all(g.unlocked for g in self.guards.values())

    def all_locked(self) -> bool:
        self.advance_to(self.now_s())
        return all(not g.unlocked for g in self.guards.values())

    def target_regs(self, control_name: str) -> tuple[int, int, int]:
        self.advance_to(self.now_s())
        return self.guards[control_name].target_regs()


# ---- Userspace Safety State Machine ------------------------------------------
class P4DeadmanBridge:
    """Fail-closed userspace state machine bridging V/I telemetry to kernel P4."""

    def __init__(
        self,
        backend: AlsaControlBackend,
        config: BridgeConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        telemetry_publisher: LockFreeAmpTelemetryPublisher | None = None,
    ) -> None:
        self.backend = backend
        self.cfg = config or BridgeConfig()
        self._clock = clock
        self.publisher = telemetry_publisher
        self.state = BridgeState.LOCKED
        self._healthy_since_s: float | None = None
        self._last_kick_s: float | None = None
        self._trips_s: list[float] = []
        self._lockout_until_s: float = -math.inf
        self._prev_sig_handlers: dict[int, object] = {}
        self.events: list[str] = []

    @property
    def controls(self) -> tuple[str, str]:
        return (self.cfg.ctl_left, self.cfg.ctl_right)

    def _emit_lock_both(self, reason: str) -> bool:
        """Send explicit 0 (instant kernel lock) to BOTH amplifier P4 controls."""
        ok_l = self.backend.write_u32(self.cfg.ctl_left, GUARD_LOCK_VAL)
        ok_r = self.backend.write_u32(self.cfg.ctl_right, GUARD_LOCK_VAL)
        self._last_kick_s = None
        self.events.append(f"lock({reason}): left={ok_l} right={ok_r}")
        return ok_l and ok_r

    def _emit_unlock_both(self, now_s: float) -> bool:
        """Send `0xdec1be15` symmetrically to BOTH amps; fail-closed if either write fails."""
        ok_l = self.backend.write_u32(self.cfg.ctl_left, GUARD_MAGIC)
        if not ok_l:
            self._emit_lock_both("left_write_failed")
            return False
        ok_r = self.backend.write_u32(self.cfg.ctl_right, GUARD_MAGIC)
        if not ok_r:
            self._emit_lock_both("right_write_failed_rollback_left")
            return False
        self._last_kick_s = now_s
        return True

    def _record_trip(self, now_s: float, reason: str) -> None:
        window = self.cfg.trip_window_s
        self._trips_s = [t for t in self._trips_s if now_s - t < window] + [now_s]
        if len(self._trips_s) >= self.cfg.max_trips_per_window:
            self._lockout_until_s = now_s + self.cfg.lockout_duration_s
            self.state = BridgeState.LOCKOUT
            self.events.append(
                f"lockout({reason}): {len(self._trips_s)} trips in {window:.0f}s -> "
                f"held locked for {self.cfg.lockout_duration_s:.0f}s"
            )
        else:
            self.state = BridgeState.LOCKED

    def _publish_if_configured(
        self,
        now_s: float,
        telemetry: GuardTelemetry | None,
        dec: BridgeDecision,
    ) -> None:
        if self.publisher is None:
            return
        if telemetry is None:
            self.publisher.publish(
                timestamp_s=now_s,
                r_dc_ohm={d: 5.80 for d in REQUIRED_DRIVERS},
                t_vc_c={d: 30.0 for d in REQUIRED_DRIVERS},
                excursion_mm={d: 0.0 for d in WOOFER_DRIVERS},
                ipc4_pcm3_active=False,
                p4_unlocked=False,
                plausible=False,
                drc_fenced=True,
                xrun_count=0,
                state=dec.state.value,
                reasons=dec.reasons,
            )
            return

        r_dc = telemetry.r_dc_ohm or {
            d: 5.80 * (1.0 + 0.00393 * (telemetry.t_coil_c.get(d, 30.0) - 25.0))
            for d in REQUIRED_DRIVERS
        }
        self.publisher.publish(
            timestamp_s=now_s,
            r_dc_ohm=r_dc,
            t_vc_c=telemetry.t_coil_c,
            excursion_mm=telemetry.excursion_peak_mm,
            ipc4_pcm3_active=telemetry.dp2_capture_active,
            p4_unlocked=dec.unlocked,
            plausible=telemetry.plausible,
            drc_fenced=telemetry.drc_switch_off,
            xrun_count=telemetry.xrun_count,
            state=dec.state.value,
            reasons=dec.reasons,
        )

    def _validate_telemetry(
        self,
        now_s: float,
        tel: GuardTelemetry | None,
    ) -> tuple[list[str], float | None, float | None]:
        """Validate ALL hardened safety invariants; returns (reasons, max_coil_c, max_exc_ratio)."""
        reasons: list[str] = []
        if tel is None:
            return ["no_telemetry"], None, None

        # Invariant 1: trusted calibration (zero PLACEHOLDER / PROVISIONAL)
        if not tel.calibration_trusted:
            reasons.append("calibration_untrusted")

        # Invariant 2: non-colliding 4-channel IV-sense slots across both amps
        slots_ok, slots_msg = tel.iv_slots.non_colliding()
        if not slots_ok:
            reasons.append(f"iv_slot_invalid:{slots_msg}")

        # Invariant 3: DP2 PCM 3 capture active + fresh, plausible IV-sense frame
        if not tel.dp2_capture_active:
            reasons.append("dp2_capture_inactive")
        if tel.amp_present != (True, True):
            reasons.append(f"amp_missing:{tel.amp_present}")
        age_ms = (now_s - tel.timestamp_s) * 1000.0
        if not math.isfinite(age_ms) or age_ms < -5.0:
            reasons.append(f"clock_skew_ms:{age_ms:.1f}")
        elif age_ms > self.cfg.max_frame_age_ms:
            reasons.append(f"iv_sense_stale:{age_ms:.1f}ms>{self.cfg.max_frame_age_ms:.1f}ms")
        if not tel.plausible:
            reasons.append("iv_sense_implausible")
        if tel.xrun_count != 0:
            reasons.append(f"iv_sense_xrun:{tel.xrun_count}")
        min_rate = self.cfg.nominal_rate_hz * (1.0 - self.cfg.rate_tolerance_frac)
        max_rate = self.cfg.nominal_rate_hz * (1.0 + self.cfg.rate_tolerance_frac)
        if not (math.isfinite(tel.sample_rate_hz) and min_rate <= tel.sample_rate_hz <= max_rate):
            reasons.append(f"sample_rate_out_of_range:{tel.sample_rate_hz}")

        # Invariant 4: Hardware LR4 crossover ON (0xC202 == 0xC0) & IPC4 DRC fence intact
        if tel.xover_reg != BQ_XOVER_ENABLE_BOTH:
            reasons.append(f"xover_disabled:0x{tel.xover_reg:02x}")
        if not tel.drc_switch_off:
            reasons.append("drc_switch_not_off")

        # Invariant 7: stream active
        if not tel.stream_active:
            reasons.append("stream_idle")

        if tel.guard_atten_db is not None and any(v < -1e-6 for v in tel.guard_atten_db.values()):
            reasons.append("guard_attenuating")

        # Invariant 5: coil temperatures finite & present for all 4 drivers, checked with hysteresis
        max_coil: float | None = None
        missing_t = [d for d in REQUIRED_DRIVERS if d not in tel.t_coil_c]
        if missing_t:
            reasons.append(f"missing_coil_temp:{','.join(missing_t)}")
        else:
            temps = [tel.t_coil_c[d] for d in REQUIRED_DRIVERS]
            if any(not math.isfinite(t) or t < self.cfg.t_ambient_min_c for t in temps):
                reasons.append("invalid_coil_temp")
            else:
                max_coil = max(temps)
                if self.state == BridgeState.UNLOCKED:
                    if max_coil >= self.cfg.t_unlock_ceiling_c:
                        reasons.append(f"thermal_trip:{max_coil:.2f}C>={self.cfg.t_unlock_ceiling_c:.1f}C")
                else:
                    re_enable_c = self.cfg.t_unlock_ceiling_c - self.cfg.t_hysteresis_c
                    if max_coil > re_enable_c:
                        reasons.append(f"thermal_hysteresis:{max_coil:.2f}C>{re_enable_c:.1f}C")

        if tel.t_steady_elevated_c is not None and self.state != BridgeState.UNLOCKED:
            re_enable_c = self.cfg.t_unlock_ceiling_c - self.cfg.t_hysteresis_c
            for drv, t_ss in tel.t_steady_elevated_c.items():
                if not math.isfinite(t_ss) or t_ss > re_enable_c:
                    reasons.append(f"predicted_steady_hot:{drv}={t_ss:.1f}C")

        # Invariant 6: woofer excursion finite & below trip/release threshold with hysteresis
        max_exc_ratio: float | None = None
        missing_x = [d for d in WOOFER_DRIVERS if d not in tel.excursion_peak_mm]
        if missing_x:
            reasons.append(f"missing_excursion:{','.join(missing_x)}")
        else:
            excs = [tel.excursion_peak_mm[d] for d in WOOFER_DRIVERS]
            if any(not math.isfinite(x) or x < 0.0 for x in excs):
                reasons.append("invalid_excursion")
            else:
                max_exc_ratio = max(excs) / self.cfg.x_max_mm
                if self.state == BridgeState.UNLOCKED:
                    if max_exc_ratio >= self.cfg.excursion_trip_ratio:
                        reasons.append(
                            f"excursion_trip:{max_exc_ratio:.3f}>={self.cfg.excursion_trip_ratio:.2f}"
                        )
                else:
                    if max_exc_ratio > self.cfg.excursion_release_ratio:
                        reasons.append(
                            f"excursion_hysteresis:{max_exc_ratio:.3f}>{self.cfg.excursion_release_ratio:.2f}"
                        )

        return reasons, max_coil, max_exc_ratio

    def evaluate_and_drive(self, now_s: float, telemetry: GuardTelemetry | None) -> BridgeDecision:
        """Evaluate one control period, drive kernel P4 controls, and publish telemetry."""
        if self.state == BridgeState.SHUTDOWN:
            dec = BridgeDecision(
                state=BridgeState.SHUTDOWN,
                unlocked=False,
                kicked=False,
                explicit_lock_sent=False,
                reasons=("shutdown",),
                max_coil_c=None,
                max_excursion_ratio=None,
            )
            self._publish_if_configured(now_s, telemetry, dec)
            return dec

        reasons, max_coil, max_exc = self._validate_telemetry(now_s, telemetry)

        if self.state == BridgeState.LOCKOUT:
            if now_s < self._lockout_until_s:
                reasons.append(f"lockout_active:{self._lockout_until_s - now_s:.1f}s")
            else:
                self.state = BridgeState.LOCKED
                self.events.append("lockout_expired")

        if reasons:
            was_unlocked = self.state == BridgeState.UNLOCKED
            self._healthy_since_s = None
            if was_unlocked:
                is_fault_trip = any(r != "stream_idle" for r in reasons)
                if is_fault_trip:
                    self._record_trip(now_s, ";".join(reasons))
                else:
                    self.state = BridgeState.LOCKED
                self._emit_lock_both(";".join(reasons))
                dec = BridgeDecision(
                    state=self.state,
                    unlocked=False,
                    kicked=False,
                    explicit_lock_sent=True,
                    reasons=tuple(reasons),
                    max_coil_c=max_coil,
                    max_excursion_ratio=max_exc,
                )
            else:
                dec = BridgeDecision(
                    state=self.state,
                    unlocked=False,
                    kicked=False,
                    explicit_lock_sent=False,
                    reasons=tuple(reasons),
                    max_coil_c=max_coil,
                    max_excursion_ratio=max_exc,
                )
            self._publish_if_configured(now_s, telemetry, dec)
            return dec

        if self._healthy_since_s is None:
            self._healthy_since_s = now_s

        if self.state != BridgeState.UNLOCKED:
            elapsed = now_s - self._healthy_since_s
            if elapsed + 1e-9 < self.cfg.unlock_holdoff_s:
                dec = BridgeDecision(
                    state=self.state,
                    unlocked=False,
                    kicked=False,
                    explicit_lock_sent=False,
                    reasons=(f"unlock_holdoff:{elapsed:.2f}s/{self.cfg.unlock_holdoff_s:.1f}s",),
                    max_coil_c=max_coil,
                    max_excursion_ratio=max_exc,
                )
                self._publish_if_configured(now_s, telemetry, dec)
                return dec
            if not self._emit_unlock_both(now_s):
                self._healthy_since_s = None
                self._record_trip(now_s, "alsa_write_failed")
                dec = BridgeDecision(
                    state=self.state,
                    unlocked=False,
                    kicked=False,
                    explicit_lock_sent=True,
                    reasons=("alsa_write_failed",),
                    max_coil_c=max_coil,
                    max_excursion_ratio=max_exc,
                )
                self._publish_if_configured(now_s, telemetry, dec)
                return dec
            self.state = BridgeState.UNLOCKED
            self.events.append(f"unlock(t={now_s:.3f},coil={max_coil:.1f}C)")
            dec = BridgeDecision(
                state=self.state,
                unlocked=True,
                kicked=True,
                explicit_lock_sent=False,
                reasons=(),
                max_coil_c=max_coil,
                max_excursion_ratio=max_exc,
            )
            self._publish_if_configured(now_s, telemetry, dec)
            return dec

        interval_s = self.cfg.heartbeat_interval_ms / 1000.0
        due = self._last_kick_s is None or (now_s - self._last_kick_s) >= interval_s - 1e-9
        if not due:
            dec = BridgeDecision(
                state=self.state,
                unlocked=True,
                kicked=False,
                explicit_lock_sent=False,
                reasons=(),
                max_coil_c=max_coil,
                max_excursion_ratio=max_exc,
            )
            self._publish_if_configured(now_s, telemetry, dec)
            return dec

        if not self._emit_unlock_both(now_s):
            self._healthy_since_s = None
            self._record_trip(now_s, "alsa_heartbeat_write_failed")
            dec = BridgeDecision(
                state=self.state,
                unlocked=False,
                kicked=False,
                explicit_lock_sent=True,
                reasons=("alsa_heartbeat_write_failed",),
                max_coil_c=max_coil,
                max_excursion_ratio=max_exc,
            )
            self._publish_if_configured(now_s, telemetry, dec)
            return dec

        dec = BridgeDecision(
            state=self.state,
            unlocked=True,
            kicked=True,
            explicit_lock_sent=False,
            reasons=(),
            max_coil_c=max_coil,
            max_excursion_ratio=max_exc,
        )
        self._publish_if_configured(now_s, telemetry, dec)
        return dec

    def fail_safe_ipc3_standby(self, now_s: float, reason: str) -> BridgeDecision:
        """Fail-safe handler when `PCM 3` (`Amp feedback`) is absent (e.g. IPC3 boot)."""
        self._healthy_since_s = None
        self._last_kick_s = None
        self.state = BridgeState.LOCKED
        locked = self._emit_lock_both(f"pcm3_absent:{reason}")
        dec = BridgeDecision(
            state=self.state,
            unlocked=False,
            kicked=False,
            explicit_lock_sent=locked,
            reasons=(f"pcm3_absent:{reason}",),
            max_coil_c=None,
            max_excursion_ratio=None,
        )
        self._publish_if_configured(now_s, None, dec)
        return dec

    def on_stall(self, now_s: float, *, send_explicit_lock: bool = True) -> BridgeDecision:
        """Handle IV-sense stream stall/timeout: stop kicking and optionally force explicit lock."""
        was_unlocked = self.state == BridgeState.UNLOCKED
        self._healthy_since_s = None
        self._last_kick_s = None
        if was_unlocked:
            self._record_trip(now_s, "iv_sense_stall")
        else:
            self.state = BridgeState.LOCKED
        locked_now = False
        if send_explicit_lock:
            self._emit_lock_both("iv_sense_stall")
            locked_now = True
        dec = BridgeDecision(
            state=self.state,
            unlocked=False,
            kicked=False,
            explicit_lock_sent=locked_now,
            reasons=("iv_sense_stall",),
            max_coil_c=None,
            max_excursion_ratio=None,
        )
        self._publish_if_configured(now_s, None, dec)
        return dec

    def shutdown(self, reason: str = "shutdown") -> None:
        """Idempotent immediate lock on clean exit, SIGTERM, or SIGINT."""
        if self.state == BridgeState.SHUTDOWN:
            return
        self.state = BridgeState.SHUTDOWN
        self._healthy_since_s = None
        self._emit_lock_both(reason)
        if self.publisher is not None:
            self.publisher.close()

    def install_signal_handlers(self, signals: Sequence[int] = (signal.SIGTERM, signal.SIGINT)) -> None:
        """Register SIGTERM/SIGINT handlers that immediately send explicit lock `0`."""
        def _handler(signum: int, _frame) -> None:
            sig_name = signal.Signals(signum).name
            self.shutdown(reason=f"signal:{sig_name}")

        for sig in signals:
            self._prev_sig_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handler)

    def restore_signal_handlers(self) -> None:
        for sig, prev in list(self._prev_sig_handlers.items()):
            signal.signal(sig, prev)
        self._prev_sig_handlers.clear()

    def __enter__(self) -> "P4DeadmanBridge":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown(reason="context_exit" if exc_type is None else f"exception:{exc_type.__name__}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="XPS 17 9720 SOF IPC4 PCM 3 V/I Thermal Observer & Kernel P4 Bridge"
    )
    ap.add_argument("--root", type=Path, default=Path("/"), help="Filesystem root for /sys & /proc checks")
    ap.add_argument("--card", default=CARD_DEFAULT, help="ALSA card name (default: sofsoundwire)")
    ap.add_argument("--shm-path", type=Path, default=DEFAULT_SHM_PATH, help="Lock-free binary telemetry path")
    ap.add_argument("--json-path", type=Path, default=None, help="Atomic JSON telemetry path")
    ap.add_argument(
        "--probe-only",
        action="store_true",
        help="Check SOF IPC4 PCM 3 availability, publish fail-safe standby telemetry if absent, and exit 0",
    )
    args = ap.parse_args(argv)

    ready, reason = probe_pcm3_amp_feedback(args.root, args.card)
    pub = LockFreeAmpTelemetryPublisher(shm_path=args.shm_path, json_path=args.json_path)
    try:
        if not ready:
            # Current boot is IPC3 (no PCM 3): fail safe without opening any capture device!
            pub.publish(
                timestamp_s=time.monotonic(),
                r_dc_ohm={d: 5.80 for d in REQUIRED_DRIVERS},
                t_vc_c={d: 30.0 for d in REQUIRED_DRIVERS},
                excursion_mm={d: 0.0 for d in WOOFER_DRIVERS},
                ipc4_pcm3_active=False,
                p4_unlocked=False,
                plausible=False,
                drc_fenced=True,
                xrun_count=0,
                state="standby_ipc3",
                reasons=(reason,),
            )
            print(f"p4_deadman_bridge: standby (PCM 3 Amp feedback not active: {reason})")
            return 0
        if args.probe_only:
            print(f"p4_deadman_bridge: ready ({reason})")
            return 0
    finally:
        pub.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
