#!/usr/bin/env python3
"""Comprehensive offline unit tests for P4DeadmanBridge + SOF IPC4 PCM 3 V/I Observer."""
from __future__ import annotations

import json
import math
import os
import signal
import struct
import sys
import tempfile
import unittest
from pathlib import Path

BRIDGE_DIR = Path(__file__).resolve().parent
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import p4_deadman_bridge as pb


def make_telemetry(
    now_s: float,
    *,
    frame_age_s: float = 0.010,
    calibration_trusted: bool = True,
    iv_slots: pb.IvSenseSlots | None = None,
    plausible: bool = True,
    xrun_count: int = 0,
    sample_rate_hz: float = 48000.0,
    drc_switch_off: bool = True,
    stream_active: bool = True,
    t_coil: float = 55.0,
    t_coil_overrides: dict[str, float] | None = None,
    excursion_mm: float = 0.20,
    t_steady_c: float | None = None,
    amp_present: tuple[bool, bool] = (True, True),
    guard_atten_db: dict[str, float] | None = None,
    dp2_capture_active: bool = True,
    xover_reg: int = pb.BQ_XOVER_ENABLE_BOTH,
) -> pb.GuardTelemetry:
    temps = {d: t_coil for d in pb.REQUIRED_DRIVERS}
    if t_coil_overrides:
        temps.update(t_coil_overrides)
    excs = {d: excursion_mm for d in pb.WOOFER_DRIVERS}
    steady = None if t_steady_c is None else {d: t_steady_c for d in pb.REQUIRED_DRIVERS}
    return pb.GuardTelemetry(
        timestamp_s=now_s - frame_age_s,
        calibration_trusted=calibration_trusted,
        iv_slots=iv_slots or pb.IvSenseSlots(),
        plausible=plausible,
        xrun_count=xrun_count,
        sample_rate_hz=sample_rate_hz,
        drc_switch_off=drc_switch_off,
        stream_active=stream_active,
        t_coil_c=temps,
        excursion_peak_mm=excs,
        t_steady_elevated_c=steady,
        amp_present=amp_present,
        guard_atten_db=guard_atten_db,
        dp2_capture_active=dp2_capture_active,
        xover_reg=xover_reg,
    )


class TestP4DeadmanBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 100.0
        self.backend = pb.MockAlsaControlBackend(clock=lambda: self.now)
        self.cfg = pb.BridgeConfig(
            heartbeat_interval_ms=50.0,
            max_frame_age_ms=150.0,
            t_unlock_ceiling_c=70.0,
            t_hysteresis_c=3.0,
            unlock_holdoff_s=1.0,
        )
        self.bridge = pb.P4DeadmanBridge(self.backend, self.cfg, clock=lambda: self.now)

    def _run_healthy_until_unlocked(self, step_s: float = 0.05) -> pb.BridgeDecision:
        """Feed healthy 50 ms frames until the holdoff finishes and bridge unlocks."""
        n_steps = int(round(self.cfg.unlock_holdoff_s / step_s)) + 1
        dec = None
        for _ in range(n_steps):
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now))
            if dec.unlocked:
                return dec
            self.now += step_s
            self.backend.advance_to(self.now)
        self.assertIsNotNone(dec)
        return dec

    def test_default_config_and_validation_bounds(self) -> None:
        default_cfg = pb.BridgeConfig()
        self.assertEqual(default_cfg.heartbeat_interval_ms, 50.0)
        self.assertLessEqual(default_cfg.heartbeat_interval_ms, 100.0)
        self.assertLess(default_cfg.max_frame_age_ms, pb.KERNEL_TIMEOUT_MS)
        self.assertEqual(default_cfg.ctl_left, "rt1316-1 Guard Drive Unlock")
        self.assertEqual(default_cfg.ctl_right, "rt1316-2 Guard Drive Unlock")
        self.assertEqual(default_cfg.unlock_holdoff_s, 10.0)
        self.assertEqual(pb.DIG_GAIN_UNLOCKED, 0xA5)

        with self.assertRaises(ValueError):
            pb.BridgeConfig(heartbeat_interval_ms=120.0)
        with self.assertRaises(ValueError):
            pb.BridgeConfig(max_frame_age_ms=250.0)

    def test_starts_locked_respects_holdoff_and_heartbeat_cadence(self) -> None:
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.target_regs(pb.CTL_LEFT), (0x01, 0xBF, 0xBF))

        for i in range(20):  # 0.00 .. 0.95 s
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now))
            self.assertFalse(dec.unlocked, f"Unlocked prematurely at step {i}")
            self.assertFalse(dec.kicked)
            self.assertTrue(self.backend.all_locked())
            self.now += 0.05
            self.backend.advance_to(self.now)

        dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now))
        self.assertTrue(dec.unlocked)
        self.assertTrue(dec.kicked)
        self.assertTrue(self.backend.all_unlocked())
        self.assertEqual(self.backend.target_regs(pb.CTL_LEFT), (0x05, 0xA5, 0xA5))
        self.assertEqual(self.backend.target_regs(pb.CTL_RIGHT), (0x05, 0xA5, 0xA5))

        kick_times_left = []
        for _ in range(40):
            self.now += 0.05
            self.backend.advance_to(self.now)
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now))
            self.assertTrue(dec.unlocked)
            self.assertTrue(dec.kicked)
            self.assertTrue(self.backend.all_unlocked())
            kick_times_left.append(self.now)

        for a, b in zip(kick_times_left, kick_times_left[1:]):
            self.assertLessEqual((b - a) * 1000.0, 100.0 + 1e-6)
        self.assertTrue(all(v == 0xDEC1BE15 for _, _, v in self.backend.write_log))
        self.assertEqual(
            {ctl for _, ctl, _ in self.backend.write_log},
            {"rt1316-1 Guard Drive Unlock", "rt1316-2 Guard Drive Unlock"},
        )

    def test_hardened_p4_requires_dp2_capture_and_xover_0xc0(self) -> None:
        """Verify 7.2.15.3 P4 refuses unlock and immediately locks if DP2 capture or 0xC202!=0xC0 drops."""
        # 1) DP2 capture inactive -> never unlocks even with active playback stream
        for _ in range(25):
            dec = self.bridge.evaluate_and_drive(
                self.now,
                make_telemetry(self.now, dp2_capture_active=False, stream_active=True),
            )
            self.assertFalse(dec.unlocked)
            self.assertIn("dp2_capture_inactive", dec.reasons)
            self.now += 0.05
        self.assertEqual(len(self.backend.write_log), 0)

        # 2) Crossover 0xC202 == 0x00 -> never unlocks
        for _ in range(25):
            dec = self.bridge.evaluate_and_drive(
                self.now,
                make_telemetry(self.now, xover_reg=0x00),
            )
            self.assertFalse(dec.unlocked)
            self.assertIn("xover_disabled:0x00", dec.reasons)
            self.now += 0.05
        self.assertEqual(len(self.backend.write_log), 0)

        # 3) While unlocked, dropping 0xC202 -> 0x00 in either telemetry or kernel immediately locks!
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, xover_reg=0x00))
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.target_regs(pb.CTL_LEFT), (0x01, 0xBF, 0xBF))

        # 4) Kernel-side mock guard independently locks if xover_reg != 0xC0 or dp2_capture_active == False
        self.now += 0.05
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.backend.set_xover_reg(0x00)
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.target_regs(pb.CTL_LEFT), (0x01, 0xBF, 0xBF))

    def test_refuses_unlock_on_untrusted_calibration_or_slot_collision_or_drc_on(self) -> None:
        for _ in range(30):
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, calibration_trusted=False))
            self.assertFalse(dec.unlocked)
            self.assertIn("calibration_untrusted", dec.reasons)
            self.now += 0.05
        self.assertEqual(len(self.backend.write_log), 0)

        colliding = pb.IvSenseSlots(0xA0, 0xB1, 0xA0, 0xB1)
        for _ in range(30):
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, iv_slots=colliding))
            self.assertFalse(dec.unlocked)
            self.assertTrue(any(r.startswith("iv_slot_invalid") for r in dec.reasons))
            self.now += 0.05
        self.assertEqual(len(self.backend.write_log), 0)

        for _ in range(30):
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, drc_switch_off=False))
            self.assertFalse(dec.unlocked)
            self.assertIn("drc_switch_not_off", dec.reasons)
            self.now += 0.05
        self.assertEqual(len(self.backend.write_log), 0)

    def test_thermal_trip_immediate_lock_and_hysteresis_reunlock(self) -> None:
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.assertTrue(self.backend.all_unlocked())

        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, t_coil=69.5))
        self.assertTrue(dec.unlocked)

        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(
            self.now,
            make_telemetry(self.now, t_coil=60.0, t_coil_overrides={"right_tweeter": 70.1}),
        )
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.write_log[-2][2], 0)
        self.assertEqual(self.backend.write_log[-1][2], 0)
        self.assertEqual(self.backend.target_regs(pb.CTL_LEFT), (0x01, 0xBF, 0xBF))

        for _ in range(30):
            self.now += 0.05
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, t_coil=68.5))
            self.assertFalse(dec.unlocked)
            self.assertTrue(any(r.startswith("thermal_hysteresis") for r in dec.reasons))

        self.now += 0.05
        dec = self._run_healthy_until_unlocked()
        self.assertTrue(dec.unlocked)
        self.assertTrue(self.backend.all_unlocked())

    def test_excursion_trip_and_hysteresis(self) -> None:
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)

        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, excursion_mm=0.46))
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())

        for _ in range(30):
            self.now += 0.05
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, excursion_mm=0.42))
            self.assertFalse(dec.unlocked)

        self.now += 0.05
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)

    def test_xrun_nan_and_stream_idle_immediate_lock(self) -> None:
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, xrun_count=1))
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())

        self.now += 0.05
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(
            self.now,
            make_telemetry(self.now, t_coil_overrides={"left_woofer": math.nan}),
        )
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())

        self.now += 0.05
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.now += 0.05
        dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, stream_active=False))
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertEqual(dec.state, pb.BridgeState.LOCKED)
        self.assertTrue(self.backend.all_locked())

    def test_stall_stops_kicking_and_kernel_250ms_watchdog_autonomously_locks(self) -> None:
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        t_last_kick = self.now
        self.assertTrue(self.backend.all_unlocked())

        dec = self.bridge.on_stall(self.now + 0.16, send_explicit_lock=False)
        self.assertFalse(dec.unlocked)
        self.assertFalse(dec.kicked)

        self.now = t_last_kick + 0.200
        expired_200 = self.backend.advance_to(self.now)
        self.assertEqual(expired_200, {pb.CTL_LEFT: False, pb.CTL_RIGHT: False})
        self.assertTrue(self.backend.all_unlocked())

        self.now = t_last_kick + 0.250
        expired_250 = self.backend.advance_to(self.now)
        self.assertEqual(expired_250, {pb.CTL_LEFT: True, pb.CTL_RIGHT: True})
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.target_regs(pb.CTL_LEFT), (0x01, 0xBF, 0xBF))
        self.assertEqual(self.backend.target_regs(pb.CTL_RIGHT), (0x01, 0xBF, 0xBF))

        self.now += 0.05
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.now += 0.05
        dec_stale = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, frame_age_s=0.160))
        self.assertFalse(dec_stale.unlocked)
        self.assertTrue(dec_stale.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())

    def test_asymmetric_alsa_write_failure_rolls_back_symmetrically(self) -> None:
        self.backend.fail_controls.add(pb.CTL_RIGHT)
        for _ in range(21):
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now))
            self.now += 0.05
        self.assertFalse(dec.unlocked)
        self.assertTrue(dec.explicit_lock_sent)
        self.assertFalse(self.backend.guards[pb.CTL_LEFT].unlocked)
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.write_log[-1], (self.now - 0.05, pb.CTL_LEFT, 0))

    def test_flapping_protection_triggers_lockout(self) -> None:
        for trip_idx in range(3):
            self.assertTrue(self._run_healthy_until_unlocked().unlocked, f"unlock #{trip_idx}")
            self.now += 0.05
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, t_coil=72.0))
            self.assertFalse(dec.unlocked)
            self.now += 0.05

        self.assertEqual(self.bridge.state, pb.BridgeState.LOCKOUT)
        for _ in range(30):
            dec = self.bridge.evaluate_and_drive(self.now, make_telemetry(self.now, t_coil=55.0))
            self.assertFalse(dec.unlocked)
            self.assertEqual(self.bridge.state, pb.BridgeState.LOCKOUT)
            self.now += 0.05

        self.now += 605.0
        self.backend.advance_to(self.now)
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)

    def test_sigterm_and_context_manager_emit_explicit_lock(self) -> None:
        self.assertTrue(self._run_healthy_until_unlocked().unlocked)
        self.assertTrue(self.backend.all_unlocked())
        self.bridge.install_signal_handlers((signal.SIGTERM,))
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        finally:
            self.bridge.restore_signal_handlers()

        self.assertEqual(self.bridge.state, pb.BridgeState.SHUTDOWN)
        self.assertTrue(self.backend.all_locked())
        self.assertEqual(self.backend.write_log[-2][1:], (pb.CTL_LEFT, 0))
        self.assertEqual(self.backend.write_log[-1][1:], (pb.CTL_RIGHT, 0))

        dec = self.bridge.evaluate_and_drive(self.now + 0.05, make_telemetry(self.now + 0.05))
        self.assertFalse(dec.unlocked)
        self.assertEqual(dec.state, pb.BridgeState.SHUTDOWN)

        backend2 = pb.MockAlsaControlBackend(clock=lambda: self.now)
        with pb.P4DeadmanBridge(backend2, self.cfg, clock=lambda: self.now) as b2:
            for _ in range(25):
                b2.evaluate_and_drive(self.now, make_telemetry(self.now))
                self.now += 0.05
            self.assertTrue(backend2.all_unlocked())
        self.assertTrue(backend2.all_locked())
        self.assertEqual(backend2.write_log[-1][2], 0)

    def test_systemd_dropin_and_speaker_guard_adapter(self) -> None:
        dropin = BRIDGE_DIR / "omarchy-speaker-guard-p4.conf"
        self.assertTrue(dropin.is_file())
        raw = dropin.read_text(encoding="utf-8")
        self.assertIn("SPK_GUARD_P4_MAGIC=0xdec1be15", raw)
        self.assertIn("SPK_GUARD_P4_HEARTBEAT_MS=50", raw)
        self.assertIn('ExecStopPost=-/usr/bin/amixer -c sofsoundwire -q cset "name=rt1316-1 Guard Drive Unlock" 0', raw)
        self.assertIn('ExecStopPost=-/usr/bin/amixer -c sofsoundwire -q cset "name=rt1316-2 Guard Drive Unlock" 0', raw)

        class _FakeGuardOutput:
            health = "healthy"
            reasons = ()
            temps = {d: 58.0 for d in pb.REQUIRED_DRIVERS}
            atten_db = {"left": 0.0, "right": 0.0}

        tel = pb.GuardTelemetry.from_speaker_guard_output(
            timestamp_s=self.now - 0.01,
            guard_output=_FakeGuardOutput(),
            calibration_trusted=True,
            iv_slots=pb.IvSenseSlots(),
            xrun_count=0,
            sample_rate_hz=48000.0,
            drc_switch_off=True,
            stream_active=True,
            excursion_peak_mm={"left_woofer": 0.2, "right_woofer": 0.2},
        )
        self.assertTrue(tel.plausible)
        self.assertEqual(tel.t_coil_c["left_woofer"], 58.0)

    def test_pcm3_vi_thermal_observer_rdc_accuracy_and_reactive_rejection(self) -> None:
        """Verify 48 kHz V/I observer recovers exact R_dc(T) & T_vc despite reactive inductance L_e."""
        cfg = pb.ViObserverConfig(fs_hz=48000.0, r_dc_25c_ohm=5.80, alpha_cu_per_k=0.00393)
        obs_engine = pb.Pcm3ViThermalObserver(cfg)

        # Simulate heated left coil at T_true = 65.0 C and cool right coil at T_true = 35.0 C
        # driven at 55 Hz INCLUDING reactive voice-coil inductance V = R_true * I + L_e * dI/dt!
        t_left_true = 65.0
        t_right_true = 35.0
        r_left_true = obs_engine.rdc_from_temp(t_left_true)
        r_right_true = obs_engine.rdc_from_temp(t_right_true)
        freq = 55.0
        w = 2.0 * math.pi * freq
        i_pk = 0.22  # Amps

        last_obs = None
        sample_idx = 0
        for blk in range(40):  # 2.0 seconds of 50 ms (2400-frame) S32_LE blocks
            buf = bytearray()
            for _ in range(2400):
                t_sec = sample_idx / cfg.fs_hz
                s = math.sin(w * t_sec)
                c = math.cos(w * t_sec)
                il = i_pk * s
                ir = i_pk * s
                vl = r_left_true * il + cfg.l_e_h * (i_pk * w * c)
                vr = r_right_true * ir + cfg.l_e_h * (i_pk * w * c)
                buf.extend(
                    struct.pack(
                        "<4i",
                        int(round((vl / cfg.v_fullscale_pk) * 2147483647)),
                        int(round((il / cfg.i_fullscale_pk) * 2147483647)),
                        int(round((vr / cfg.v_fullscale_pk) * 2147483647)),
                        int(round((ir / cfg.i_fullscale_pk) * 2147483647)),
                    )
                )
                sample_idx += 1
            last_obs = obs_engine.process_s32le_bytes(bytes(buf), 100.0 + blk * 0.05)

        self.assertIsNotNone(last_obs)
        self.assertTrue(last_obs.plausible)
        self.assertTrue(last_obs.stream_active)
        self.assertAlmostEqual(last_obs.r_dc_ohm["left_woofer"], r_left_true, delta=0.05)
        self.assertAlmostEqual(last_obs.r_dc_ohm["right_woofer"], r_right_true, delta=0.05)
        self.assertAlmostEqual(last_obs.t_vc_c["left_woofer"], t_left_true, delta=1.5)
        self.assertAlmostEqual(last_obs.t_vc_c["right_woofer"], t_right_true, delta=1.5)

        # Implausible open-circuit fault (R = 25 Ohm > 12.5 Ohm) -> flags plausible=False -> locks P4!
        fault_frames = []
        for k in range(2400):
            s = math.sin(w * (k / cfg.fs_hz))
            fault_frames.append((3.5 * s, 0.10 * s, 1.5 * s, 0.22 * s))  # R_left = 35 Ohm!
        for _ in range(15):
            fault_obs = obs_engine.process_vi_frames(fault_frames, 105.0)
        self.assertFalse(fault_obs.plausible)
        self.assertTrue(any("rdc_out_of_bounds" in r for r in fault_obs.reasons))

    def test_lock_free_seqlock_shm_and_json_telemetry_and_ipc3_failsafe(self) -> None:
        """Verify 128B seqlock `/dev/shm` + atomic JSON publishing AND IPC3 fail-safe standby."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            shm_file = tdir / "xps17_amp_telemetry"
            json_file = tdir / "xps17-amp-telemetry.json"

            # 1) Simulate IPC3 current boot (ipc_type = -1, no pcm3c)
            ipc3_root = tdir / "ipc3_root"
            (ipc3_root / "sys/module/snd_sof/parameters").mkdir(parents=True)
            (ipc3_root / "proc/asound/sofsoundwire/pcm2p").mkdir(parents=True)
            (ipc3_root / "sys/module/snd_sof/parameters/ipc_type").write_text("-1\n", encoding="utf-8")

            ok_ipc3, reason_ipc3 = pb.probe_pcm3_amp_feedback(ipc3_root)
            self.assertFalse(ok_ipc3)
            self.assertIn("sof_ipc_not_ipc4", reason_ipc3)

            rc = pb.main([
                "--root", str(ipc3_root),
                "--shm-path", str(shm_file),
                "--json-path", str(json_file),
                "--probe-only",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(shm_file.stat().st_size, pb.SHM_TELEMETRY_SIZE)

            shm_snap = pb.read_shm_amp_telemetry(shm_file)
            self.assertIsNotNone(shm_snap)
            self.assertFalse(shm_snap["ipc4_pcm3_active"])
            self.assertFalse(shm_snap["p4_unlocked"])
            self.assertEqual(shm_snap["seq"] % 2, 0)

            json_snap = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(json_snap["state"], "standby_ipc3")
            self.assertFalse(json_snap["ipc4_pcm3_active"])

            # 2) Simulate next IPC4 boot (ipc_type = 1, pcm3c "Amp feedback" present)
            ipc4_root = tdir / "ipc4_root"
            (ipc4_root / "sys/module/snd_sof/parameters").mkdir(parents=True)
            (ipc4_root / "proc/asound/sofsoundwire/pcm3c").mkdir(parents=True)
            (ipc4_root / "sys/module/snd_sof/parameters/ipc_type").write_text("1\n", encoding="utf-8")
            (ipc4_root / "proc/asound/sofsoundwire/pcm3c/info").write_text(
                "card: 1\ndevice: 3\nsubdevice: 0\nstream: CAPTURE\nid: Amp feedback (*)\nname: Amp feedback (*)\n",
                encoding="utf-8",
            )
            ok_ipc4, reason_ipc4 = pb.probe_pcm3_amp_feedback(ipc4_root)
            self.assertTrue(ok_ipc4)
            self.assertEqual(reason_ipc4, "ipc4_pcm3_amp_feedback_ready")

            # 3) Bridge coupled with LockFreeAmpTelemetryPublisher updates seqlock cleanly
            pub = pb.LockFreeAmpTelemetryPublisher(shm_path=shm_file, json_path=json_file)
            try:
                b_pub = pb.P4DeadmanBridge(
                    self.backend, self.cfg, clock=lambda: self.now, telemetry_publisher=pub
                )
                for _ in range(25):
                    dec = b_pub.evaluate_and_drive(self.now, make_telemetry(self.now, t_coil=52.5))
                    self.now += 0.05
                    self.backend.advance_to(self.now)
                self.assertTrue(dec.unlocked)

                live_shm = pb.read_shm_amp_telemetry(shm_file)
                self.assertIsNotNone(live_shm)
                self.assertTrue(live_shm["ipc4_pcm3_active"])
                self.assertTrue(live_shm["p4_unlocked"])
                self.assertTrue(live_shm["plausible"])
                self.assertAlmostEqual(live_shm["t_vc_c"]["left_woofer"], 52.5, places=2)

                # Fail-safe IPC3 transition locks both amps immediately
                dec_sb = b_pub.fail_safe_ipc3_standby(self.now, "ipc3_fallback")
                self.assertFalse(dec_sb.unlocked)
                self.assertTrue(self.backend.all_locked())
                sb_shm = pb.read_shm_amp_telemetry(shm_file)
                self.assertFalse(sb_shm["p4_unlocked"])
                self.assertFalse(sb_shm["ipc4_pcm3_active"])
            finally:
                pub.close()

    def test_real_speaker_guard_two_node_integration(self) -> None:
        sg_root = Path("/home/akshaybapat/project/xps17-speaker-stack/sense/design/guard")
        model_ini = Path("/home/akshaybapat/project/xps17-speaker-stack/sense/design/model/xps17-9720.ini")
        if not (sg_root.is_dir() and model_ini.is_file()):
            self.skipTest("speaker_guard reference tree not present")

        sys.path.insert(0, str(sg_root))
        try:
            from speaker_guard import model as sg_model
            from speaker_guard.guard import Guard
            from speaker_guard.sense import Block
        finally:
            sys.path.pop(0)

        raw_m = sg_model.load(model_ini)
        self.assertFalse(raw_m.elevation_allowed()[0])

        m = raw_m.trusted()
        self.assertTrue(m.elevation_allowed()[0])
        g = Guard(m, "elevated", now=self.now, state=None, first_start=True)

        for step in range(25):
            t = self.now + step * 0.05
            self.backend.advance_to(t)
            blk = Block(
                t=t,
                frames=2400,
                rms=(10.0, 10.0, 10.0, 10.0),
                peak=(50, 50, 50, 50),
                digest=step + 1,
                ref_rms={"left": 0.001, "right": 0.001},
                rate_hz=48000.0,
            )
            g_out = g.step(
                blk,
                applied_db={"left": 0.0, "right": 0.0},
                gate_open={"left": self.backend.guards[pb.CTL_LEFT].unlocked,
                           "right": self.backend.guards[pb.CTL_RIGHT].unlocked},
            )
            tel = pb.GuardTelemetry.from_speaker_guard_output(
                timestamp_s=t,
                guard_output=g_out,
                calibration_trusted=m.elevation_allowed()[0],
                iv_slots=pb.IvSenseSlots(),
                xrun_count=0,
                sample_rate_hz=48000.0,
                drc_switch_off=True,
                stream_active=True,
                excursion_peak_mm={"left_woofer": 0.15, "right_woofer": 0.15},
            )
            dec = self.bridge.evaluate_and_drive(t, tel)
        self.assertTrue(dec.unlocked)
        self.assertTrue(self.backend.all_unlocked())

        t_fault = self.now + 25 * 0.05
        self.backend.advance_to(t_fault)
        bad_blk = Block(
            t=t_fault,
            frames=2400,
            rms=(9000000.0, 10.0, 10.0, 10.0),
            peak=(8388607, 50, 50, 50),
            digest=9999,
            ref_rms={"left": 0.001, "right": 0.001},
            rate_hz=48000.0,
        )
        g_fault = g.step(bad_blk, applied_db={"left": 0.0, "right": 0.0}, gate_open={"left": True, "right": True})
        self.assertEqual(g_fault.health, "fault")
        tel_fault = pb.GuardTelemetry.from_speaker_guard_output(
            timestamp_s=t_fault,
            guard_output=g_fault,
            calibration_trusted=m.elevation_allowed()[0],
            iv_slots=pb.IvSenseSlots(),
            xrun_count=0,
            sample_rate_hz=48000.0,
            drc_switch_off=True,
            stream_active=True,
            excursion_peak_mm={"left_woofer": 0.15, "right_woofer": 0.15},
        )
        dec_fault = self.bridge.evaluate_and_drive(t_fault, tel_fault)
        self.assertFalse(dec_fault.unlocked)
        self.assertTrue(dec_fault.explicit_lock_sent)
        self.assertTrue(self.backend.all_locked())


if __name__ == "__main__":
    unittest.main(verbosity=2)
