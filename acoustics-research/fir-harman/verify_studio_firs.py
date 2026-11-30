#!/usr/bin/env python3
"""
Standalone verification gate for Studio Ultra v2.0 32,768-tap dual-channel (h_L != h_R)
mixed-phase FDW FIR kernels (`acoustics-research/kernels/*.wav`) and unified
`acoustics-research/dsp_params.json`.

Pure Python 3 stdlib + numpy only (zero mic/audio access).
Run under E-cores:
  taskset -c 12-19 nice -n 19 /usr/bin/python3 verify_studio_firs.py
"""

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ACOUSTICS_DIR = Path("/home/akshaybapat/project/xps17-studio-audio/acoustics-research")
KERNELS_DIR = ACOUSTICS_DIR / "kernels"
PARAMS_JSON = ACOUSTICS_DIR / "dsp_params.json"
METRICS_JSON = ACOUSTICS_DIR / "fir-harman" / "fir_metrics.json"

SR = 48000
NTAPS = 32768
NFFT = 131072
PRE_DELAY = 256


def read_wav_f32_stereo(path: Path) -> dict:
    raw = path.read_bytes()
    assert len(raw) == 262200, f"{path.name}: expected 262200 bytes, got {len(raw)}"
    assert raw[0:4] == b"RIFF" and raw[8:12] == b"WAVE"
    pos = 12
    fmt = None
    fact_frames = None
    data = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        pos += 8
        payload = raw[pos : pos + csz]
        if cid == b"fmt ":
            wfmt, ch, sr, br, ba, bps = struct.unpack_from("<HHIIHH", payload, 0)
            fmt = (wfmt, ch, sr, bps)
        elif cid == b"fact":
            fact_frames = struct.unpack_from("<I", payload, 0)[0]
        elif cid == b"data":
            data = payload
        pos += csz + (csz & 1)
    assert fmt == (3, 2, SR, 32), f"{path.name}: bad fmt {fmt}"
    assert fact_frames == NTAPS, f"{path.name}: bad fact_frames {fact_frames}"
    samples = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
    assert samples.shape == (NTAPS, 2)
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "left": samples[:, 0].astype(np.float64),
        "right": samples[:, 1].astype(np.float64),
    }


def main() -> int:
    params = json.loads(PARAMS_JSON.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    # 1. Verify unified dsp_params.json physics & FIR contract
    kp = params["klippel_physics"]
    assert kp["f_tc"] == 390.0 and kp["Q_tc"] == 1.48
    assert kp["x_max_mm"] == 0.4 and kp["x_safe_mm"] == 0.34 and kp["peak_hz"] == 342.54
    assert params["excursion"]["f0_hz"] == 390.0 and params["excursion"]["q_ts"] == 1.48

    sh = params["sliding_hpf"]
    assert sh["topology"] == "BW4" and sh["f_rest"] == 82.0 and sh["f_max"] == 158.0
    assert abs(sh["q1"] - 0.5411961) < 1e-6 and abs(sh["q2"] - 1.3065630) < 1e-6

    th = params["thermal_protection_model"]
    assert th["r_dc_ohm"] == 5.8 and th["alpha_cu"] == 0.00393
    assert th["tau_vc_s"] == 1.5 and th["tau_mag_s"] == 40.0
    assert th["t_soft_c"] == 82.0 and th["t_hard_c"] == 98.0

    sp = params["spatial"]
    assert sp["itd_us"] == 151.8 and sp["speaker_span_m"] == 0.34 and sp["listener_dist_m"] == 0.55

    ld = params["loudness"]
    assert ld["ref_phon"] == 72.0 and ld["target_lufs"] == -14.0

    fir = params["fir"]
    assert fir["taps"] == NTAPS and fir["pre_delay_samples"] == PRE_DELAY and fir["true_stereo"] is True

    # 2. Verify all 4 XPS 17 dual-channel WAVs + 4 portable WAVs
    f = np.fft.rfftfreq(NFFT, 1.0 / SR)
    wband = (f >= 200.0) & (f <= 12000.0)
    pink_w = 1.0 / f[wband]
    i1k = int(np.argmin(np.abs(f - 1000.0)))
    i150 = int(np.argmin(np.abs(f - 150.0)))
    i2500 = int(np.argmin(np.abs(f - 2500.0)))
    i5350 = int(np.argmin(np.abs(f - 5350.0)))

    for key in ("deep", "spatial", "reference", "voice"):
        wav = read_wav_f32_stereo(KERNELS_DIR / f"xps17-studio-{key}.wav")
        hl, hr = wav["left"], wav["right"]
        assert wav["sha256"] == params["fir_kernels"]["modes"][key]["sha256"]
        assert wav["sha256"] == metrics["kernels"][key]["wav_format"]["sha256"]
        assert np.all(np.isfinite(hl)) and np.all(np.isfinite(hr))
        assert int(np.argmax(np.abs(hl))) == PRE_DELAY
        assert int(np.argmax(np.abs(hr))) == PRE_DELAY
        pk_l, pk_r = float(np.max(np.abs(hl))), float(np.max(np.abs(hr)))
        assert pk_l < 1.0 and pk_r < 1.0
        pre_l = 20.0 * math.log10(max(float(np.max(np.abs(hl[:192]))), 1e-15) / pk_l)
        pre_r = 20.0 * math.log10(max(float(np.max(np.abs(hr[:192]))), 1e-15) / pk_r)
        assert pre_l < -80.0 and pre_r < -80.0

        HL = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(hl, NFFT)), 1e-12))
        HR = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(hr, NFFT)), 1e-12))
        H_avg = 0.5 * (HL + HR)
        rel = H_avg - H_avg[i1k]
        rms_st = 0.5 * (float(np.sum(HL[wband] * pink_w) / np.sum(pink_w)) +
                        float(np.sum(HR[wband] * pink_w) / np.sum(pink_w)))
        max_lr_db = float(np.max(np.abs(HL[wband] - HR[wband])))
        sub140_lr = float(np.max(np.abs(HL[f <= 140.0] - HR[f <= 140.0])))
        assert abs(rms_st) < 0.02
        assert max_lr_db >= 2.50, f"{key}: L!=R too small ({max_lr_db:.2f} dB)"
        assert sub140_lr < 0.05, f"{key}: <140 Hz L/R mismatch ({sub140_lr:.4f} dB)"
        assert rel[i150] <= 3.80 and rel[i5350] <= 5.60
        if key != "voice":
            assert rel[i2500] >= -2.90
        print(
            f"[PASS] xps17-studio-{key}.wav | pk=256/256 | pre={max(pre_l,pre_r):+.1f} dB | "
            f"max|L-R|={max_lr_db:.2f} dB | 150Hz={rel[i150]:+.2f} | 2.5kHz={rel[i2500]:+.2f} | 5.35kHz={rel[i5350]:+.2f}"
        )

        pwav = read_wav_f32_stereo(KERNELS_DIR / f"portable-studio-{key}.wav")
        assert pwav["sha256"] == params["fir_kernels"]["portable_modes"][key]["sha256"]
        assert int(np.argmax(np.abs(pwav["left"]))) == PRE_DELAY
        assert float(np.max(np.abs(pwav["left"]))) < 1.0

    print("ALL 8 KERNELS + UNIFIED dsp_params.json VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
