#!/usr/bin/env python3
"""Generate and mathematically verify rt1316-xps17-bq-tables.h (stdlib only).

Usage:
  gen_bq_tables.py write   Generate rt1316-xps17-bq-tables.h + bq_tables_verification.txt
  gen_bq_tables.py check   Verify header matches generator and all LR4 + safety bounds hold

Profiles generated (both exact 134-write / 402-byte ALC1316 register tables):
  0. RT1316_BQ_PROFILE_STOCK_DELL ("Stock Dell"):
     Exact dell_0b00_bq_params (134 writes) from Linux v7.2.15
     sound/soc/sdw_utils/soc_sdw_rt_amp_coeff_tables.h (verified bit-for-bit
     against RBJ 44.1 kHz synthesis of Dell's vendor UI fields; preserved for
     instant rollback).
  1. RT1316_BQ_PROFILE_PRECISION_48K ("Precision 48kHz LR4"):
     True 48 kHz 4th-order Linkwitz-Riley (LR4, 24 dB/oct) crossover at
     Fc = 2300.0 Hz:
       - SPOL (Woofer):  BQ1 = BW2 LPF (2300 Hz, Q = 1/sqrt(2))
                         BQ2 = BW2 LPF (2300 Hz, Q = 1/sqrt(2))
       - SPOR (Tweeter): BQ1 = BW2 HPF (2300 Hz, Q = 1/sqrt(2))
                         BQ2 = BW2 HPF (2300 Hz, Q = 1/sqrt(2))
       - Polarity:       +1.0 (0x08000000) on all 4 pre/post volume words
     Exact all-pass coherent electrical sum:
       H_LP4(z) + H_HP4(z) = (a2 + a1*z^-1 + z^-2) / (1 + a1*z^-1 + a2*z^-2) = H_AP2(z)
       - Phase difference |arg(SPOL) - arg(SPOR)| == 0.0000 deg across 20 Hz..20 kHz
       - Coherent sum 20*log10(|H_SPOL + H_SPOR|) within +/-0.00001 dB across 20 Hz..20 kHz
       - Crossover point @ 2300 Hz: -6.0206 dB on both SPOL and SPOR
"""

import cmath
import math
import os
import re
import sys

LIMIT_STOCK_DB = 2.0
LIMIT_PRECISION_DB = 0.01
LR4_COHERENT_SUM_TOL_DB = 0.00001
LR4_PHASE_DIFF_TOL_DEG = 0.0005
FS = 48000.0
FC_LR4_HZ = 2300.0
Q_BW2 = 1.0 / math.sqrt(2.0)

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK_SRC = (
    "/home/akshaybapat/project/xps17-speaker-stack/module/dl-kernelorg/"
    "sound_soc_sdw_utils_soc_sdw_rt_amp_coeff_tables.h"
)
OUT_HEADER = os.path.join(HERE, "rt1316-xps17-bq-tables.h")
OUT_VERIFY = os.path.join(HERE, "bq_tables_verification.txt")

FORBIDDEN_REGS = {
    0xC000, 0xC050, 0xC082, 0xC093, 0xC09C, 0xC09D, 0xC0A3, 0xC102, 0xC60E,
}

BQ_BASES = (0xC203, 0xC217, 0xC22B, 0xC23F)

# Stock Dell vendor UI fields (proven to reproduce dell_0b00_bq_params at 44.1 kHz
# with 0 LSB difference across all 80 coefficient bytes).
STOCK_DESIGN_44K1 = {
    0xC203: (2, 5000.0, 5000.0 / 6000.0),  # SPOL BQ1: LPF 5000 Hz, Q = 0.8333
    0xC217: (1, 20.0, 20.0 / 20.0),        # SPOL BQ2: HPF 20 Hz, Q = 1.0
    0xC22B: (1, 1000.0, 1000.0 / 950.0),   # SPOR BQ1: HPF 1000 Hz, Q = 1.0526
    0xC23F: (1, 20.0, 20.0 / 20.0),        # SPOR BQ2: HPF 20 Hz, Q = 1.0
}

# True 48 kHz 24 dB/oct Linkwitz-Riley (LR4) crossover at Fc = 2300 Hz:
# Cascaded identical 2nd-order Butterworth (Q = 1/sqrt(2) = 0.70710678) across BQ1 + BQ2.
PRECISION_LR4_48K = {
    0xC203: (2, FC_LR4_HZ, Q_BW2),  # SPOL BQ1: Woofer BW2 LPF 2300 Hz (stage 1 of LR4)
    0xC217: (2, FC_LR4_HZ, Q_BW2),  # SPOL BQ2: Woofer BW2 LPF 2300 Hz (stage 2 of LR4)
    0xC22B: (1, FC_LR4_HZ, Q_BW2),  # SPOR BQ1: Tweeter BW2 HPF 2300 Hz (stage 1 of LR4)
    0xC23F: (1, FC_LR4_HZ, Q_BW2),  # SPOR BQ2: Tweeter BW2 HPF 2300 Hz (stage 2 of LR4)
}


def rbj_biquad(kind: int, f0: float, q: float, fs: float) -> list[float]:
    """Compute RBJ / exact bilinear 2nd-order LPF (kind=2) or HPF (kind=1) [b0,b1,b2,a1,a2]."""
    w = 2.0 * math.pi * f0 / fs
    al = math.sin(w) / (2.0 * q)
    c = math.cos(w)
    a0 = 1.0 + al
    if kind == 2:
        b = [(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0]
    elif kind == 1:
        b = [(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0]
    else:
        raise ValueError(f"Unsupported biquad kind {kind}")
    return [x / a0 for x in b] + [-2.0 * c / a0, (1.0 - al) / a0]


def encode_q527(x: float) -> list[int]:
    """Encode float to 4 big-endian bytes in signed Q5.27 fixed-point."""
    v = int(round(x * (1 << 27)))
    if v < -(1 << 31) or v >= (1 << 31):
        raise ValueError(f"Q5.27 overflow for {x}")
    u = v & 0xFFFFFFFF
    return [(u >> s) & 0xFF for s in (24, 16, 8, 0)]


def decode_q527(bs: list[int]) -> float:
    """Decode 4 big-endian bytes in signed Q5.27 fixed-point to float."""
    u = (bs[0] << 24) | (bs[1] << 16) | (bs[2] << 8) | bs[3]
    if u & 0x80000000:
        u -= 1 << 32
    return u / float(1 << 27)


def decode_q527_int(bs: list[int]) -> int:
    """Decode 4 big-endian bytes to signed int32 Q5.27 integer."""
    u = (bs[0] << 24) | (bs[1] << 16) | (bs[2] << 8) | bs[3]
    if u & 0x80000000:
        u -= 1 << 32
    return u


def read_stock_dell_table() -> list[int]:
    with open(STOCK_SRC, encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"dell_0b00_bq_params\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        sys.exit(f"gen_bq_tables: dell_0b00_bq_params not found in {STOCK_SRC}")
    vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]{2}", m.group(1))]
    if len(vals) != 402:
        sys.exit(f"gen_bq_tables: expected 402 bytes (134 writes), found {len(vals)}")
    return vals


def triples_to_regmap(triples: list[int]) -> dict[int, int]:
    regs: dict[int, int] = {}
    for i in range(0, len(triples), 3):
        regs[triples[i] | (triples[i + 1] << 8)] = triples[i + 2]
    return regs


def is_allowed_bq_reg(reg: int) -> bool:
    if reg in FORBIDDEN_REGS:
        return False
    return (
        reg == 0xC00B
        or reg == 0xC200
        or (0xC203 <= reg <= 0xC252)
        or (0xC261 <= reg <= 0xC270)
        or (0xC380 <= reg <= 0xC3A3)
    )


def verify_table_registers(name: str, triples: list[int]) -> None:
    if len(triples) != 402 or (len(triples) % 3) != 0:
        sys.exit(f"gen_bq_tables: {name}: invalid length {len(triples)}")
    for i in range(0, len(triples), 3):
        reg = triples[i] | (triples[i + 1] << 8)
        val = triples[i + 2]
        if reg in FORBIDDEN_REGS:
            sys.exit(f"gen_bq_tables: {name}: FORBIDDEN register 0x{reg:04X}")
        if not is_allowed_bq_reg(reg):
            sys.exit(f"gen_bq_tables: {name}: register 0x{reg:04X} outside allowlist")
        if not (0 <= val <= 0xFF):
            sys.exit(f"gen_bq_tables: {name}: byte overflow {val} at 0x{reg:04X}")


def make_ui_meta_bytes(fc_hz: int, bw_hz: int, filt_type: int) -> list[int]:
    """9-byte ALC1316 vendor UI metadata block (Fc16, BW16, reserved16, Gain16, Type8)."""
    return [
        (fc_hz >> 8) & 0xFF, fc_hz & 0xFF,
        (bw_hz >> 8) & 0xFF, bw_hz & 0xFF,
        0x00, 0x00,
        0x00, 0x00,
        filt_type & 0xFF,
    ]


def build_precision_48k_table() -> list[int]:
    """Build complete 134-write (402-byte) ALC1316 table for 48 kHz LR4 2300 Hz crossover."""
    triples: list[int] = []

    def emit(reg: int, val: int) -> None:
        triples.extend([reg & 0xFF, (reg >> 8) & 0xFF, val & 0xFF])

    # 80 coefficient writes: 0xC203..0xC252
    for base in BQ_BASES:
        kind, fc, q = PRECISION_LR4_48K[base]
        coeffs = rbj_biquad(kind, fc, q, FS)
        raw = [b for c in coeffs for b in encode_q527(c)]
        for offset, byte in enumerate(raw):
            emit(base + offset, byte)

    # BQ routing register: 0xC00B = 0x30 (identical to stock Dell)
    emit(0xC00B, 0x30)

    # 36 UI metadata bytes in exact stock register order:
    # SPOL BQ1 (0xC380..0xC388), SPOL BQ2 (0xC392..0xC39A),
    # SPOR BQ1 (0xC389..0xC391), SPOR BQ2 (0xC39B..0xC3A3)
    fc_int = int(round(FC_LR4_HZ))
    bw_int = int(round(FC_LR4_HZ / Q_BW2))
    meta_specs = [
        (0xC380, make_ui_meta_bytes(fc_int, bw_int, 2)),
        (0xC392, make_ui_meta_bytes(fc_int, bw_int, 2)),
        (0xC389, make_ui_meta_bytes(fc_int, bw_int, 1)),
        (0xC39B, make_ui_meta_bytes(fc_int, bw_int, 1)),
    ]
    for base, payload in meta_specs:
        for offset, byte in enumerate(payload):
            emit(base + offset, byte)

    # 16 pre/post volume bytes: 4 x Q5.27 +1.0 (0x08000000 = 0.000 dB, matched +1.0 polarity)
    for vol_base in (0xC261, 0xC265, 0xC269, 0xC26D):
        for offset, byte in enumerate((0x08, 0x00, 0x00, 0x00)):
            emit(vol_base + offset, byte)

    # Parameter update pulse: 0xC200 = 0xC0
    emit(0xC200, 0xC0)

    assert len(triples) == 402
    return triples


def bq_complex(coefs: list[float], f: float, fs: float = FS) -> complex:
    b0, b1, b2, a1, a2 = coefs
    w = 2.0 * math.pi * f / fs
    z1 = complex(math.cos(-w), math.sin(-w))
    z2 = z1 * z1
    return (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)


def bq_mag_db(coefs: list[float], f: float, fs: float = FS) -> float:
    h = bq_complex(coefs, f, fs)
    return 20.0 * math.log10(max(abs(h), 1e-18))


def wrap_phase_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def pole_radius(coefs: list[float]) -> float:
    _, _, _, a1, a2 = coefs
    disc = complex(a1 * a1 - 4.0 * a2) ** 0.5
    return max(abs((-a1 + disc) / 2.0), abs((-a1 - disc) / 2.0))


def log_freq_grid(f_lo: float = 1.0, f_hi: float = 23990.0, pts_per_dec: int = 6000) -> list[float]:
    n = int(pts_per_dec * math.log10(f_hi / f_lo))
    return [10.0 ** (math.log10(f_lo) + i * math.log10(f_hi / f_lo) / n) for i in range(n + 1)]


def extract_profile_coeffs(regs: dict[int, int]) -> list[list[float]]:
    out = []
    for base in BQ_BASES:
        raw = [regs[base + k] for k in range(20)]
        out.append([decode_q527(raw[4 * k : 4 * k + 4]) for k in range(5)])
    return out


def extract_profile_q527_ints(regs: dict[int, int]) -> list[list[int]]:
    out = []
    for base in BQ_BASES:
        raw = [regs[base + k] for k in range(20)]
        out.append([decode_q527_int(raw[4 * k : 4 * k + 4]) for k in range(5)])
    return out


def verify_and_build():
    stock = read_stock_dell_table()
    prec = build_precision_48k_table()

    verify_table_registers("stock_dell", stock)
    verify_table_registers("precision_48k", prec)

    sregs = triples_to_regmap(stock)
    pregs = triples_to_regmap(prec)

    # Bit-exact silicon encoding proof: RBJ @ 44.1 kHz must reproduce Dell's bytes with 0 LSB diff.
    for base in BQ_BASES:
        kind, fc, q = STOCK_DESIGN_44K1[base]
        expected = [b for c in rbj_biquad(kind, fc, q, 44100.0) for b in encode_q527(c)]
        actual = [sregs[base + k] for k in range(20)]
        if expected != actual:
            sys.exit(f"gen_bq_tables: Q5.27 model mismatch against Dell 0AFF bytes at 0x{base:04X}")

    # Verify unity +1.0 pre/post volume words on both tables.
    for label, regs in (("stock_dell", sregs), ("precision_48k", pregs)):
        for vol_base in (0xC261, 0xC265, 0xC269, 0xC26D):
            w = decode_q527([regs[vol_base + k] for k in range(4)])
            if abs(w - 1.0) > 1e-12:
                sys.exit(f"gen_bq_tables: {label} volume word 0x{vol_base:04X} = {w} != 1.0")

    fgrid = log_freq_grid(1.0, 23990.0, 6000)
    audio_grid = [f for f in fgrid if 20.0 <= f <= 20000.0]
    if FC_LR4_HZ not in audio_grid:
        audio_grid = sorted(audio_grid + [FC_LR4_HZ])

    report: list[str] = [
        "Q5.27 encoding verified bit-exact (0 LSB diff vs Dell 0AFF 44.1 kHz stock bytes)",
        "Register safety verified: 0 forbidden regs, 134/134 allowlisted on both profiles",
        "Pre/post volume words 0xC261..0xC270 = +1.000000 (0x08000000, 0.000 dB) on both profiles",
    ]

    for pname, regs, limit_db in (
        ("stock_dell", sregs, LIMIT_STOCK_DB),
        ("precision_48k", pregs, LIMIT_PRECISION_DB),
    ):
        bqs = extract_profile_coeffs(regs)
        for ch_name, idx0, idx1 in (("SPOL", 0, 1), ("SPOR", 2, 3)):
            r0, r1 = pole_radius(bqs[idx0]), pole_radius(bqs[idx1])
            rmax = max(r0, r1)
            if rmax >= 1.0:
                sys.exit(f"gen_bq_tables: {pname} {ch_name} UNSTABLE pole radius {rmax}")
            peak_all, f_peak = -1e9, 0.0
            for f in fgrid:
                g = bq_mag_db(bqs[idx0], f) + bq_mag_db(bqs[idx1], f)
                if g > peak_all:
                    peak_all, f_peak = g, f
            peak_audio = max(bq_mag_db(bqs[idx0], f) + bq_mag_db(bqs[idx1], f) for f in audio_grid)
            if peak_all > limit_db:
                sys.exit(
                    f"gen_bq_tables: {pname} {ch_name} peak {peak_all:+.5f} dB exceeds limit {limit_db:+.3f} dB"
                )
            sample_pts = " ".join(
                f"{int(f)}Hz:{bq_mag_db(bqs[idx0], f) + bq_mag_db(bqs[idx1], f):+.2f}dB"
                for f in (20, 100, 500, 1000, 2300, 5000, 10000, 20000)
            )
            report.append(
                f"{pname:13s} {ch_name}: peak_full={peak_all:+.6f} dB @ {f_peak:7.1f} Hz, "
                f"peak_20_20k={peak_audio:+.6f} dB, max_pole_r={rmax:.6f} (limit <= +{limit_db:.2f} dB)"
            )
            report.append(f"  {pname:13s} {ch_name} grid: {sample_pts}")

    # Exhaustive coherent complex sum & phase-lock verification for Profile 1 (LR4 @ 2300 Hz)
    pbqs = extract_profile_coeffs(pregs)
    pq_ints = extract_profile_q527_ints(pregs)
    coh_db_list: list[float] = []
    phase_diff_list: list[float] = []
    ap2_err_list: list[float] = []
    # Exact 2nd-order All-Pass reference H_AP2(z) = (a2 + a1*z^-1 + z^-2) / (1 + a1*z^-1 + a2*z^-2)
    a1_q, a2_q = pbqs[0][3], pbqs[0][4]
    ap2_coefs = [a2_q, a1_q, 1.0, a1_q, a2_q]

    for f in audio_grid:
        h_lp = bq_complex(pbqs[0], f) * bq_complex(pbqs[1], f)
        h_hp = bq_complex(pbqs[2], f) * bq_complex(pbqs[3], f)
        h_sum = h_lp + h_hp
        h_ap2 = bq_complex(ap2_coefs, f)
        coh_db = 20.0 * math.log10(abs(h_sum))
        coh_db_list.append(coh_db)
        ap2_err_list.append(abs(h_sum - h_ap2))
        if abs(h_lp) > 1e-7 and abs(h_hp) > 1e-7:
            dphi = abs(wrap_phase_deg(math.degrees(cmath.phase(h_lp) - cmath.phase(h_hp))))
            phase_diff_list.append(dphi)

    max_coh_abs_db = max(abs(x) for x in coh_db_list)
    max_phase_diff_deg = max(phase_diff_list) if phase_diff_list else 0.0
    max_ap2_err = max(ap2_err_list)
    lp_fc_db = bq_mag_db(pbqs[0], FC_LR4_HZ) + bq_mag_db(pbqs[1], FC_LR4_HZ)
    hp_fc_db = bq_mag_db(pbqs[2], FC_LR4_HZ) + bq_mag_db(pbqs[3], FC_LR4_HZ)

    if max_coh_abs_db > LR4_COHERENT_SUM_TOL_DB:
        sys.exit(
            f"gen_bq_tables: LR4 coherent sum error {max_coh_abs_db:.8f} dB > {LR4_COHERENT_SUM_TOL_DB} dB"
        )
    if max_phase_diff_deg > LR4_PHASE_DIFF_TOL_DEG:
        sys.exit(
            f"gen_bq_tables: LR4 phase mismatch {max_phase_diff_deg:.8f} deg > {LR4_PHASE_DIFF_TOL_DEG} deg"
        )

    report.append(
        f"precision_48k LR4 Fc={FC_LR4_HZ:.1f}Hz: SPOL={lp_fc_db:+.6f} dB, SPOR={hp_fc_db:+.6f} dB"
    )
    report.append(
        f"precision_48k LR4 coherent-sum |H_SPOL+H_SPOR| (20Hz..20kHz): "
        f"min={min(coh_db_list):+.8f} dB, max={max(coh_db_list):+.8f} dB (<= +/-{LR4_COHERENT_SUM_TOL_DB:.5f} dB)"
    )
    report.append(
        f"precision_48k LR4 phase-diff |arg(SPOL)-arg(SPOR)|: max={max_phase_diff_deg:.8f} deg, "
        f"max |H_sum - H_AP2| = {max_ap2_err:.3e}"
    )

    # Build detailed human- and machine-readable verification proof for bq_tables_verification.txt
    proof_lines: list[str] = [
        "=== Dell XPS 17 9720 (0AFF) ALC1316 Q5.27 Biquad Crossover Verification Proof ===",
        f"Sample rate (fs):           {FS:.1f} Hz (12.288 MHz SoundWire PLL, 0xD103 = 0x9B)",
        f"Profile 0 ('Stock Dell'):   Exact Linux 7.2.15 dell_0b00_bq_params (134 writes / 402 bytes)",
        f"Profile 1 ('Precision 48kHz LR4'): True 48 kHz 24 dB/oct Linkwitz-Riley @ Fc = {FC_LR4_HZ:.1f} Hz",
        "",
        "1. Exact Q5.27 Signed Fixed-Point Coefficients (scale = 2^27 = 134,217,728):",
        f"   SPOL BQ1 & BQ2 (Woofer BW2 LPF @ {FC_LR4_HZ:.1f} Hz, Q = 1/sqrt(2) = {Q_BW2:.10f}):",
        "     hex [b0, b1, b2, a1, a2] = ["
        + ", ".join(f"0x{c & 0xFFFFFFFF:08x}" for c in pq_ints[0])
        + "]",
        "     int [b0, b1, b2, a1, a2] = [" + ", ".join(str(c) for c in pq_ints[0]) + "]",
        "     f64 [b0, b1, b2, a1, a2] = [" + ", ".join(f"{c:+.12f}" for c in pbqs[0]) + "]",
        f"   SPOR BQ1 & BQ2 (Tweeter BW2 HPF @ {FC_LR4_HZ:.1f} Hz, Q = 1/sqrt(2) = {Q_BW2:.10f}):",
        "     hex [b0, b1, b2, a1, a2] = ["
        + ", ".join(f"0x{c & 0xFFFFFFFF:08x}" for c in pq_ints[2])
        + "]",
        "     int [b0, b1, b2, a1, a2] = [" + ", ".join(str(c) for c in pq_ints[2]) + "]",
        "     f64 [b0, b1, b2, a1, a2] = [" + ", ".join(f"{c:+.12f}" for c in pbqs[2]) + "]",
        "   Pre/Post Volume (0xC261..0xC270): 0x08000000 (+1.000000, 0.000 dB) on Pre-L, Pre-R, Post-L, Post-R",
        "",
        "2. Exact All-Pass Coherent Sum Identity (for FIR excess-phase linearization in acoustics-research):",
        "   H_LP4(z) + H_HP4(z) === H_AP2(z) = (a2 + a1*z^-1 + z^-2) / (1 + a1*z^-1 + a2*z^-2)",
        f"   where a1 = {pbqs[0][3]:+.12f} (Q5.27: {pq_ints[0][3]}), a2 = {pbqs[0][4]:+.12f} (Q5.27: {pq_ints[0][4]})",
        f"   Max |H_LP4(e^jw) + H_HP4(e^jw) - H_AP2(e^jw)| across 20 Hz..20 kHz = {max_ap2_err:.4e}",
        "",
        "3. Frequency-by-Frequency Coherent Electrical Sum & Phase Table (Profile 1: Precision 48kHz LR4):",
        "   Freq (Hz) |   SPOL (dB) |   SPOR (dB) |  SPOL Phase |  SPOR Phase |  dPhase (deg) | Coherent |L+R| (dB) | AP2 Phase (deg)",
        "   ----------+-------------+-------------+-------------+-------------+---------------+---------------------+----------------",
    ]

    table_freqs = (
        20.0, 50.0, 80.0, 100.0, 200.0, 500.0, 838.4, 1000.0,
        1500.0, 2000.0, 2300.0, 2500.0, 3000.0, 5000.0, 6164.0, 10000.0, 15000.0, 20000.0,
    )
    for f in table_freqs:
        h_lp = bq_complex(pbqs[0], f) * bq_complex(pbqs[1], f)
        h_hp = bq_complex(pbqs[2], f) * bq_complex(pbqs[3], f)
        h_sum = h_lp + h_hp
        lp_db = 20.0 * math.log10(max(abs(h_lp), 1e-18))
        hp_db = 20.0 * math.log10(max(abs(h_hp), 1e-18))
        ph_l = math.degrees(cmath.phase(h_lp))
        ph_r = math.degrees(cmath.phase(h_hp))
        dph = wrap_phase_deg(ph_l - ph_r) if (abs(h_lp) > 1e-7 and abs(h_hp) > 1e-7) else 0.0
        sum_db = 20.0 * math.log10(abs(h_sum))
        ph_sum = math.degrees(cmath.phase(h_sum))
        proof_lines.append(
            f"   {f:9.1f} | {lp_db:+11.4f} | {hp_db:+11.4f} | {ph_l:+10.4f}° | {ph_r:+10.4f}° | "
            f"{dph:+12.7f}° | {sum_db:+19.8f} | {ph_sum:+13.4f}°"
        )

    proof_lines.extend(["", "4. Summary Assertions:"])
    for r in report:
        proof_lines.append("   - " + r)
    proof_lines.append("")

    return stock, prec, report, "\n".join(proof_lines)


def render_header(stock: list[int], prec: list[int], report: list[str]) -> str:
    lines: list[str] = [
        "/* SPDX-License-Identifier: GPL-2.0-only */",
        "/*",
        " * rt1316-xps17-bq-tables.h -- Verified ALC1316 134-write BQ tables for Dell XPS 17 9720 (0AFF).",
        " * Generated by gen_bq_tables.py; do not edit by hand.",
        " *",
        " * Mathematical verification summary (fs = 48 kHz):",
    ]
    for r in report:
        lines.append(" *   " + r)
    lines.extend([
        " */",
        "#ifndef __RT1316_XPS17_BQ_TABLES_H__",
        "#define __RT1316_XPS17_BQ_TABLES_H__",
        "",
        "#define RT1316_XPS17_BQ_TABLE_WRITES  134U",
        "#define RT1316_XPS17_BQ_TABLE_BYTES   402U",
        "#define RT1316_XPS17_LR4_FC_HZ        2300U",
        "",
        "/* Profile 0: Exact Dell 0AFF/0B00 stock 134-write (402-byte) BQ table */",
        "static const unsigned char rt1316_xps17_bq_stock_dell[RT1316_XPS17_BQ_TABLE_BYTES] = {",
    ])
    for i in range(0, len(stock), 3):
        lines.append(f"\t0x{stock[i]:02x}, 0x{stock[i + 1]:02x}, 0x{stock[i + 2]:02x},")
    lines.extend([
        "};",
        "",
        "/* Profile 1: True 48 kHz LR4 (24 dB/oct) 2300 Hz crossover (134 writes / 402 bytes) */",
        "static const unsigned char rt1316_xps17_bq_precision_48k[RT1316_XPS17_BQ_TABLE_BYTES] = {",
    ])
    for i in range(0, len(prec), 3):
        lines.append(f"\t0x{prec[i]:02x}, 0x{prec[i + 1]:02x}, 0x{prec[i + 2]:02x},")
    lines.extend([
        "};",
        "",
        "#endif /* __RT1316_XPS17_BQ_TABLES_H__ */",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("write", "check"):
        sys.exit(__doc__)
    stock, prec, report, proof_txt = verify_and_build()
    header = render_header(stock, prec, report)
    if sys.argv[1] == "write":
        with open(OUT_HEADER, "w", encoding="utf-8") as f:
            f.write(header)
        with open(OUT_VERIFY, "w", encoding="utf-8") as f:
            f.write(proof_txt)
        print(f"gen_bq_tables: wrote {OUT_HEADER} and {OUT_VERIFY}")
    else:
        try:
            with open(OUT_HEADER, encoding="utf-8") as f:
                cur = f.read()
        except OSError:
            cur = ""
        if cur != header:
            sys.exit(f"gen_bq_tables: {OUT_HEADER} out of date; run 'write'")
        print(f"gen_bq_tables: {OUT_HEADER} verified up-to-date")
    for r in report:
        print("  " + r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
