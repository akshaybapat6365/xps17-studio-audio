/* SPDX-License-Identifier: GPL-2.0-only */
/*
 * rt1316-xps17-policy.h -- Pure-C safety policy, register allow/forbid guards,
 * IV-sense slot mapping, hardened P4 250ms deadman guard state machine, and
 * ALC1316 LR4 biquad profile helpers for Dell XPS 17 9720 (DMI SKU "0AFF").
 *
 * Dual kernel/userspace header:
 *   - Under __KERNEL__: uses <linux/types.h>, <linux/limits.h>, zero FP math.
 *   - In userspace tests (!defined(__KERNEL__)): uses <stdint.h>, <stdbool.h>,
 *     <math.h> and exposes exact Q5.27 biquad complex/magnitude/pole evaluators
 *     so the exact compiled kernel policy can be exhaustively verified offline.
 */
#ifndef __RT1316_XPS17_POLICY_H__
#define __RT1316_XPS17_POLICY_H__

#ifdef __KERNEL__
#include <linux/limits.h>
#include <linux/stddef.h>
#include <linux/types.h>
#ifndef RT1316_XPS17_U64_MAX
#define RT1316_XPS17_U64_MAX	U64_MAX
#endif
#else
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifndef RT1316_XPS17_U64_MAX
#define RT1316_XPS17_U64_MAX	UINT64_MAX
#endif
#endif

#include "rt1316-xps17-bq-tables.h"

/* Platform identity and deadman guard constants */
#define RT1316_XPS17_DMI_SKU		"0AFF"
#define RT1316_XPS17_GUARD_MAGIC	0xdec1be15U
#define RT1316_XPS17_GUARD_TIMEOUT_MS	250U

/* ALC1316 biquad crossover control and coefficient registers */
#define RT1316_REG_BQ_ROUTING		0xC00BU
#define RT1316_BQ_ROUTING_VAL		0x30U
#define RT1316_REG_BQ_CTRL_UPDATE	0xC200U
#define RT1316_BQ_UPDATE_PULSE		0xC0U
#define RT1316_REG_BQ_CTRL_ENABLE	0xC202U
#define RT1316_BQ_ENABLE_BOTH		0xC0U
#define RT1316_BQ_DISABLE_ALL		0x00U
#define RT1316_REG_BQ_COEFF_FIRST	0xC203U
#define RT1316_REG_BQ_COEFF_LAST	0xC252U
#define RT1316_REG_BQ_VOL_FIRST		0xC261U
#define RT1316_REG_BQ_VOL_LAST		0xC270U
#define RT1316_REG_BQ_META_FIRST	0xC380U
#define RT1316_REG_BQ_META_LAST		0xC3A3U

/* IV-sense SoundWire slot tag registers */
#define RT1316_REG_IV_SLOT_CH0		0x3004U
#define RT1316_REG_IV_SLOT_CH1		0x3005U
#define RT1316_IV_SLOT_AMP1_CH0		0xA0U
#define RT1316_IV_SLOT_AMP1_CH1		0xB1U
#define RT1316_IV_SLOT_AMP2_CH0		0xE4U
#define RT1316_IV_SLOT_AMP2_CH1		0xF5U

/* Class-D HV stage gain and digital gain registers (P4 deadman-gated) */
#define RT1316_REG_HV_GAIN		0xC60FU
#define RT1316_REG_DIG_GAIN_L		0xD002U
#define RT1316_REG_DIG_GAIN_R		0xD004U

/* Safe stock values (default, power-on, stream-close, watchdog-expiry) */
#define RT1316_HV_GAIN_STOCK		0x01U	/* +6.60 dB analog HV stage */
#define RT1316_DIG_GAIN_STOCK		0xBFU	/* -6.0000 dB Linux stock digital trim */

/* Loudness-matched HV headroom mode (only while hardened 250ms P4 guard holds) */
#define RT1316_HV_GAIN_UNLOCKED		0x05U	/* +9.00 dB analog HV stage (+2.40 dB) */
#define RT1316_DIG_GAIN_UNLOCKED	0xA5U	/* -8.4375 dB (-2.4375 dB vs 0xBF -> 0.00 dB parity) */

/*
 * Forbidden ALC1316 hardware protection, reset, sine-gen, and status registers.
 * NEVER writable through any P1/P3/P4 extension path.
 */
static inline bool rt1316_xps17_reg_is_forbidden(unsigned int reg)
{
	switch (reg) {
	case 0xC000U:	/* SW reset */
	case 0xC050U:	/* DC detect protection */
	case 0xC082U:	/* Internal sine-wave generator */
	case 0xC093U:	/* Silence detect / volatile status */
	case 0xC09CU:	/* Software PDB / K_R0 calibration */
	case 0xC09DU:	/* Volatile protection/status */
	case 0xC0A3U:	/* Volatile protection/status */
	case 0xC102U:	/* HV output mute / protection */
	case 0xC60EU:	/* HV_POW_SPK_PRO speaker protection */
		return true;
	default:
		return false;
	}
}

/*
 * Strict allowlist of registers writable by the Dell XPS 17 P1/P3/P4
 * extensions. Strictly disjoint from rt1316_xps17_reg_is_forbidden() by
 * construction.
 */
static inline bool rt1316_xps17_reg_is_allowed_write(unsigned int reg)
{
	if (rt1316_xps17_reg_is_forbidden(reg))
		return false;

	if (reg == RT1316_REG_BQ_ROUTING ||
	    reg == RT1316_REG_BQ_CTRL_UPDATE ||
	    reg == RT1316_REG_BQ_CTRL_ENABLE ||
	    reg == RT1316_REG_IV_SLOT_CH0 ||
	    reg == RT1316_REG_IV_SLOT_CH1 ||
	    reg == RT1316_REG_HV_GAIN ||
	    reg == RT1316_REG_DIG_GAIN_L ||
	    reg == RT1316_REG_DIG_GAIN_R)
		return true;

	if (reg >= RT1316_REG_BQ_COEFF_FIRST && reg <= RT1316_REG_BQ_COEFF_LAST)
		return true;

	if (reg >= RT1316_REG_BQ_VOL_FIRST && reg <= RT1316_REG_BQ_VOL_LAST)
		return true;

	if (reg >= RT1316_REG_BQ_META_FIRST && reg <= RT1316_REG_BQ_META_LAST)
		return true;

	return false;
}

/*
 * Value-level safety check for extension register writes.
 * Ensures even an allowlisted control/gain register can only receive verified
 * safe byte values.
 */
static inline bool rt1316_xps17_write_val_is_safe(unsigned int reg,
						  unsigned int val)
{
	if (!rt1316_xps17_reg_is_allowed_write(reg) || val > 0xFFU)
		return false;

	switch (reg) {
	case RT1316_REG_BQ_ROUTING:
		return val == RT1316_BQ_ROUTING_VAL;
	case RT1316_REG_BQ_CTRL_UPDATE:
		return val == RT1316_BQ_UPDATE_PULSE;
	case RT1316_REG_BQ_CTRL_ENABLE:
		return val == RT1316_BQ_DISABLE_ALL ||
		       val == RT1316_BQ_ENABLE_BOTH;
	case RT1316_REG_IV_SLOT_CH0:
		return val == RT1316_IV_SLOT_AMP1_CH0 ||
		       val == RT1316_IV_SLOT_AMP2_CH0;
	case RT1316_REG_IV_SLOT_CH1:
		return val == RT1316_IV_SLOT_AMP1_CH1 ||
		       val == RT1316_IV_SLOT_AMP2_CH1;
	case RT1316_REG_HV_GAIN:
		return val == RT1316_HV_GAIN_STOCK ||
		       val == RT1316_HV_GAIN_UNLOCKED;
	case RT1316_REG_DIG_GAIN_L:
	case RT1316_REG_DIG_GAIN_R:
		return val == RT1316_DIG_GAIN_STOCK ||
		       val == RT1316_DIG_GAIN_UNLOCKED;
	default:
		/* BQ coefficient, volume, and UI metadata ranges (verified tables) */
		return true;
	}
}

/*
 * IV-sense slot tag de-collision mapping for Dell XPS 17 dual-amp topology:
 *   - Amp 1 (SoundWire Link 1, Left pair):  0x3004 = 0xA0, 0x3005 = 0xB1
 *   - Amp 2 (SoundWire Link 2, Right pair): 0x3004 = 0xE4, 0x3005 = 0xF5
 */
static inline void rt1316_xps17_iv_slot_tags(unsigned int link_id,
					     uint8_t *reg_3004,
					     uint8_t *reg_3005)
{
	uint8_t ch0, ch1;

	if (link_id == 2U) {
		ch0 = RT1316_IV_SLOT_AMP2_CH0;
		ch1 = RT1316_IV_SLOT_AMP2_CH1;
	} else {
		ch0 = RT1316_IV_SLOT_AMP1_CH0;
		ch1 = RT1316_IV_SLOT_AMP1_CH1;
	}

	if (reg_3004)
		*reg_3004 = ch0;
	if (reg_3005)
		*reg_3005 = ch1;
}

/*
 * Hardened Asahi macaudio.c-style 250ms deadman guard state machine.
 *
 * Invariants (7.2.15.3 hardened P4):
 *   1. Starts locked (unlocked == false, dp2_capture_active == false,
 *      xover_reg == 0x00).
 *   2. Unlock is permitted ONLY when ALL hold simultaneously:
 *        - magic == RT1316_XPS17_GUARD_MAGIC (0xdec1be15)
 *        - dp2_capture_active == true (SoundWire DP2 V/I feedback active,
 *          NOT DP1 playback which stays open 24/7 under no-suspend!)
 *        - xover_reg == RT1316_BQ_ENABLE_BOTH (0xC202 == 0xC0 verified!)
 *        - suspended == false
 *   3. Any wrong magic, DP2 capture close, crossover disable (xover_reg != 0xC0),
 *      suspend, clock rollback, or elapsed time >= RT1316_XPS17_GUARD_TIMEOUT_MS
 *      (250 ms) immediately forces locked state and bumps generation.
 *   4. Resuming from suspend, opening DP2 capture, or enabling 0xC202 NEVER
 *      auto-unlocks without a fresh valid heartbeat kick.
 */
struct rt1316_xps17_guard_state {
	bool unlocked;
	uint32_t generation;
	uint64_t last_kick_ms;
	uint64_t expire_ms;
	bool dp2_capture_active;
	uint8_t xover_reg;
	bool suspended;
};

static inline void rt1316_xps17_guard_init(struct rt1316_xps17_guard_state *st)
{
	if (!st)
		return;
	st->unlocked = false;
	st->generation = 0U;
	st->last_kick_ms = 0ULL;
	st->expire_ms = 0ULL;
	st->dp2_capture_active = false;
	st->xover_reg = RT1316_BQ_DISABLE_ALL;
	st->suspended = false;
}

static inline bool
rt1316_xps17_guard_prereqs_ok(const struct rt1316_xps17_guard_state *st)
{
	return st && !st->suspended && st->dp2_capture_active &&
	       (st->xover_reg == RT1316_BQ_ENABLE_BOTH);
}

/* Returns true if the guard transitioned from unlocked -> locked. */
static inline bool rt1316_xps17_guard_force_lock(struct rt1316_xps17_guard_state *st)
{
	bool was_unlocked;

	if (!st)
		return false;
	was_unlocked = st->unlocked;
	st->unlocked = false;
	st->expire_ms = 0ULL;
	if (was_unlocked)
		st->generation++;
	return was_unlocked;
}

/*
 * Process a heartbeat write.
 *   - magic == RT1316_XPS17_GUARD_MAGIC while dp2_capture_active &&
 *     xover_reg == 0xC0 && !suspended:
 *     unlocks (or extends) deadline to now_ms + 250ms and returns true.
 *   - any other magic, or if any prerequisite fails:
 *     immediately force-locks and returns false.
 */
static inline bool rt1316_xps17_guard_kick(struct rt1316_xps17_guard_state *st,
					   uint32_t magic, uint64_t now_ms)
{
	if (!st)
		return false;

	if (magic != RT1316_XPS17_GUARD_MAGIC ||
	    !rt1316_xps17_guard_prereqs_ok(st)) {
		rt1316_xps17_guard_force_lock(st);
		return false;
	}

	if (!st->unlocked) {
		st->unlocked = true;
		st->generation++;
	}
	st->last_kick_ms = now_ms;
	if (now_ms > RT1316_XPS17_U64_MAX - RT1316_XPS17_GUARD_TIMEOUT_MS)
		st->expire_ms = RT1316_XPS17_U64_MAX;
	else
		st->expire_ms = now_ms + RT1316_XPS17_GUARD_TIMEOUT_MS;

	return true;
}

/*
 * Check deadman watchdog expiry at now_ms.
 * Returns true if the guard just expired (unlocked -> locked), signaling the
 * caller to revert hardware gain registers to stock.
 */
static inline bool rt1316_xps17_guard_tick(struct rt1316_xps17_guard_state *st,
					   uint64_t now_ms)
{
	if (!st || !st->unlocked)
		return false;

	if (!rt1316_xps17_guard_prereqs_ok(st) ||
	    now_ms >= st->expire_ms || now_ms < st->last_kick_ms)
		return rt1316_xps17_guard_force_lock(st);

	return false;
}

/*
 * Update PM suspend flag. Entering suspend immediately force-locks.
 * Leaving suspend keeps the guard locked until a fresh valid kick arrives.
 * Returns true if the guard transitioned unlocked -> locked.
 */
static inline bool
rt1316_xps17_guard_set_suspended(struct rt1316_xps17_guard_state *st,
				 bool suspended)
{
	if (!st)
		return false;
	st->suspended = suspended;
	if (suspended)
		return rt1316_xps17_guard_force_lock(st);
	return false;
}

/*
 * Update SoundWire DP2 I/V feedback capture active flag.
 * Closing DP2 capture immediately force-locks; opening keeps guard locked until
 * a fresh valid kick arrives.
 */
static inline bool
rt1316_xps17_guard_set_dp2_capture_active(struct rt1316_xps17_guard_state *st,
					  bool active)
{
	if (!st)
		return false;
	st->dp2_capture_active = active;
	if (!active)
		return rt1316_xps17_guard_force_lock(st);
	return false;
}

/*
 * Update hardware biquad crossover enable register byte (0xC202).
 * Any value != 0xC0 immediately force-locks so HV gain can never run with
 * tweeter hardware crossover disabled.
 */
static inline bool
rt1316_xps17_guard_set_xover_reg(struct rt1316_xps17_guard_state *st,
				 uint8_t xover_reg)
{
	if (!st)
		return false;
	st->xover_reg = xover_reg;
	if (xover_reg != RT1316_BQ_ENABLE_BOTH)
		return rt1316_xps17_guard_force_lock(st);
	return false;
}

/*
 * Resolve hardware target values for 0xC60F, 0xD002, and 0xD004 from guard
 * state, re-checking all safety invariants defensively.
 */
static inline void
rt1316_xps17_guard_target_regs(const struct rt1316_xps17_guard_state *st,
			       uint8_t *c60f, uint8_t *d002, uint8_t *d004)
{
	bool allow_unlock = st && st->unlocked &&
			    rt1316_xps17_guard_prereqs_ok(st);

	if (c60f)
		*c60f = allow_unlock ? RT1316_HV_GAIN_UNLOCKED :
				       RT1316_HV_GAIN_STOCK;
	if (d002)
		*d002 = allow_unlock ? RT1316_DIG_GAIN_UNLOCKED :
				       RT1316_DIG_GAIN_STOCK;
	if (d004)
		*d004 = allow_unlock ? RT1316_DIG_GAIN_UNLOCKED :
				       RT1316_DIG_GAIN_STOCK;
}

/* Selectable ALC1316 hardware biquad crossover profiles */
enum rt1316_xps17_bq_profile {
	RT1316_BQ_PROFILE_STOCK_DELL = 0,
	RT1316_BQ_PROFILE_PRECISION_48K = 1,
	RT1316_BQ_PROFILE_COUNT
};

static inline const unsigned char *
rt1316_xps17_bq_profile_table(enum rt1316_xps17_bq_profile profile,
			      unsigned int *len)
{
	const unsigned char *tbl;

	switch (profile) {
	case RT1316_BQ_PROFILE_STOCK_DELL:
		tbl = rt1316_xps17_bq_stock_dell;
		break;
	case RT1316_BQ_PROFILE_PRECISION_48K:
		tbl = rt1316_xps17_bq_precision_48k;
		break;
	default:
		if (len)
			*len = 0U;
		return NULL;
	}

	if (len)
		*len = RT1316_XPS17_BQ_TABLE_BYTES;
	return tbl;
}

/*
 * Extract the 5 signed Q5.27 coefficients [b0, b1, b2, a1, a2] for biquad
 * bq_idx (0=SPOL BQ1, 1=SPOL BQ2, 2=SPOR BQ1, 3=SPOR BQ2) from a profile table.
 */
static inline bool
rt1316_xps17_bq_extract_q527(enum rt1316_xps17_bq_profile profile,
			     unsigned int bq_idx, int32_t coeffs_q527[5])
{
	unsigned int len = 0U, base, i, k;
	const unsigned char *tbl;
	uint8_t raw[20];
	bool seen[20];

	if (!coeffs_q527 || bq_idx >= 4U)
		return false;

	tbl = rt1316_xps17_bq_profile_table(profile, &len);
	if (!tbl || len != RT1316_XPS17_BQ_TABLE_BYTES)
		return false;

	for (k = 0U; k < 20U; k++) {
		raw[k] = 0U;
		seen[k] = false;
	}

	base = RT1316_REG_BQ_COEFF_FIRST + bq_idx * 20U;
	for (i = 0U; i + 2U < len; i += 3U) {
		unsigned int reg = (unsigned int)tbl[i] |
				   ((unsigned int)tbl[i + 1U] << 8);

		if (reg >= base && reg < base + 20U) {
			raw[reg - base] = tbl[i + 2U];
			seen[reg - base] = true;
		}
	}

	for (k = 0U; k < 20U; k++) {
		if (!seen[k])
			return false;
	}

	for (k = 0U; k < 5U; k++) {
		uint32_t u = ((uint32_t)raw[k * 4U] << 24) |
			     ((uint32_t)raw[k * 4U + 1U] << 16) |
			     ((uint32_t)raw[k * 4U + 2U] << 8) |
			     (uint32_t)raw[k * 4U + 3U];
		coeffs_q527[k] = (int32_t)u;
	}

	return true;
}

#ifndef __KERNEL__
/*
 * Userspace-only exact floating-point biquad evaluators (kernel code must
 * never perform FP arithmetic). Enables offline verification of stability,
 * <= +2.0 dB gain bounds, and exact LR4 coherent complex summation directly
 * from the compiled driver tables.
 */
#ifndef RT1316_XPS17_PI
#define RT1316_XPS17_PI 3.14159265358979323846
#endif

static inline double rt1316_xps17_bq_q527_to_double(int32_t v)
{
	return (double)v / 134217728.0;
}

static inline double rt1316_xps17_bq_pole_radius(const int32_t coeffs_q527[5])
{
	double a1 = rt1316_xps17_bq_q527_to_double(coeffs_q527[3]);
	double a2 = rt1316_xps17_bq_q527_to_double(coeffs_q527[4]);
	double disc = a1 * a1 - 4.0 * a2;

	if (disc < 0.0)
		return a2 >= 0.0 ? sqrt(a2) : 1e9;
	return fmax(fabs((-a1 + sqrt(disc)) * 0.5),
		    fabs((-a1 - sqrt(disc)) * 0.5));
}

static inline void rt1316_xps17_bq_eval_complex(const int32_t coeffs_q527[5],
						double freq_hz, double fs_hz,
						double *out_re, double *out_im)
{
	double b0 = rt1316_xps17_bq_q527_to_double(coeffs_q527[0]);
	double b1 = rt1316_xps17_bq_q527_to_double(coeffs_q527[1]);
	double b2 = rt1316_xps17_bq_q527_to_double(coeffs_q527[2]);
	double a1 = rt1316_xps17_bq_q527_to_double(coeffs_q527[3]);
	double a2 = rt1316_xps17_bq_q527_to_double(coeffs_q527[4]);
	double w = 2.0 * RT1316_XPS17_PI * freq_hz / fs_hz;
	double c1 = cos(w), s1 = -sin(w);
	double c2 = cos(2.0 * w), s2 = -sin(2.0 * w);
	double nr = b0 + b1 * c1 + b2 * c2;
	double ni = b1 * s1 + b2 * s2;
	double dr = 1.0 + a1 * c1 + a2 * c2;
	double di = a1 * s1 + a2 * s2;
	double den = dr * dr + di * di;

	if (den <= 0.0) {
		if (out_re)
			*out_re = 1e9;
		if (out_im)
			*out_im = 0.0;
		return;
	}
	if (out_re)
		*out_re = (nr * dr + ni * di) / den;
	if (out_im)
		*out_im = (ni * dr - nr * di) / den;
}

static inline double rt1316_xps17_bq_eval_mag_db(const int32_t coeffs_q527[5],
						 double freq_hz, double fs_hz)
{
	double re = 0.0, im = 0.0, mag2;

	rt1316_xps17_bq_eval_complex(coeffs_q527, freq_hz, fs_hz, &re, &im);
	if (re >= 1e8)
		return 1e9;
	mag2 = re * re + im * im;
	if (mag2 <= 1e-36)
		return -360.0;
	return 10.0 * log10(mag2);
}

static inline bool
rt1316_xps17_bq_channel_complex(enum rt1316_xps17_bq_profile profile,
				unsigned int channel,
				double freq_hz, double fs_hz,
				double *out_re, double *out_im)
{
	int32_t c0[5], c1[5];
	double r0, i0, r1, i1;

	if (channel > 1U)
		return false;
	if (!rt1316_xps17_bq_extract_q527(profile, channel * 2U, c0) ||
	    !rt1316_xps17_bq_extract_q527(profile, channel * 2U + 1U, c1))
		return false;

	rt1316_xps17_bq_eval_complex(c0, freq_hz, fs_hz, &r0, &i0);
	rt1316_xps17_bq_eval_complex(c1, freq_hz, fs_hz, &r1, &i1);
	if (out_re)
		*out_re = r0 * r1 - i0 * i1;
	if (out_im)
		*out_im = r0 * i1 + i0 * r1;
	return true;
}

/*
 * Evaluate cascaded channel magnitude response in dB at freq_hz:
 *   channel == 0 -> SPOL (BQ0 + BQ1)
 *   channel == 1 -> SPOR (BQ2 + BQ3)
 */
static inline double
rt1316_xps17_bq_channel_mag_db(enum rt1316_xps17_bq_profile profile,
			       unsigned int channel,
			       double freq_hz, double fs_hz)
{
	int32_t c0[5], c1[5];

	if (channel > 1U)
		return 1e9;
	if (!rt1316_xps17_bq_extract_q527(profile, channel * 2U, c0) ||
	    !rt1316_xps17_bq_extract_q527(profile, channel * 2U + 1U, c1))
		return 1e9;
	return rt1316_xps17_bq_eval_mag_db(c0, freq_hz, fs_hz) +
	       rt1316_xps17_bq_eval_mag_db(c1, freq_hz, fs_hz);
}

/*
 * Evaluate coherent complex electrical sum 20*log10(|H_SPOL(e^jw) + H_SPOR(e^jw)|)
 * and wrapped phase difference |arg(H_SPOL) - arg(H_SPOR)| in degrees.
 */
static inline double
rt1316_xps17_bq_coherent_sum_db(enum rt1316_xps17_bq_profile profile,
				double freq_hz, double fs_hz,
				double *phase_diff_deg)
{
	double lr = 0.0, li = 0.0, rr = 0.0, ri = 0.0;
	double sr, si, mag2, mag_l, mag_r, dphi;

	if (!rt1316_xps17_bq_channel_complex(profile, 0U, freq_hz, fs_hz, &lr, &li) ||
	    !rt1316_xps17_bq_channel_complex(profile, 1U, freq_hz, fs_hz, &rr, &ri))
		return 1e9;

	sr = lr + rr;
	si = li + ri;
	mag2 = sr * sr + si * si;

	if (phase_diff_deg) {
		mag_l = sqrt(lr * lr + li * li);
		mag_r = sqrt(rr * rr + ri * ri);
		if (mag_l > 1e-7 && mag_r > 1e-7) {
			dphi = (atan2(li, lr) - atan2(ri, rr)) *
			       (180.0 / RT1316_XPS17_PI);
			while (dphi > 180.0)
				dphi -= 360.0;
			while (dphi <= -180.0)
				dphi += 360.0;
			*phase_diff_deg = fabs(dphi);
		} else {
			*phase_diff_deg = 0.0;
		}
	}

	if (mag2 <= 1e-36)
		return -360.0;
	return 10.0 * log10(mag2);
}
#endif /* !__KERNEL__ */

#endif /* __RT1316_XPS17_POLICY_H__ */
