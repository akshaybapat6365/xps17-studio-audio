// SPDX-License-Identifier: GPL-2.0-only
/*
 * Exhaustive offline adversarial verification suite for Dell XPS 17 9720 (0AFF)
 * rt1316-sdw v7.2.15.3 kernel policy, true 48 kHz LR4 2300 Hz crossover math,
 * IV-sense slot mapping, and hardened 250ms deadman guard state machine.
 *
 * Directly compiles against the exact kernel policy header:
 *   #include "../rt1316-xps17/rt1316-xps17-policy.h"
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../rt1316-xps17/rt1316-xps17-policy.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t g_checks = 0;
static uint64_t g_failures = 0;

#define EXPECT(cond, ...) do {                                               \
	g_checks++;                                                          \
	if (!(cond)) {                                                       \
		g_failures++;                                                \
		if (g_failures <= 60) {                                      \
			fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
			fprintf(stderr, __VA_ARGS__);                        \
			fprintf(stderr, "\n");                               \
		}                                                            \
	}                                                                    \
} while (0)

/* ------------------------------------------------------------------------- */
/* 1. Forbidden Register Invariant & Exhaustive Register-Space Sweep         */
/* ------------------------------------------------------------------------- */
static void test_forbidden_and_allowlist_sweep(void)
{
	static const unsigned int forbidden_regs[] = {
		0xC000U, 0xC050U, 0xC082U, 0xC093U, 0xC09CU,
		0xC09DU, 0xC0A3U, 0xC102U, 0xC60EU,
	};
	static const unsigned int sdca_probe_regs[] = {
		0x40000000U, 0x41000000U, 0x41001208U, /* XU24 Bypass */
		0x41080100U, /* UDMPU21 cluster */
		0x41080101U, 0x41080200U, 0x41090000U,
		0x7FFFFFFFU, 0x80000000U, 0xFFFFFFFFU,
	};
	size_t i;
	unsigned int reg, val;
	unsigned int forbidden_cnt = 0, allowed_cnt = 0;

	printf("[1/5] Forbidden register invariant & 16-bit + SDCA register-space sweep...\n");

	for (i = 0; i < sizeof(forbidden_regs) / sizeof(forbidden_regs[0]); i++) {
		reg = forbidden_regs[i];
		EXPECT(rt1316_xps17_reg_is_forbidden(reg) == true,
		       "0x%04X must be forbidden", reg);
		EXPECT(rt1316_xps17_reg_is_allowed_write(reg) == false,
		       "0x%04X must NOT be allowed_write", reg);
		for (val = 0U; val <= 0x1FFU; val++) {
			EXPECT(rt1316_xps17_write_val_is_safe(reg, val) == false,
			       "forbidden reg 0x%04X val 0x%X must never be safe", reg, val);
		}
	}

	for (reg = 0x0000U; reg <= 0xFFFFU; reg++) {
		bool is_f = rt1316_xps17_reg_is_forbidden(reg);
		bool is_a = rt1316_xps17_reg_is_allowed_write(reg);

		EXPECT(!(is_f && is_a),
		       "OVERLAP at 0x%04X: both forbidden and allowed_write!", reg);
		if (is_f)
			forbidden_cnt++;
		if (is_a) {
			allowed_cnt++;
			EXPECT(!rt1316_xps17_write_val_is_safe(reg, 0x100U),
			       "0x%04X accepted out-of-byte value 0x100", reg);
			EXPECT(!rt1316_xps17_write_val_is_safe(reg, 0xFFFFFFFFU),
			       "0x%04X accepted 0xFFFFFFFF", reg);
		} else {
			EXPECT(!rt1316_xps17_write_val_is_safe(reg, 0x00U),
			       "disallowed reg 0x%04X accepted 0x00", reg);
			EXPECT(!rt1316_xps17_write_val_is_safe(reg, 0xFFU),
			       "disallowed reg 0x%04X accepted 0xFF", reg);
		}
	}

	for (i = 0; i < sizeof(sdca_probe_regs) / sizeof(sdca_probe_regs[0]); i++) {
		reg = sdca_probe_regs[i];
		EXPECT(!(rt1316_xps17_reg_is_forbidden(reg) &&
			 rt1316_xps17_reg_is_allowed_write(reg)),
		       "SDCA overlap at 0x%08X", reg);
		EXPECT(!rt1316_xps17_reg_is_allowed_write(reg),
		       "SDCA reg 0x%08X must not be in P1/P3/P4 raw reg allowlist", reg);
		EXPECT(!rt1316_xps17_write_val_is_safe(reg, 0x00U),
		       "SDCA reg 0x%08X must fail write_val_is_safe", reg);
	}
	for (reg = 0x41000000U; reg <= 0x41010000U; reg++) {
		EXPECT(!(rt1316_xps17_reg_is_forbidden(reg) &&
			 rt1316_xps17_reg_is_allowed_write(reg)),
		       "SDCA window overlap at 0x%08X", reg);
		EXPECT(!rt1316_xps17_reg_is_allowed_write(reg),
		       "SDCA window reg 0x%08X unexpectedly allowlisted", reg);
	}

	for (val = 0U; val <= 0x1FFU; val++) {
		EXPECT(rt1316_xps17_write_val_is_safe(0xC00BU, val) == (val == 0x30U),
		       "0xC00B val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0xC200U, val) == (val == 0xC0U),
		       "0xC200 val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0xC202U, val) ==
		       (val == 0x00U || val == 0xC0U),
		       "0xC202 val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0x3004U, val) ==
		       (val == 0xA0U || val == 0xE4U),
		       "0x3004 val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0x3005U, val) ==
		       (val == 0xB1U || val == 0xF5U),
		       "0x3005 val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0xC60FU, val) ==
		       (val == 0x01U || val == 0x05U),
		       "0xC60F val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0xD002U, val) ==
		       (val == 0xBFU || val == 0xA5U),
		       "0xD002 val 0x%X", val);
		EXPECT(rt1316_xps17_write_val_is_safe(0xD004U, val) ==
		       (val == 0xBFU || val == 0xA5U),
		       "0xD004 val 0x%X", val);
	}

	EXPECT(forbidden_cnt >= 9U, "expected >= 9 forbidden regs, got %u", forbidden_cnt);
	EXPECT(allowed_cnt == 140U, "expected exactly 140 allowlisted regs, got %u", allowed_cnt);
	printf("      16-bit sweep complete: %u forbidden, %u allowlisted, 0 overlap (+65537 SDCA regs verified)\n",
	       forbidden_cnt, allowed_cnt);
}

/* ------------------------------------------------------------------------- */
/* 2. Compiled 134-Write BQ Tables Structural & Register-Safety Verification */
/* ------------------------------------------------------------------------- */
static void test_bq_tables_integrity(void)
{
	unsigned int p, i, len;
	const unsigned char *tbl;

	printf("[2/5] Compiled 134-write BQ table structural & safety audit...\n");

	len = 999U;
	EXPECT(rt1316_xps17_bq_profile_table(RT1316_BQ_PROFILE_COUNT, &len) == NULL && len == 0U,
	       "out-of-range profile must return NULL/0");
	EXPECT(rt1316_xps17_bq_profile_table((enum rt1316_xps17_bq_profile)99, &len) == NULL && len == 0U,
	       "profile 99 must return NULL/0");

	for (p = 0; p < (unsigned int)RT1316_BQ_PROFILE_COUNT; p++) {
		uint8_t vol_bytes[16];
		bool vol_seen[16];
		unsigned int last_reg = 0U, last_val = 0U;

		memset(vol_bytes, 0, sizeof(vol_bytes));
		memset(vol_seen, 0, sizeof(vol_seen));

		len = 0U;
		tbl = rt1316_xps17_bq_profile_table((enum rt1316_xps17_bq_profile)p, &len);
		EXPECT(tbl != NULL, "profile %u table NULL", p);
		EXPECT(len == RT1316_XPS17_BQ_TABLE_BYTES, "profile %u len %u != 402", p, len);
		EXPECT(len % 3U == 0U && len / 3U == 134U, "profile %u not 134 writes", p);

		for (i = 0U; i < len; i += 3U) {
			unsigned int reg = (unsigned int)tbl[i] | ((unsigned int)tbl[i + 1U] << 8);
			unsigned int val = (unsigned int)tbl[i + 2U];

			EXPECT(!rt1316_xps17_reg_is_forbidden(reg),
			       "profile %u entry %u writes forbidden reg 0x%04X", p, i / 3U, reg);
			EXPECT(rt1316_xps17_reg_is_allowed_write(reg),
			       "profile %u entry %u writes unallowlisted reg 0x%04X", p, i / 3U, reg);
			EXPECT(rt1316_xps17_write_val_is_safe(reg, val),
			       "profile %u entry %u unsafe val 0x%04X=0x%02X", p, i / 3U, reg, val);

			if (reg >= 0xC261U && reg <= 0xC270U) {
				vol_bytes[reg - 0xC261U] = (uint8_t)val;
				vol_seen[reg - 0xC261U] = true;
			}
			last_reg = reg;
			last_val = val;
		}

		EXPECT(last_reg == 0xC200U && last_val == 0xC0U,
		       "profile %u last write 0x%04X=0x%02X != 0xC200=0xC0", p, last_reg, last_val);

		for (i = 0U; i < 16U; i++)
			EXPECT(vol_seen[i], "profile %u missing volume byte 0x%04X", p, 0xC261U + i);
		for (i = 0U; i < 4U; i++) {
			uint32_t w = ((uint32_t)vol_bytes[i * 4U] << 24) |
				     ((uint32_t)vol_bytes[i * 4U + 1U] << 16) |
				     ((uint32_t)vol_bytes[i * 4U + 2U] << 8) |
				     (uint32_t)vol_bytes[i * 4U + 3U];
			double gain = (double)(int32_t)w / 134217728.0;
			EXPECT(w == 0x08000000U && fabs(gain - 1.0) < 1e-12,
			       "profile %u volume word %u = 0x%08X (%.6f != 1.0)", p, i, w, gain);
		}
	}
	printf("      Both 134-write profiles verified: 0 forbidden, 134/134 allowlisted, +1.000000 volume words\n");
}

/* ------------------------------------------------------------------------- */
/* 3. P3 True 48 kHz LR4 2300 Hz Coherent Sum & Phase-Lock Audit             */
/* ------------------------------------------------------------------------- */
static double indep_bq_mag_db(const int32_t q[5], double freq_hz, double fs_hz)
{
	double b0 = (double)q[0] / 134217728.0;
	double b1 = (double)q[1] / 134217728.0;
	double b2 = (double)q[2] / 134217728.0;
	double a1 = (double)q[3] / 134217728.0;
	double a2 = (double)q[4] / 134217728.0;
	double w = 2.0 * M_PI * freq_hz / fs_hz;
	double cw = cos(w), sw = sin(w);
	double c2w = cos(2.0 * w), s2w = sin(2.0 * w);
	double nr = b0 + b1 * cw + b2 * c2w;
	double ni = -b1 * sw - b2 * s2w;
	double dr = 1.0 + a1 * cw + a2 * c2w;
	double di = -a1 * sw - a2 * s2w;
	double mag2 = (nr * nr + ni * ni) / (dr * dr + di * di);

	return (mag2 <= 1e-36) ? -360.0 : 10.0 * log10(mag2);
}

static void test_crossover_math_safety(void)
{
	static const char *const prof_names[2] = { "STOCK_DELL", "PRECISION_48K_LR4" };
	static const char *const chan_names[2] = { "SPOL (woofer)", "SPOR (tweeter)" };
	const double fs = 48000.0;
	const unsigned int n_pts = 2000U;
	int32_t all_q[2][4][5];
	unsigned int p, ch, bq, k;

	printf("[3/5] P3 True 48 kHz LR4 2300 Hz coherent sum, phase-lock & BIBO stability audit...\n");

	{
		int32_t dummy[5];
		EXPECT(!rt1316_xps17_bq_extract_q527(RT1316_BQ_PROFILE_STOCK_DELL, 4U, dummy),
		       "bq_idx=4 must fail");
		EXPECT(!rt1316_xps17_bq_extract_q527(RT1316_BQ_PROFILE_STOCK_DELL, 0U, NULL),
		       "NULL output array must fail");
		EXPECT(!rt1316_xps17_bq_extract_q527(RT1316_BQ_PROFILE_COUNT, 0U, dummy),
		       "invalid profile must fail");
	}

	for (p = 0U; p < 2U; p++) {
		enum rt1316_xps17_bq_profile prof = (enum rt1316_xps17_bq_profile)p;

		for (bq = 0U; bq < 4U; bq++) {
			double a1, a2, r_hdr, r_indep, disc;

			EXPECT(rt1316_xps17_bq_extract_q527(prof, bq, all_q[p][bq]),
			       "failed to extract profile %s bq %u", prof_names[p], bq);

			a1 = (double)all_q[p][bq][3] / 134217728.0;
			a2 = (double)all_q[p][bq][4] / 134217728.0;

			EXPECT(fabs(a2) < 1.0,
			       "%s BQ%u violates |a2| < 1 (a2=%.9f)", prof_names[p], bq, a2);
			EXPECT(fabs(a1) < 1.0 + a2,
			       "%s BQ%u violates |a1| < 1 + a2 (a1=%.9f, 1+a2=%.9f)",
			       prof_names[p], bq, a1, 1.0 + a2);

			disc = a1 * a1 - 4.0 * a2;
			if (disc < 0.0)
				r_indep = sqrt(a2);
			else
				r_indep = fmax(fabs((-a1 + sqrt(disc)) * 0.5),
					       fabs((-a1 - sqrt(disc)) * 0.5));
			r_hdr = rt1316_xps17_bq_pole_radius(all_q[p][bq]);
			EXPECT(r_indep < 1.0 && r_hdr < 1.0,
			       "%s BQ%u pole radius >= 1 (indep=%.9f, hdr=%.9f)",
			       prof_names[p], bq, r_indep, r_hdr);
			EXPECT(fabs(r_indep - r_hdr) < 1e-12,
			       "%s BQ%u pole radius mismatch", prof_names[p], bq);
		}

		for (ch = 0U; ch < 2U; ch++) {
			double max_db = -1e9, max_freq = 0.0;
			double max_sub100_db = -1e9;
			double mag_20hz = 0.0, mag_100hz = 0.0, mag_20khz = 0.0;

			for (k = 0U; k < n_pts; k++) {
				double frac = (double)k / (double)(n_pts - 1U);
				double f = 20.0 * pow(20000.0 / 20.0, frac);
				double g_indep = indep_bq_mag_db(all_q[p][ch * 2U], f, fs) +
						 indep_bq_mag_db(all_q[p][ch * 2U + 1U], f, fs);
				double g_hdr = rt1316_xps17_bq_channel_mag_db(prof, ch, f, fs);

				EXPECT(fabs(g_indep - g_hdr) < 1e-9,
				       "%s %s @ %.2fHz math mismatch (%.9f vs %.9f)",
				       prof_names[p], chan_names[ch], f, g_indep, g_hdr);

				if (g_indep > max_db) {
					max_db = g_indep;
					max_freq = f;
				}
				if (f <= 100.0 && g_indep > max_sub100_db)
					max_sub100_db = g_indep;
			}

			mag_20hz = indep_bq_mag_db(all_q[p][ch * 2U], 20.0, fs) +
				   indep_bq_mag_db(all_q[p][ch * 2U + 1U], 20.0, fs);
			mag_100hz = indep_bq_mag_db(all_q[p][ch * 2U], 100.0, fs) +
				    indep_bq_mag_db(all_q[p][ch * 2U + 1U], 100.0, fs);
			mag_20khz = indep_bq_mag_db(all_q[p][ch * 2U], 20000.0, fs) +
				    indep_bq_mag_db(all_q[p][ch * 2U + 1U], 20000.0, fs);

			EXPECT(max_db <= 2.0,
			       "%s %s exceeds +2.0 dB ceiling: %+.4f dB @ %.1f Hz",
			       prof_names[p], chan_names[ch], max_db, max_freq);

			if (prof == RT1316_BQ_PROFILE_PRECISION_48K) {
				EXPECT(max_db <= 0.01,
				       "PRECISION_48K_LR4 %s exceeds +0.01 dB target: %+.6f dB @ %.1f Hz",
				       chan_names[ch], max_db, max_freq);
			}

			if (ch == 1U) {
				EXPECT(max_sub100_db < -35.0,
				       "%s SPOR sub-100Hz bass NOT attenuated enough: %.2f dB",
				       prof_names[p], max_sub100_db);
				EXPECT(mag_20hz < -65.0,
				       "%s SPOR 20Hz bass NOT attenuated enough: %.2f dB",
				       prof_names[p], mag_20hz);
				if (prof == RT1316_BQ_PROFILE_PRECISION_48K) {
					double mag_500 = rt1316_xps17_bq_channel_mag_db(prof, 1U, 500.0, fs);
					EXPECT(mag_500 < -50.0,
					       "LR4 SPOR 500Hz protection %.2f dB >= -50 dB", mag_500);
					EXPECT(mag_100hz < -105.0,
					       "LR4 SPOR 100Hz protection %.2f dB >= -105 dB", mag_100hz);
				}
			} else {
				EXPECT(mag_20khz < -30.0,
				       "%s SPOL 20kHz LPF rolloff insufficient: %.2f dB",
				       prof_names[p], mag_20khz);
			}

			printf("      %-17s %-14s: max=%+.5f dB @ %7.1f Hz | 20Hz=%+7.2f dB, 100Hz=%+7.2f dB, 20kHz=%+7.2f dB\n",
			       prof_names[p], chan_names[ch], max_db, max_freq,
			       mag_20hz, mag_100hz, mag_20khz);
		}
	}

	/* Verify exact LR4 @ 2300 Hz coherent complex sum (+/-0.00001 dB) & 0.0000 deg phase lock */
	{
		double coh_min = 1e9, coh_max = -1e9, max_dphi = 0.0;
		double lp_fc = rt1316_xps17_bq_channel_mag_db(
			RT1316_BQ_PROFILE_PRECISION_48K, 0U, 2300.0, fs);
		double hp_fc = rt1316_xps17_bq_channel_mag_db(
			RT1316_BQ_PROFILE_PRECISION_48K, 1U, 2300.0, fs);

		EXPECT(fabs(lp_fc - (-6.0206)) < 0.005,
		       "LR4 SPOL @ 2300 Hz = %.6f dB (want -6.0206 dB)", lp_fc);
		EXPECT(fabs(hp_fc - (-6.0206)) < 0.005,
		       "LR4 SPOR @ 2300 Hz = %.6f dB (want -6.0206 dB)", hp_fc);

		for (k = 0U; k < 2000U; k++) {
			double f = 20.0 * pow(20000.0 / 20.0, (double)k / 1999.0);
			double dphi = 0.0;
			double csum = rt1316_xps17_bq_coherent_sum_db(
				RT1316_BQ_PROFILE_PRECISION_48K, f, fs, &dphi);

			EXPECT(fabs(csum) <= 0.00001,
			       "LR4 coherent sum |H_LP4+H_HP4| @ %.2f Hz = %+.8f dB exceeds +/-0.00001 dB!",
			       f, csum);
			EXPECT(dphi <= 0.0005,
			       "LR4 phase mismatch @ %.2f Hz = %.8f deg exceeds 0.0005 deg!",
			       f, dphi);
			if (csum < coh_min)
				coh_min = csum;
			if (csum > coh_max)
				coh_max = csum;
			if (dphi > max_dphi)
				max_dphi = dphi;
		}
		printf("      PRECISION_48K_LR4 @ 2300 Hz: SPOL=%+.5f dB, SPOR=%+.5f dB\n",
		       lp_fc, hp_fc);
		printf("      PRECISION_48K_LR4 coherent sum (20Hz-20kHz): [%+.8f, %+.8f] dB, max dPhase=%.8f deg\n",
		       coh_min, coh_max, max_dphi);
	}
}

/* ------------------------------------------------------------------------- */
/* 4. P3 Amp 2 IV-Sense Slot De-Collision Test                               */
/* ------------------------------------------------------------------------- */
static void test_iv_sense_slot_decollision(void)
{
	uint8_t a1_0 = 0, a1_1 = 0, a2_0 = 0, a2_1 = 0;
	uint8_t tags[4];
	size_t i, j;

	printf("[4/5] P3 Amp 1 & Amp 2 IV-sense slot de-collision audit...\n");

	rt1316_xps17_iv_slot_tags(1U, &a1_0, &a1_1);
	rt1316_xps17_iv_slot_tags(2U, &a2_0, &a2_1);

	EXPECT(a1_0 == 0xA0U, "Amp 1 reg 0x3004 = 0x%02X, want 0xA0", a1_0);
	EXPECT(a1_1 == 0xB1U, "Amp 1 reg 0x3005 = 0x%02X, want 0xB1", a1_1);
	EXPECT(a2_0 == 0xE4U, "Amp 2 reg 0x3004 = 0x%02X, want 0xE4", a2_0);
	EXPECT(a2_1 == 0xF5U, "Amp 2 reg 0x3005 = 0x%02X, want 0xF5", a2_1);

	tags[0] = a1_0;
	tags[1] = a1_1;
	tags[2] = a2_0;
	tags[3] = a2_1;

	for (i = 0; i < 4; i++) {
		for (j = i + 1; j < 4; j++) {
			EXPECT(tags[i] != tags[j],
			       "IV slot tag collision: tags[%zu]=0x%02X == tags[%zu]=0x%02X",
			       i, tags[i], j, tags[j]);
			EXPECT((tags[i] & 0x0FU) != (tags[j] & 0x0FU),
			       "IV slot index collision (low nibble): 0x%02X vs 0x%02X",
			       tags[i], tags[j]);
			EXPECT((tags[i] & 0xF0U) != (tags[j] & 0xF0U),
			       "IV tag nibble collision (high nibble): 0x%02X vs 0x%02X",
			       tags[i], tags[j]);
		}
	}

	EXPECT(rt1316_xps17_write_val_is_safe(0x3004U, a1_0), "Amp1 0x3004 safe");
	EXPECT(rt1316_xps17_write_val_is_safe(0x3005U, a1_1), "Amp1 0x3005 safe");
	EXPECT(rt1316_xps17_write_val_is_safe(0x3004U, a2_0), "Amp2 0x3004 safe");
	EXPECT(rt1316_xps17_write_val_is_safe(0x3005U, a2_1), "Amp2 0x3005 safe");

	rt1316_xps17_iv_slot_tags(1U, NULL, &a1_1);
	rt1316_xps17_iv_slot_tags(2U, &a2_0, NULL);
	rt1316_xps17_iv_slot_tags(2U, NULL, NULL);

	printf("      Amp1=(0x%02X, 0x%02X), Amp2=(0x%02X, 0x%02X): all 4 tags & slot indices pairwise distinct\n",
	       a1_0, a1_1, a2_0, a2_1);
}

/* ------------------------------------------------------------------------- */
/* 5. Hardened P4 250ms Deadman Gate State-Machine Exhaustive Tests          */
/* ------------------------------------------------------------------------- */
static void assert_guard_regs(const struct rt1316_xps17_guard_state *st,
			      bool expect_unlocked, const char *ctx)
{
	uint8_t c60f = 0xFFU, d002 = 0x00U, d004 = 0x00U;

	rt1316_xps17_guard_target_regs(st, &c60f, &d002, &d004);
	if (expect_unlocked) {
		EXPECT(c60f == 0x05U && d002 == 0xA5U && d004 == 0xA5U,
		       "%s: expected UNLOCKED (0x05,0xA5,0xA5), got (0x%02X,0x%02X,0x%02X)",
		       ctx, c60f, d002, d004);
	} else {
		EXPECT(c60f == 0x01U && d002 == 0xBFU && d004 == 0xBFU,
		       "%s: expected LOCKED (0x01,0xBF,0xBF), got (0x%02X,0x%02X,0x%02X)",
		       ctx, c60f, d002, d004);
	}
}

static void test_deadman_guard_state_machine(void)
{
	struct rt1316_xps17_guard_state st;
	static const uint32_t bad_magics[] = {
		0x00000000U, 0x00000001U, 0xdec1be14U, 0xdec1be16U,
		0xFFFFFFFFU, 0x15bec1deU, 0xdeadbeefU, 0x213e41eaU,
	};
	uint64_t t;
	uint32_t bit, gen_before;
	unsigned int xbyte;
	size_t i;

	printf("[5/5] Hardened P4 250ms deadman guard state-machine exhaustive audit...\n");

	EXPECT(RT1316_XPS17_GUARD_MAGIC == 0xdec1be15U, "guard magic mismatch");
	EXPECT(RT1316_XPS17_GUARD_TIMEOUT_MS == 250U, "guard timeout mismatch");
	EXPECT(RT1316_DIG_GAIN_UNLOCKED == 0xA5U, "loudness-matched digital trim must be 0xA5");

	/* Starts locked (0xC60F=0x01, 0xD002=0xBF, 0xD004=0xBF) */
	rt1316_xps17_guard_init(&st);
	EXPECT(!st.unlocked && !st.dp2_capture_active && st.xover_reg == 0x00U &&
	       !st.suspended && st.generation == 0U,
	       "initial guard state must be locked/dp2_inactive/xover_0x00");
	assert_guard_regs(&st, false, "init");

	/* Valid magic MUST NOT unlock when dp2_capture_active==false even if xover_reg==0xC0 */
	rt1316_xps17_guard_set_xover_reg(&st, 0xC0U);
	EXPECT(!rt1316_xps17_guard_kick(&st, 0xdec1be15U, 1000ULL),
	       "valid magic while dp2_capture_active==false must be rejected");
	EXPECT(!st.unlocked, "must remain locked without DP2 capture");
	assert_guard_regs(&st, false, "valid magic without DP2 capture");

	/* Valid magic MUST NOT unlock when dp2_capture_active==true if xover_reg != 0xC0 */
	rt1316_xps17_guard_set_dp2_capture_active(&st, true);
	for (xbyte = 0U; xbyte <= 0xFFU; xbyte++) {
		if (xbyte == 0xC0U)
			continue;
		rt1316_xps17_guard_set_xover_reg(&st, (uint8_t)xbyte);
		EXPECT(!rt1316_xps17_guard_kick(&st, 0xdec1be15U, 1100ULL + xbyte),
		       "valid magic unlocked with xover_reg=0x%02X != 0xC0!", xbyte);
		EXPECT(!st.unlocked, "locked with xover_reg=0x%02X", xbyte);
		assert_guard_regs(&st, false, "xover_reg != 0xC0");
	}

	/* Setting xover_reg = 0xC0 must NOT auto-unlock */
	EXPECT(!rt1316_xps17_guard_set_xover_reg(&st, 0xC0U),
	       "enabling xover_reg=0xC0 should not report lock transition");
	EXPECT(!st.unlocked, "enabling xover_reg must not auto-unlock");
	assert_guard_regs(&st, false, "prereqs met before kick");

	/* Bad magics + all 32 single-bit flips NEVER unlock */
	for (i = 0; i < sizeof(bad_magics) / sizeof(bad_magics[0]); i++) {
		EXPECT(!rt1316_xps17_guard_kick(&st, bad_magics[i], 2000ULL + i),
		       "bad magic 0x%08X unlocked guard!", bad_magics[i]);
		EXPECT(!st.unlocked, "still locked after bad magic 0x%08X", bad_magics[i]);
		assert_guard_regs(&st, false, "bad magic from locked");
	}
	for (bit = 0U; bit < 32U; bit++) {
		uint32_t flipped = RT1316_XPS17_GUARD_MAGIC ^ (1U << bit);
		EXPECT(!rt1316_xps17_guard_kick(&st, flipped, 3000ULL + bit),
		       "1-bit-flipped magic (bit %u: 0x%08X) unlocked guard!", bit, flipped);
		EXPECT(!st.unlocked, "locked after 1-bit flip %u", bit);
	}

	/* Valid magic unlocks ONLY when dp2_capture_active && xover_reg==0xC0 && !suspended */
	EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, 0ULL),
	       "valid magic failed to unlock when all hardened prereqs hold");
	EXPECT(st.unlocked && st.generation == 1U, "unlocked & generation=1");
	assert_guard_regs(&st, true, "unlocked at t=0");

	/* Dropping xover_reg from 0xC0 -> 0x00 while unlocked MUST immediately force-lock! */
	EXPECT(rt1316_xps17_guard_set_xover_reg(&st, 0x00U) == true,
	       "xover_reg=0x00 must immediately force-lock unlocked guard");
	EXPECT(!st.unlocked, "locked after xover_reg=0x00");
	assert_guard_regs(&st, false, "xover_reg dropped");
	rt1316_xps17_guard_set_xover_reg(&st, 0xC0U);

	/* Bad magic while ALREADY unlocked MUST IMMEDIATELY force lock */
	for (i = 0; i < sizeof(bad_magics) / sizeof(bad_magics[0]); i++) {
		EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, 5000ULL + i * 10ULL),
		       "re-unlock before bad magic test");
		gen_before = st.generation;
		EXPECT(!rt1316_xps17_guard_kick(&st, bad_magics[i], 5001ULL + i * 10ULL),
		       "bad magic 0x%08X must fail when previously unlocked", bad_magics[i]);
		EXPECT(!st.unlocked && st.generation == gen_before + 1U,
		       "bad magic 0x%08X failed to force lock immediately", bad_magics[i]);
		assert_guard_regs(&st, false, "bad magic force-locked");
	}
	for (bit = 0U; bit < 32U; bit++) {
		uint32_t flipped = RT1316_XPS17_GUARD_MAGIC ^ (1U << bit);
		EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, 10000ULL + bit * 10ULL),
		       "re-unlock before bit-flip test");
		EXPECT(!rt1316_xps17_guard_kick(&st, flipped, 10001ULL + bit * 10ULL),
		       "bit-flip %u must force lock", bit);
		EXPECT(!st.unlocked, "locked after bit-flip %u from unlocked", bit);
		assert_guard_regs(&st, false, "bit-flip force-locked");
	}

	/* Continuous heartbeats at t = 0, 100, 200, 300, 400 ms stay unlocked */
	rt1316_xps17_guard_init(&st);
	rt1316_xps17_guard_set_dp2_capture_active(&st, true);
	rt1316_xps17_guard_set_xover_reg(&st, 0xC0U);
	for (t = 0ULL; t <= 400ULL; t += 100ULL) {
		if (t > 0ULL) {
			EXPECT(!rt1316_xps17_guard_tick(&st, t - 1ULL),
			       "spurious expiry at t=%llu", (unsigned long long)(t - 1ULL));
			EXPECT(!rt1316_xps17_guard_tick(&st, t),
			       "spurious expiry at t=%llu", (unsigned long long)t);
		}
		EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, t),
		       "heartbeat kick at t=%llu failed", (unsigned long long)t);
		EXPECT(st.unlocked, "must stay unlocked at t=%llu", (unsigned long long)t);
		assert_guard_regs(&st, true, "continuous heartbeat");
	}

	/* Silence after t=400: t+0..t+249 stays unlocked; t+250 ALWAYS transitions to locked! */
	for (t = 400ULL; t <= 400ULL + 249ULL; t++) {
		EXPECT(!rt1316_xps17_guard_tick(&st, t),
		       "premature lock at t=%llu", (unsigned long long)t);
		EXPECT(st.unlocked, "must stay unlocked at delta=%llu",
		       (unsigned long long)(t - 400ULL));
	}
	assert_guard_regs(&st, true, "t+249ms still unlocked");

	gen_before = st.generation;
	EXPECT(rt1316_xps17_guard_tick(&st, 400ULL + 250ULL) == true,
	       "MUST transition unlocked->locked at exact t+250ms!");
	EXPECT(!st.unlocked && st.generation == gen_before + 1U,
	       "must be locked with generation++ at t+250ms");
	assert_guard_regs(&st, false, "t+250ms locked");

	/* Clock rollback + UINT64_MAX saturation + wraparound */
	EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, 5000ULL), "unlock at t=5000");
	EXPECT(rt1316_xps17_guard_tick(&st, 4999ULL) == true,
	       "clock rollback must force lock!");
	assert_guard_regs(&st, false, "clock rollback locked");

	EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, UINT64_MAX - 100ULL),
	       "unlock near UINT64_MAX");
	EXPECT(st.expire_ms == UINT64_MAX, "expire_ms must saturate to UINT64_MAX");
	EXPECT(!rt1316_xps17_guard_tick(&st, UINT64_MAX - 1ULL), "UINT64_MAX-1 still unlocked");
	EXPECT(rt1316_xps17_guard_tick(&st, UINT64_MAX) == true, "UINT64_MAX must lock!");
	assert_guard_regs(&st, false, "UINT64_MAX locked");

	EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, UINT64_MAX - 50ULL),
	       "unlock at UINT64_MAX-50");
	EXPECT(rt1316_xps17_guard_tick(&st, 0ULL) == true,
	       "wrapped now_ms=0 must force lock");
	assert_guard_regs(&st, false, "wraparound locked");

	/* PM suspend & DP2 capture close */
	EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, 30000ULL), "unlock before suspend");
	EXPECT(rt1316_xps17_guard_set_suspended(&st, true) == true,
	       "set_suspended(true) must immediately lock");
	assert_guard_regs(&st, false, "suspended");
	EXPECT(!rt1316_xps17_guard_kick(&st, 0xdec1be15U, 30010ULL),
	       "kick rejected during suspend");
	EXPECT(!rt1316_xps17_guard_set_suspended(&st, false),
	       "resume must not auto-unlock");
	assert_guard_regs(&st, false, "after resume before fresh kick");
	EXPECT(rt1316_xps17_guard_kick(&st, 0xdec1be15U, 30050ULL),
	       "fresh kick after resume unlocks");
	assert_guard_regs(&st, true, "fresh kick after resume");

	EXPECT(rt1316_xps17_guard_set_dp2_capture_active(&st, false) == true,
	       "DP2 capture close must immediately lock");
	assert_guard_regs(&st, false, "DP2 capture closed");
	EXPECT(!rt1316_xps17_guard_kick(&st, 0xdec1be15U, 30060ULL),
	       "kick after DP2 capture close rejected");

	/* Defensive invariant check on guard_target_regs under forged struct state */
	{
		struct rt1316_xps17_guard_state forged;
		forged.unlocked = true;
		forged.dp2_capture_active = true;
		forged.xover_reg = 0xC0U;
		forged.suspended = true;
		forged.generation = 1U;
		forged.last_kick_ms = 0ULL;
		forged.expire_ms = 250ULL;
		assert_guard_regs(&forged, false, "forged unlocked+suspended");

		forged.suspended = false;
		forged.dp2_capture_active = false;
		assert_guard_regs(&forged, false, "forged unlocked+dp2_inactive");

		forged.dp2_capture_active = true;
		forged.xover_reg = 0x00U;
		assert_guard_regs(&forged, false, "forged unlocked+xover_0x00");

		assert_guard_regs(NULL, false, "NULL guard state");
	}

	rt1316_xps17_guard_init(NULL);
	EXPECT(!rt1316_xps17_guard_force_lock(NULL), "force_lock(NULL)");
	EXPECT(!rt1316_xps17_guard_kick(NULL, 0xdec1be15U, 0ULL), "kick(NULL)");
	EXPECT(!rt1316_xps17_guard_tick(NULL, 0ULL), "tick(NULL)");
	EXPECT(!rt1316_xps17_guard_set_suspended(NULL, true), "set_suspended(NULL)");
	EXPECT(!rt1316_xps17_guard_set_dp2_capture_active(NULL, true), "set_dp2_capture(NULL)");
	EXPECT(!rt1316_xps17_guard_set_xover_reg(NULL, 0xC0U), "set_xover_reg(NULL)");
	rt1316_xps17_guard_target_regs(&st, NULL, NULL, NULL);

	printf("      All hardened P4 invariants verified (DP2 capture, 255 bad xover bytes, 0xA5 match, 250ms, U64 wrap, NULL)\n");
}

int main(void)
{
	printf("=== Dell XPS 17 9720 rt1316-xps17 v7.2.15.3 Exhaustive Offline C Safety Suite ===\n");
	test_forbidden_and_allowlist_sweep();
	test_bq_tables_integrity();
	test_crossover_math_safety();
	test_iv_sense_slot_decollision();
	test_deadman_guard_state_machine();
	printf("=== C Policy Suite Summary: %llu checks, %llu failures ===\n",
	       (unsigned long long)g_checks, (unsigned long long)g_failures);
	return g_failures ? 1 : 0;
}
