// SPDX-License-Identifier: GPL-2.0-only
//
// rt1316-sdw.c -- rt1316 SDCA ALSA SoC amplifier audio driver
//
// Copyright(c) 2021 Realtek Semiconductor Corp.
//
//
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dmi.h>
#include <linux/jiffies.h>
#include <linux/ktime.h>
#include <linux/pm_runtime.h>
#include <linux/module.h>
#include <linux/regmap.h>
#include <sound/control.h>
#include <sound/core.h>
#include <sound/pcm.h>
#include <sound/pcm_params.h>
#include <sound/sdw.h>
#include <sound/soc-dapm.h>
#include <sound/initval.h>
#include "rt1316-sdw.h"

static const struct reg_default rt1316_reg_defaults[] = {
	{ 0x3004, 0x00 },
	{ 0x3005, 0x00 },
	{ 0x3206, 0x00 },
	{ 0xc001, 0x00 },
	{ 0xc002, 0x00 },
	{ 0xc003, 0x00 },
	{ 0xc004, 0x00 },
	{ 0xc005, 0x00 },
	{ 0xc006, 0x00 },
	{ 0xc007, 0x00 },
	{ 0xc008, 0x00 },
	{ 0xc009, 0x00 },
	{ 0xc00a, 0x00 },
	{ 0xc00b, 0x00 },
	{ 0xc00c, 0x00 },
	{ 0xc00d, 0x00 },
	{ 0xc00e, 0x00 },
	{ 0xc00f, 0x00 },
	{ 0xc010, 0xa5 },
	{ 0xc011, 0x00 },
	{ 0xc012, 0xff },
	{ 0xc013, 0xff },
	{ 0xc014, 0x40 },
	{ 0xc015, 0x00 },
	{ 0xc016, 0x00 },
	{ 0xc017, 0x00 },
	{ 0xc605, 0x30 },
	{ 0xc700, 0x0a },
	{ 0xc701, 0xaa },
	{ 0xc702, 0x1a },
	{ 0xc703, 0x0a },
	{ 0xc710, 0x80 },
	{ 0xc711, 0x00 },
	{ 0xc712, 0x3e },
	{ 0xc713, 0x80 },
	{ 0xc714, 0x80 },
	{ 0xc715, 0x06 },
	{ 0xd101, 0x00 },
	{ 0xd102, 0x30 },
	{ 0xd103, 0x00 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_FU21, RT1316_SDCA_CTL_FU_MUTE, CH_L), 0x01 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_FU21, RT1316_SDCA_CTL_FU_MUTE, CH_R), 0x01 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_XU24, RT1316_SDCA_CTL_BYPASS, 0), 0x00 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE23, RT1316_SDCA_CTL_REQ_POWER_STATE, 0), 0x03 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE22, RT1316_SDCA_CTL_REQ_POWER_STATE, 0), 0x03 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE24, RT1316_SDCA_CTL_REQ_POWER_STATE, 0), 0x03 },
	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_UDMPU21, RT1316_SDCA_CTL_UDMPU_CLUSTER, 0), 0x00 },
};

static const struct reg_sequence rt1316_blind_write[] = {
	{ 0xc710, 0x17 },
	{ 0xc711, 0x80 },
	{ 0xc712, 0x26 },
	{ 0xc713, 0x06 },
	{ 0xc714, 0x80 },
	{ 0xc715, 0x06 },
	{ 0xc702, 0x0a },
	{ 0xc703, 0x0a },
	{ 0xc001, 0x45 },
	{ 0xc003, 0x00 },
	{ 0xc004, 0x11 },
	{ 0xc005, 0x00 },
	{ 0xc006, 0x00 },
	{ 0xc106, 0x00 },
	{ 0xc007, 0x11 },
	{ 0xc008, 0x11 },
	{ 0xc009, 0x00 },

	{ 0x2f0a, 0x00 },
	{ 0xd101, 0xf0 },
	{ 0xd103, 0x9b },
	{ 0x2f36, 0x8e },
	{ 0x3206, 0x80 },
	{ 0x3211, 0x0b },
	{ 0x3216, 0x06 },
	{ 0xc614, 0x20 },
	{ 0xc615, 0x0a },
	{ 0xc616, 0x02 },
	{ 0xc617, 0x00 },
	{ 0xc60b, 0x10 },
	{ 0xc60e, 0x05 },
	{ 0xc102, 0x00 },
	{ 0xc090, 0xb0 },
	{ 0xc00f, 0x01 },
	{ 0xc09c, 0x7b },

	{ 0xc602, 0x07 },
	{ 0xc603, 0x07 },
	{ 0xc0a3, 0x71 },
	{ 0xc00b, 0x30 },
	{ 0xc093, 0x80 },
	{ 0xc09d, 0x80 },
	{ 0xc0b0, 0x77 },
	{ 0xc010, 0xa5 },
	{ 0xc050, 0x83 },
	{ 0x2f55, 0x03 },
	{ 0x3217, 0xb5 },
	{ 0x3202, 0x02 },

	{ SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_XU24, RT1316_SDCA_CTL_BYPASS, 0), 0x00 },

	/* for IV sense */
	{ 0x2232, 0x80 },
	{ 0xc0b0, 0x77 },
	{ 0xc011, 0x00 },
	{ 0xc020, 0x00 },
	{ 0xc023, 0x00 },
	{ 0x3101, 0x00 },
	{ 0x3004, 0xa0 },
	{ 0x3005, 0xb1 },
	{ 0xc007, 0x11 },
	{ 0xc008, 0x11 },
	{ 0xc009, 0x00 },
	{ 0xc022, 0xd6 },
	{ 0xc025, 0xd6 },

	{ 0xd001, 0x03 },
	{ 0xd002, 0xbf },
	{ 0xd003, 0x03 },
	{ 0xd004, 0xbf },
};

static bool rt1316_readable_register(struct device *dev, unsigned int reg)
{
	switch (reg) {
	case 0x2f0a:
	case 0x2f36:
	case 0x3203 ... 0x320e:
	case 0xc000 ... 0xc7b4:
	case 0xcf00 ... 0xcf03:
	case 0xd101 ... 0xd103:
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_UDMPU21, RT1316_SDCA_CTL_UDMPU_CLUSTER, 0):
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_FU21, RT1316_SDCA_CTL_FU_MUTE, CH_L):
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_FU21, RT1316_SDCA_CTL_FU_MUTE, CH_R):
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE23, RT1316_SDCA_CTL_REQ_POWER_STATE, 0):
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE27, RT1316_SDCA_CTL_REQ_POWER_STATE, 0):
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE22, RT1316_SDCA_CTL_REQ_POWER_STATE, 0):
	case SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE24, RT1316_SDCA_CTL_REQ_POWER_STATE, 0):
		return true;
	default:
		return false;
	}
}

static bool rt1316_volatile_register(struct device *dev, unsigned int reg)
{
	switch (reg) {
	case 0xc000:
	case 0xc093:
	case 0xc09d:
	case 0xc0a3:
	case RT1316_REG_BQ_CTRL_UPDATE:
	case 0xc201:
	case RT1316_REG_BQ_CTRL_ENABLE:
	case 0xc427 ... 0xc428:
	case RT1316_REG_HV_GAIN:
	case 0xd102:
		return true;
	default:
		return false;
	}
}

static const struct regmap_config rt1316_sdw_regmap = {
	.reg_bits = 32,
	.val_bits = 8,
	.readable_reg = rt1316_readable_register,
	.volatile_reg = rt1316_volatile_register,
	.max_register = 0x4108ffff,
	.reg_defaults = rt1316_reg_defaults,
	.num_reg_defaults = ARRAY_SIZE(rt1316_reg_defaults),
	.cache_type = REGCACHE_MAPLE,
	.use_single_read = true,
	.use_single_write = true,
};

static int rt1316_read_prop(struct sdw_slave *slave)
{
	struct sdw_slave_prop *prop = &slave->prop;
	int nval;
	int i, j;
	u32 bit;
	unsigned long addr;
	struct sdw_dpn_prop *dpn;

	prop->scp_int1_mask = SDW_SCP_INT1_BUS_CLASH | SDW_SCP_INT1_PARITY;
	prop->quirks = SDW_SLAVE_QUIRKS_INVALID_INITIAL_PARITY;

	prop->paging_support = true;

	/* first we need to allocate memory for set bits in port lists */
	prop->source_ports = 0x04; /* BITMAP: 00000100 */
	prop->sink_ports = 0x2; /* BITMAP:  00000010 */

	nval = hweight32(prop->source_ports);
	prop->src_dpn_prop = devm_kcalloc(&slave->dev, nval,
		sizeof(*prop->src_dpn_prop), GFP_KERNEL);
	if (!prop->src_dpn_prop)
		return -ENOMEM;

	i = 0;
	dpn = prop->src_dpn_prop;
	addr = prop->source_ports;
	for_each_set_bit(bit, &addr, 32) {
		dpn[i].num = bit;
		dpn[i].type = SDW_DPN_FULL;
		dpn[i].simple_ch_prep_sm = true;
		dpn[i].ch_prep_timeout = 10;
		i++;
	}

	/* do this again for sink now */
	nval = hweight32(prop->sink_ports);
	prop->sink_dpn_prop = devm_kcalloc(&slave->dev, nval,
		sizeof(*prop->sink_dpn_prop), GFP_KERNEL);
	if (!prop->sink_dpn_prop)
		return -ENOMEM;

	j = 0;
	dpn = prop->sink_dpn_prop;
	addr = prop->sink_ports;
	for_each_set_bit(bit, &addr, 32) {
		dpn[j].num = bit;
		dpn[j].type = SDW_DPN_FULL;
		dpn[j].simple_ch_prep_sm = true;
		dpn[j].ch_prep_timeout = 10;
		j++;
	}

	/* set the timeout values */
	prop->clk_stop_timeout = 20;

	dev_dbg(&slave->dev, "%s\n", __func__);

	return 0;
}

static inline bool rt1316_xps17_should_enable_xover(const struct rt1316_sdw_priv *rt1316)
{
	return rt1316->bq_xover_enable &&
	       (rt1316->classd_on || rt1316->playback_active);
}

static int rt1316_xps17_safe_write(struct rt1316_sdw_priv *rt1316,
				   unsigned int reg, unsigned int val)
{
	if (rt1316_xps17_reg_is_forbidden(reg) ||
	    !rt1316_xps17_reg_is_allowed_write(reg) ||
	    !rt1316_xps17_write_val_is_safe(reg, val)) {
		dev_err(&rt1316->sdw_slave->dev,
			"%s: blocked unsafe register write %#x=%#x\n",
			__func__, reg, val);
		return -EPERM;
	}

	return regmap_write(rt1316->regmap, reg, val);
}

/*
 * Write hardware gain registers directly to silicon bypassing regcache so
 * unlocked values (0xC60F=0x05, 0xD002/0xD004=0xA5) can never be replayed
 * from regcache_sync() across suspend/resume or bus resets.
 */
static int rt1316_xps17_safe_write_bypass(struct rt1316_sdw_priv *rt1316,
					  unsigned int reg, unsigned int val)
{
	int ret;

	lockdep_assert_held(&rt1316->init_lock);

	if (rt1316_xps17_reg_is_forbidden(reg) ||
	    !rt1316_xps17_reg_is_allowed_write(reg) ||
	    !rt1316_xps17_write_val_is_safe(reg, val)) {
		dev_err(&rt1316->sdw_slave->dev,
			"%s: blocked unsafe bypass register write %#x=%#x\n",
			__func__, reg, val);
		return -EPERM;
	}

	regcache_cache_bypass(rt1316->regmap, true);
	ret = regmap_write(rt1316->regmap, reg, val);
	regcache_cache_bypass(rt1316->regmap, false);
	return ret;
}

/*
 * Apply P4 HV/digital gain targets in glitch-safe order:
 *   - Unlocking (+9.0 dB HV): lower digital gain (0xD002/0xD004=0xA5) first,
 *     then raise HV stage (0xC60F=0x05).
 *   - Reverting (+6.6 dB stock): drop HV stage (0xC60F=0x01) first, then
 *     restore stock digital gain (0xD002/0xD004=0xBF).
 */
static int rt1316_xps17_apply_guard_regs_locked(struct rt1316_sdw_priv *rt1316,
						uint8_t c60f, uint8_t d002,
						uint8_t d004)
{
	bool want_unlock = (c60f == RT1316_HV_GAIN_UNLOCKED);
	int ret;

	lockdep_assert_held(&rt1316->init_lock);

	if (want_unlock) {
		ret = rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_DIG_GAIN_L, d002);
		if (ret < 0)
			goto err_revert;
		ret = rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_DIG_GAIN_R, d004);
		if (ret < 0)
			goto err_revert;
		ret = rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_HV_GAIN, c60f);
		if (ret < 0)
			goto err_revert;
		rt1316->guard_hw_unlocked = true;
		return 0;
	}

	ret = rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_HV_GAIN,
					     RT1316_HV_GAIN_STOCK);
	if (ret < 0)
		dev_err(&rt1316->sdw_slave->dev,
			"%s: failed to revert 0xC60F to stock: %d\n", __func__, ret);
	rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_DIG_GAIN_L,
				       RT1316_DIG_GAIN_STOCK);
	rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_DIG_GAIN_R,
				       RT1316_DIG_GAIN_STOCK);
	rt1316->guard_hw_unlocked = false;
	return ret;

err_revert:
	dev_err(&rt1316->sdw_slave->dev,
		"%s: guard unlock write failed (%d), reverting to stock\n",
		__func__, ret);
	rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_HV_GAIN,
				       RT1316_HV_GAIN_STOCK);
	rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_DIG_GAIN_L,
				       RT1316_DIG_GAIN_STOCK);
	rt1316_xps17_safe_write_bypass(rt1316, RT1316_REG_DIG_GAIN_R,
				       RT1316_DIG_GAIN_STOCK);
	rt1316->guard_hw_unlocked = false;
	return ret;
}

static void rt1316_xps17_guard_timer_cb(struct timer_list *t)
{
	struct rt1316_sdw_priv *rt1316 =
		timer_container_of(rt1316, t, guard_timer);
	unsigned long flags;
	bool expired;
	u64 now_ms;

	now_ms = ktime_to_ms(ktime_get());

	spin_lock_irqsave(&rt1316->guard_lock, flags);
	expired = rt1316_xps17_guard_tick(&rt1316->guard_state, now_ms);
	if (!expired && rt1316->guard_state.unlocked &&
	    rt1316->guard_state.expire_ms > now_ms) {
		u64 rem_ms = rt1316->guard_state.expire_ms - now_ms;

		mod_timer(&rt1316->guard_timer,
			  jiffies + msecs_to_jiffies(rem_ms) + 1);
	}
	spin_unlock_irqrestore(&rt1316->guard_lock, flags);

	if (expired)
		schedule_work(&rt1316->guard_revert_work);
}

static void rt1316_xps17_guard_revert_work_fn(struct work_struct *work)
{
	struct rt1316_sdw_priv *rt1316 =
		container_of(work, struct rt1316_sdw_priv, guard_revert_work);
	struct device *dev = &rt1316->sdw_slave->dev;
	unsigned long flags;
	uint8_t c60f, d002, d004;
	bool want_unlock;
	int pm_ret;

	pm_ret = pm_runtime_get_if_active(dev);
	if (pm_ret <= 0)
		return;

	scoped_guard(mutex, &rt1316->init_lock) {
		if (rt1316->hw_init) {
			spin_lock_irqsave(&rt1316->guard_lock, flags);
			rt1316_xps17_guard_target_regs(&rt1316->guard_state,
						       &c60f, &d002, &d004);
			spin_unlock_irqrestore(&rt1316->guard_lock, flags);

			want_unlock = (c60f == RT1316_HV_GAIN_UNLOCKED);
			if (want_unlock != rt1316->guard_hw_unlocked) {
				rt1316_xps17_apply_guard_regs_locked(rt1316,
								     c60f, d002, d004);
				if (!want_unlock)
					dev_dbg(dev,
						"%s: deadman watchdog reverted amp gain to stock\n",
						__func__);
			}
		}
	}

	pm_runtime_mark_last_busy(dev);
	pm_runtime_put_autosuspend(dev);
}

/*
 * Sleeping helper (called outside init_lock and guard_lock) to force-lock
 * the deadman gate, stop its watchdog timer, and immediately revert silicon
 * back to stock gain if currently powered and unlocked.
 */
static void rt1316_xps17_guard_lock_and_revert(struct rt1316_sdw_priv *rt1316,
					       bool clear_dp2_capture)
{
	struct device *dev = &rt1316->sdw_slave->dev;
	unsigned long flags;
	int pm_ret;

	spin_lock_irqsave(&rt1316->guard_lock, flags);
	if (clear_dp2_capture)
		rt1316_xps17_guard_set_dp2_capture_active(&rt1316->guard_state,
							  false);
	else
		rt1316_xps17_guard_force_lock(&rt1316->guard_state);
	spin_unlock_irqrestore(&rt1316->guard_lock, flags);

	timer_delete_sync(&rt1316->guard_timer);

	pm_ret = pm_runtime_get_if_active(dev);
	if (pm_ret <= 0)
		return;

	scoped_guard(mutex, &rt1316->init_lock) {
		if (rt1316->hw_init && rt1316->guard_hw_unlocked)
			rt1316_xps17_apply_guard_regs_locked(rt1316,
							     RT1316_HV_GAIN_STOCK,
							     RT1316_DIG_GAIN_STOCK,
							     RT1316_DIG_GAIN_STOCK);
	}

	pm_runtime_mark_last_busy(dev);
	pm_runtime_put_autosuspend(dev);
}

/*
 * Synchronize non-colliding SoundWire DP2 IV-sense slot tags in BOTH silicon
 * and regcache:
 *   - Amp 1 (link_id == 1): 0x3004 = 0xA0, 0x3005 = 0xB1
 *   - Amp 2 (link_id == 2): 0x3004 = 0xE4, 0x3005 = 0xF5
 */
static int rt1316_xps17_sync_iv_slot_tags_locked(struct rt1316_sdw_priv *rt1316)
{
	struct sdw_slave *slave = rt1316->sdw_slave;
	uint8_t iv_ch0, iv_ch1;
	int ret;

	lockdep_assert_held(&rt1316->init_lock);

	if (!rt1316->is_dell_0aff || !slave || !slave->bus)
		return 0;

	rt1316_xps17_iv_slot_tags(slave->bus->link_id, &iv_ch0, &iv_ch1);
	ret = rt1316_xps17_safe_write(rt1316, RT1316_REG_IV_SLOT_CH0, iv_ch0);
	if (ret < 0)
		return ret;
	return rt1316_xps17_safe_write(rt1316, RT1316_REG_IV_SLOT_CH1, iv_ch1);
}

static int rt1316_xps17_set_bq_enable_locked(struct rt1316_sdw_priv *rt1316,
					     bool enable)
{
	unsigned int val = enable ? RT1316_BQ_ENABLE_BOTH : RT1316_BQ_DISABLE_ALL;
	unsigned long flags;
	int ret;

	lockdep_assert_held(&rt1316->init_lock);

	/*
	 * Never permit elevated HV gain (0xC60F=0x05) when hardware biquad
	 * crossover is about to be disabled; drop HV gain to stock FIRST.
	 */
	if (!enable) {
		spin_lock_irqsave(&rt1316->guard_lock, flags);
		rt1316_xps17_guard_set_xover_reg(&rt1316->guard_state,
						 RT1316_BQ_DISABLE_ALL);
		spin_unlock_irqrestore(&rt1316->guard_lock, flags);
		timer_delete(&rt1316->guard_timer);

		if (rt1316->guard_hw_unlocked)
			rt1316_xps17_apply_guard_regs_locked(rt1316,
							     RT1316_HV_GAIN_STOCK,
							     RT1316_DIG_GAIN_STOCK,
							     RT1316_DIG_GAIN_STOCK);
	}

	ret = rt1316_xps17_safe_write(rt1316, RT1316_REG_BQ_CTRL_ENABLE, val);
	if (ret < 0)
		return ret;

	ret = rt1316_xps17_safe_write(rt1316, RT1316_REG_BQ_CTRL_UPDATE,
				      RT1316_BQ_UPDATE_PULSE);
	if (ret < 0)
		return ret;

	if (enable) {
		spin_lock_irqsave(&rt1316->guard_lock, flags);
		rt1316_xps17_guard_set_xover_reg(&rt1316->guard_state,
						 RT1316_BQ_ENABLE_BOTH);
		spin_unlock_irqrestore(&rt1316->guard_lock, flags);
	}

	return 0;
}

static int rt1316_apply_bq_params(struct rt1316_sdw_priv *rt1316)
{
	const unsigned char *table;
	unsigned int cnt, i, reg, data;
	int ret;

	lockdep_assert_held(&rt1316->init_lock);

	if (rt1316->is_dell_0aff) {
		table = rt1316_xps17_bq_profile_table(rt1316->bq_profile, &cnt);
		if (!table || !cnt)
			return -EINVAL;

		for (i = 0; i < cnt; i += 3) {
			reg = table[i] | (table[i + 1] << 8);
			data = table[i + 2];
			ret = rt1316_xps17_safe_write(rt1316, reg, data);
			if (ret < 0) {
				dev_err(&rt1316->sdw_slave->dev,
					"%s: failed to write Dell 0AFF BQ param %#x: %d\n",
					__func__, reg, ret);
				return ret;
			}
		}

		rt1316->bq_table_dirty = false;
		dev_dbg(&rt1316->sdw_slave->dev,
			"%s: applied %u Dell 0AFF BQ params (profile=%u)\n",
			__func__, cnt / 3, (unsigned int)rt1316->bq_profile);
		return 0;
	}

	for (i = 0; i < rt1316->bq_params_cnt; i += 3) {
		reg = rt1316->bq_params[i] | (rt1316->bq_params[i + 1] << 8);
		data = rt1316->bq_params[i + 2];
		ret = regmap_write(rt1316->regmap, reg, data);
		if (ret < 0) {
			dev_err(&rt1316->sdw_slave->dev,
				"%s: failed to write BQ param %#x: %d\n",
				__func__, reg, ret);
			return ret;
		}
	}

	dev_dbg(&rt1316->sdw_slave->dev, "%s: applied %u BQ params\n",
		__func__, rt1316->bq_params_cnt / 3);

	return 0;
}

static int rt1316_io_init(struct device *dev, struct sdw_slave *slave)
{
	struct rt1316_sdw_priv *rt1316 = dev_get_drvdata(dev);
	bool was_first_hw_init;

	if (rt1316->hw_init)
		return 0;

	guard(mutex)(&rt1316->init_lock);

	was_first_hw_init = rt1316->first_hw_init;
	regcache_cache_only(rt1316->regmap, false);
	if (was_first_hw_init) {
		regcache_cache_bypass(rt1316->regmap, true);
	} else {
		/*
		 *  PM runtime status is marked as 'active' only when a Slave reports as Attached
		 */

		/* update count of parent 'active' children */
		pm_runtime_set_active(&slave->dev);
	}

	pm_runtime_get_noresume(&slave->dev);

	/* sw reset */
	regmap_write(rt1316->regmap, 0xc000, 0x02);

	/* initial settings - blind write */
	regmap_multi_reg_write(rt1316->regmap, rt1316_blind_write,
		ARRAY_SIZE(rt1316_blind_write));

	if (was_first_hw_init) {
		regcache_cache_bypass(rt1316->regmap, false);
		regcache_mark_dirty(rt1316->regmap);
	} else {
		rt1316->first_hw_init = true;
	}

	/*
	 * Dell XPS 17 9720 (0AFF): write non-colliding IV-sense slot tags AND
	 * BQ crossover coefficients with cache_bypass=false so BOTH silicon and
	 * regcache hold the exact profile & slot assignment (Link 1 -> 0xA0/0xB1,
	 * Link 2 -> 0xE4/0xF5).
	 */
	if (rt1316->is_dell_0aff)
		rt1316_xps17_sync_iv_slot_tags_locked(rt1316);

	if (rt1316->is_dell_0aff || rt1316->bq_params_cnt)
		rt1316_apply_bq_params(rt1316);

	/* Restore active crossover + 0xC200 latch if an amp re-attaches mid-stream */
	if (rt1316->is_dell_0aff)
		rt1316_xps17_set_bq_enable_locked(rt1316,
						  rt1316_xps17_should_enable_xover(rt1316));

	/*
	 * Software reset + blind_write just returned silicon gain registers to
	 * safe stock defaults (0xC60F=0x01, 0xD002/0xD004=0xBF); synchronize
	 * the deadman guard state machine accordingly.
	 */
	if (rt1316->is_dell_0aff) {
		unsigned long flags;

		rt1316->guard_hw_unlocked = false;
		spin_lock_irqsave(&rt1316->guard_lock, flags);
		rt1316_xps17_guard_force_lock(&rt1316->guard_state);
		spin_unlock_irqrestore(&rt1316->guard_lock, flags);
		timer_delete(&rt1316->guard_timer);
	}

	/* Mark Slave initialization complete */
	rt1316->hw_init = true;

	pm_runtime_put_autosuspend(&slave->dev);

	dev_dbg(&slave->dev, "%s hw_init complete\n", __func__);
	return 0;
}

static int rt1316_update_status(struct sdw_slave *slave,
					enum sdw_slave_status status)
{
	struct  rt1316_sdw_priv *rt1316 = dev_get_drvdata(&slave->dev);

	if (status == SDW_SLAVE_UNATTACHED)
		rt1316->hw_init = false;

	/*
	 * Perform initialization only if slave status is present and
	 * hw_init flag is false
	 */
	if (rt1316->hw_init || status != SDW_SLAVE_ATTACHED)
		return 0;

	/* perform I/O transfers required for Slave initialization */
	return rt1316_io_init(&slave->dev, slave);
}

static int rt1316_classd_event(struct snd_soc_dapm_widget *w,
	struct snd_kcontrol *kcontrol, int event)
{
	struct snd_soc_component *component =
		snd_soc_dapm_to_component(w->dapm);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	unsigned char ps0 = 0x0, ps3 = 0x3;

	switch (event) {
	case SND_SOC_DAPM_POST_PMU:
		scoped_guard(mutex, &rt1316->init_lock) {
			rt1316->classd_on = true;
			if (rt1316->is_dell_0aff) {
				if (rt1316->bq_table_dirty)
					rt1316_apply_bq_params(rt1316);
				rt1316_xps17_set_bq_enable_locked(rt1316,
								  rt1316->bq_xover_enable);
			}
		}
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE23,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps0);
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE27,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps0);
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE22,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps0);
		break;
	case SND_SOC_DAPM_PRE_PMD:
		if (rt1316->is_dell_0aff)
			rt1316_xps17_guard_lock_and_revert(rt1316, false);
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE23,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps3);
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE27,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps3);
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE22,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps3);
		scoped_guard(mutex, &rt1316->init_lock) {
			rt1316->classd_on = false;
			if (rt1316->is_dell_0aff)
				rt1316_xps17_set_bq_enable_locked(rt1316, false);
		}
		break;

	default:
		break;
	}

	return 0;
}

static int rt1316_pde24_event(struct snd_soc_dapm_widget *w,
	struct snd_kcontrol *kcontrol, int event)
{
	struct snd_soc_component *component =
		snd_soc_dapm_to_component(w->dapm);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	unsigned char ps0 = 0x0, ps3 = 0x3;

	switch (event) {
	case SND_SOC_DAPM_POST_PMU:
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE24,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps0);
		if (rt1316->is_dell_0aff) {
			scoped_guard(mutex, &rt1316->init_lock) {
				unsigned long flags;

				rt1316->pde24_on = true;
				spin_lock_irqsave(&rt1316->guard_lock, flags);
				rt1316_xps17_guard_set_dp2_capture_active(
					&rt1316->guard_state,
					rt1316->dp2_substream_active && rt1316->pde24_on);
				spin_unlock_irqrestore(&rt1316->guard_lock, flags);
			}
		}
		break;
	case SND_SOC_DAPM_PRE_PMD:
		if (rt1316->is_dell_0aff) {
			scoped_guard(mutex, &rt1316->init_lock) {
				rt1316->pde24_on = false;
			}
			rt1316_xps17_guard_lock_and_revert(rt1316, true);
		}
		regmap_write(rt1316->regmap,
			SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_PDE24,
				RT1316_SDCA_CTL_REQ_POWER_STATE, 0),
				ps3);
		break;
	}
	return 0;
}

static const char * const rt1316_rx_data_ch_select[] = {
	"L,R",
	"L,L",
	"L,R",
	"L,L+R",
	"R,L",
	"R,R",
	"R,L+R",
	"L+R,L",
	"L+R,R",
	"L+R,L+R",
};

static SOC_ENUM_SINGLE_DECL(rt1316_rx_data_ch_enum,
	SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_UDMPU21, RT1316_SDCA_CTL_UDMPU_CLUSTER, 0), 0,
	rt1316_rx_data_ch_select);

static const char * const rt1316_dac_output_vol_select[] = {
	"immediately",
	"zero crossing",
	"zero crossing with soft ramp",
};

static SOC_ENUM_SINGLE_DECL(rt1316_dac_vol_ctl_enum,
	0xc010, 6, rt1316_dac_output_vol_select);

#define RT1316_XPS17_RO_SINGLE(xname, reg, shift, max, invert) \
{ \
	.iface = SNDRV_CTL_ELEM_IFACE_MIXER, \
	.name = (xname), \
	.access = SNDRV_CTL_ELEM_ACCESS_READ, \
	.info = snd_soc_info_volsw, \
	.get = snd_soc_get_volsw, \
	.private_value = SOC_SINGLE_VALUE(reg, shift, 0, max, invert, 0), \
}

static const struct snd_kcontrol_new rt1316_snd_controls[] = {

	/* I2S Data Channel Selection */
	SOC_ENUM("RX Channel Select", rt1316_rx_data_ch_enum),

	/* XU24 Bypass Control */
	SOC_SINGLE("XU24 Bypass Switch",
		SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_XU24, RT1316_SDCA_CTL_BYPASS, 0), 0, 1, 0),

	/* IV mixer Control */
	SOC_DOUBLE("Isense Mixer Switch", 0xc605, 2, 0, 1, 1),
	SOC_DOUBLE("Vsense Mixer Switch", 0xc605, 3, 1, 1, 1),

	/* DAC Output Volume Control */
	SOC_ENUM("DAC Output Vol Control", rt1316_dac_vol_ctl_enum),
};

/* Writable IV tag controls for generic non-0AFF platforms */
static const struct snd_kcontrol_new rt1316_std_iv_tag_controls[] = {
	SOC_SINGLE("Left V Tag Select", 0x3004, 0, 7, 0),
	SOC_SINGLE("Left I Tag Select", 0x3004, 4, 7, 0),
	SOC_SINGLE("Right V Tag Select", 0x3005, 0, 7, 0),
	SOC_SINGLE("Right I Tag Select", 0x3005, 4, 7, 0),
};

/*
 * Read-only IV tag controls on Dell XPS 17 9720 (0AFF) so udev `alsactl restore`
 * can never overwrite Amp 2 (0xE4/0xF5) onto Amp 1's slots (0xA0/0xB1).
 */
static const struct snd_kcontrol_new rt1316_xps17_ro_iv_tag_controls[] = {
	RT1316_XPS17_RO_SINGLE("Left V Tag Select", 0x3004, 0, 7, 0),
	RT1316_XPS17_RO_SINGLE("Left I Tag Select", 0x3004, 4, 7, 0),
	RT1316_XPS17_RO_SINGLE("Right V Tag Select", 0x3005, 0, 7, 0),
	RT1316_XPS17_RO_SINGLE("Right I Tag Select", 0x3005, 4, 7, 0),
};

static const char * const rt1316_xps17_bq_profile_texts[] = {
	"Stock Dell",
	"Precision 48kHz LR4",
};
static_assert(ARRAY_SIZE(rt1316_xps17_bq_profile_texts) == RT1316_BQ_PROFILE_COUNT);

static SOC_ENUM_SINGLE_EXT_DECL(rt1316_xps17_bq_profile_enum,
				rt1316_xps17_bq_profile_texts);

static int rt1316_xps17_bq_xover_get(struct snd_kcontrol *kcontrol,
				     struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	struct device *dev = &rt1316->sdw_slave->dev;
	unsigned int val = 0;
	int pm_ret, ret;

	pm_ret = pm_runtime_get_if_active(dev);

	scoped_guard(mutex, &rt1316->init_lock) {
		if (pm_ret > 0 && rt1316->hw_init &&
		    (rt1316->classd_on || rt1316->playback_active)) {
			ret = regmap_read(rt1316->regmap,
					  RT1316_REG_BQ_CTRL_ENABLE, &val);
			if (ret == 0)
				ucontrol->value.integer.value[0] =
					((val & RT1316_BQ_ENABLE_BOTH) ==
					 RT1316_BQ_ENABLE_BOTH) ? 1 : 0;
			else
				ucontrol->value.integer.value[0] =
					rt1316->bq_xover_enable ? 1 : 0;
		} else {
			ucontrol->value.integer.value[0] =
				rt1316->bq_xover_enable ? 1 : 0;
		}
	}

	if (pm_ret > 0) {
		pm_runtime_mark_last_busy(dev);
		pm_runtime_put_autosuspend(dev);
	}

	return 0;
}

static int rt1316_xps17_bq_xover_put(struct snd_kcontrol *kcontrol,
				     struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	struct device *dev = &rt1316->sdw_slave->dev;
	long raw = ucontrol->value.integer.value[0];
	bool enable, changed;
	int pm_ret, ret = 0;

	if (raw < 0 || raw > 1)
		return -EINVAL;
	enable = !!raw;

	if (!enable)
		rt1316_xps17_guard_lock_and_revert(rt1316, false);

	pm_ret = pm_runtime_get_if_active(dev);

	scoped_guard(mutex, &rt1316->init_lock) {
		changed = (rt1316->bq_xover_enable != enable);
		rt1316->bq_xover_enable = enable;
		if (pm_ret > 0 && rt1316->hw_init &&
		    (rt1316->classd_on || rt1316->playback_active))
			ret = rt1316_xps17_set_bq_enable_locked(rt1316, enable);
	}

	if (pm_ret > 0) {
		pm_runtime_mark_last_busy(dev);
		pm_runtime_put_autosuspend(dev);
	}

	if (ret < 0)
		return ret;
	return changed ? 1 : 0;
}

static int rt1316_xps17_bq_profile_get(struct snd_kcontrol *kcontrol,
				       struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);

	guard(mutex)(&rt1316->init_lock);
	ucontrol->value.enumerated.item[0] = (unsigned int)rt1316->bq_profile;
	return 0;
}

static int rt1316_xps17_bq_profile_put(struct snd_kcontrol *kcontrol,
				       struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	struct device *dev = &rt1316->sdw_slave->dev;
	unsigned int item = ucontrol->value.enumerated.item[0];
	enum rt1316_xps17_bq_profile profile;
	bool was_active, changed;
	int pm_ret, ret = 0;

	if (item >= RT1316_BQ_PROFILE_COUNT)
		return -EINVAL;
	profile = (enum rt1316_xps17_bq_profile)item;

	pm_ret = pm_runtime_get_if_active(dev);

	scoped_guard(mutex, &rt1316->init_lock) {
		changed = (rt1316->bq_profile != profile);
		if (changed) {
			rt1316->bq_profile = profile;
			if (pm_ret > 0 && rt1316->hw_init) {
				was_active = rt1316_xps17_should_enable_xover(rt1316);
				ret = rt1316_xps17_set_bq_enable_locked(rt1316, false);
				if (ret == 0)
					ret = rt1316_apply_bq_params(rt1316);
				if (ret == 0 && was_active)
					ret = rt1316_xps17_set_bq_enable_locked(rt1316, true);
			} else {
				rt1316->bq_table_dirty = true;
			}
		}
	}

	if (pm_ret > 0) {
		pm_runtime_mark_last_busy(dev);
		pm_runtime_put_autosuspend(dev);
	}

	if (ret < 0)
		return ret;
	return changed ? 1 : 0;
}

static int rt1316_xps17_guard_unlock_info(struct snd_kcontrol *kcontrol,
					  struct snd_ctl_elem_info *uinfo)
{
#if BITS_PER_LONG >= 64
	uinfo->type = SNDRV_CTL_ELEM_TYPE_INTEGER;
	uinfo->count = 1;
	uinfo->value.integer.min = 0;
	uinfo->value.integer.max = 0xFFFFFFFFL;
#else
	uinfo->type = SNDRV_CTL_ELEM_TYPE_INTEGER64;
	uinfo->count = 1;
	uinfo->value.integer64.min = 0;
	uinfo->value.integer64.max = 0xFFFFFFFFLL;
#endif
	return 0;
}

static bool rt1316_xps17_guard_poll_unlocked(struct rt1316_sdw_priv *rt1316)
{
	unsigned long flags;
	bool expired, unlocked;
	u64 now_ms;

	now_ms = ktime_to_ms(ktime_get());
	spin_lock_irqsave(&rt1316->guard_lock, flags);
	expired = rt1316_xps17_guard_tick(&rt1316->guard_state, now_ms);
	unlocked = rt1316->guard_state.unlocked;
	spin_unlock_irqrestore(&rt1316->guard_lock, flags);

	if (expired)
		schedule_work(&rt1316->guard_revert_work);

	return unlocked;
}

static int rt1316_xps17_guard_unlock_get(struct snd_kcontrol *kcontrol,
					 struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	bool unlocked = rt1316_xps17_guard_poll_unlocked(rt1316);

#if BITS_PER_LONG >= 64
	ucontrol->value.integer.value[0] = unlocked ? 1 : 0;
#else
	ucontrol->value.integer64.value[0] = unlocked ? 1 : 0;
#endif
	return 0;
}

static int rt1316_xps17_guard_active_get(struct snd_kcontrol *kcontrol,
					 struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);

	ucontrol->value.integer.value[0] =
		rt1316_xps17_guard_poll_unlocked(rt1316) ? 1 : 0;
	return 0;
}

static int rt1316_xps17_guard_unlock_put(struct snd_kcontrol *kcontrol,
					 struct snd_ctl_elem_value *ucontrol)
{
	struct snd_soc_component *component = snd_kcontrol_chip(kcontrol);
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	struct device *dev = &rt1316->sdw_slave->dev;
	unsigned long flags;
	unsigned int live_xover = 0;
	uint8_t c60f, d002, d004;
	bool was_unlocked, now_unlocked;
	u64 raw_val, now_ms;
	int pm_ret, ret = 0;

#if BITS_PER_LONG >= 64
	if (ucontrol->value.integer.value[0] < 0 ||
	    ucontrol->value.integer.value[0] > 0xFFFFFFFFL)
		return -EINVAL;
	raw_val = (u64)ucontrol->value.integer.value[0];
#else
	if (ucontrol->value.integer64.value[0] < 0 ||
	    ucontrol->value.integer64.value[0] > 0xFFFFFFFFLL)
		return -EINVAL;
	raw_val = (u64)ucontrol->value.integer64.value[0];
#endif

	pm_ret = pm_runtime_get_if_active(dev);
	now_ms = ktime_to_ms(ktime_get());

	scoped_guard(mutex, &rt1316->init_lock) {
		bool hw_ready = (pm_ret > 0 && rt1316->hw_init);
		uint8_t xover_byte = RT1316_BQ_DISABLE_ALL;

		/*
		 * Hardened P4 invariant: read live volatile 0xC202 directly from
		 * silicon before accepting any unlock kick so 0xC60F=0x05 can
		 * never engage unless hardware tweeter crossover == 0xC0.
		 */
		if (raw_val == RT1316_XPS17_GUARD_MAGIC && hw_ready &&
		    rt1316->bq_xover_enable &&
		    regmap_read(rt1316->regmap, RT1316_REG_BQ_CTRL_ENABLE,
				&live_xover) == 0) {
			xover_byte = (uint8_t)(live_xover & 0xFFU);
		}

		spin_lock_irqsave(&rt1316->guard_lock, flags);
		was_unlocked = rt1316->guard_state.unlocked;
		if (raw_val == RT1316_XPS17_GUARD_MAGIC && hw_ready) {
			rt1316_xps17_guard_set_xover_reg(&rt1316->guard_state,
							 xover_byte);
			now_unlocked = rt1316_xps17_guard_kick(&rt1316->guard_state,
							       (uint32_t)raw_val,
							       now_ms);
			if (now_unlocked)
				mod_timer(&rt1316->guard_timer,
					  jiffies + msecs_to_jiffies(RT1316_XPS17_GUARD_TIMEOUT_MS) + 1);
		} else {
			rt1316_xps17_guard_force_lock(&rt1316->guard_state);
			now_unlocked = false;
		}
		rt1316_xps17_guard_target_regs(&rt1316->guard_state,
					       &c60f, &d002, &d004);
		spin_unlock_irqrestore(&rt1316->guard_lock, flags);

		if (!now_unlocked)
			timer_delete(&rt1316->guard_timer);

		if (hw_ready && (now_unlocked != rt1316->guard_hw_unlocked)) {
			ret = rt1316_xps17_apply_guard_regs_locked(rt1316,
								   c60f, d002, d004);
			if (ret < 0 && now_unlocked) {
				spin_lock_irqsave(&rt1316->guard_lock, flags);
				rt1316_xps17_guard_force_lock(&rt1316->guard_state);
				spin_unlock_irqrestore(&rt1316->guard_lock, flags);
				timer_delete(&rt1316->guard_timer);
				now_unlocked = false;
			}
		}
	}

	if (pm_ret > 0) {
		pm_runtime_mark_last_busy(dev);
		pm_runtime_put_autosuspend(dev);
	}

	if (ret < 0)
		return ret;
	return (now_unlocked != was_unlocked) ? 1 : 0;
}

static const struct snd_kcontrol_new rt1316_xps17_controls[] = {
	SOC_SINGLE_BOOL_EXT("BQ Crossover Switch", 0,
			    rt1316_xps17_bq_xover_get,
			    rt1316_xps17_bq_xover_put),
	SOC_ENUM_EXT("BQ Crossover Profile", rt1316_xps17_bq_profile_enum,
		     rt1316_xps17_bq_profile_get,
		     rt1316_xps17_bq_profile_put),
	{
		.iface = SNDRV_CTL_ELEM_IFACE_MIXER,
		.name = "Guard Drive Unlock",
		.access = SNDRV_CTL_ELEM_ACCESS_READWRITE |
			  SNDRV_CTL_ELEM_ACCESS_VOLATILE,
		.info = rt1316_xps17_guard_unlock_info,
		.get = rt1316_xps17_guard_unlock_get,
		.put = rt1316_xps17_guard_unlock_put,
	},
	{
		.iface = SNDRV_CTL_ELEM_IFACE_MIXER,
		.name = "Guard Drive Active",
		.access = SNDRV_CTL_ELEM_ACCESS_READ |
			  SNDRV_CTL_ELEM_ACCESS_VOLATILE,
		.info = snd_soc_info_bool_ext,
		.get = rt1316_xps17_guard_active_get,
	},
};

static const struct snd_kcontrol_new rt1316_sto_dac =
	SOC_DAPM_DOUBLE_R("Switch",
		SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_FU21, RT1316_SDCA_CTL_FU_MUTE, CH_L),
		SDW_SDCA_CTL(FUNC_NUM_SMART_AMP, RT1316_SDCA_ENT_FU21, RT1316_SDCA_CTL_FU_MUTE, CH_R),
		0, 1, 1);

static const struct snd_soc_dapm_widget rt1316_dapm_widgets[] = {
	/* Audio Interface */
	SND_SOC_DAPM_AIF_IN("DP1RX", "DP1 Playback", 0, SND_SOC_NOPM, 0, 0),
	SND_SOC_DAPM_AIF_OUT("DP2TX", "DP2 Capture", 0, SND_SOC_NOPM, 0, 0),

	/* Digital Interface */
	SND_SOC_DAPM_SWITCH("DAC", SND_SOC_NOPM, 0, 0, &rt1316_sto_dac),

	/* Output Lines */
	SND_SOC_DAPM_PGA_E("CLASS D", SND_SOC_NOPM, 0, 0, NULL, 0,
		rt1316_classd_event,
		SND_SOC_DAPM_PRE_PMD | SND_SOC_DAPM_POST_PMU),
	SND_SOC_DAPM_OUTPUT("SPOL"),
	SND_SOC_DAPM_OUTPUT("SPOR"),

	SND_SOC_DAPM_SUPPLY("PDE 24", SND_SOC_NOPM, 0, 0,
		rt1316_pde24_event,
		SND_SOC_DAPM_POST_PMU | SND_SOC_DAPM_PRE_PMD),
	SND_SOC_DAPM_PGA("I Sense", SND_SOC_NOPM, 0, 0, NULL, 0),
	SND_SOC_DAPM_PGA("V Sense", SND_SOC_NOPM, 0, 0, NULL, 0),
	SND_SOC_DAPM_SIGGEN("I Gen"),
	SND_SOC_DAPM_SIGGEN("V Gen"),
};

static const struct snd_soc_dapm_route rt1316_dapm_routes[] = {
	{ "DAC", "Switch", "DP1RX" },
	{ "CLASS D", NULL, "DAC" },
	{ "SPOL", NULL, "CLASS D" },
	{ "SPOR", NULL, "CLASS D" },

	{ "I Sense", NULL, "I Gen" },
	{ "V Sense", NULL, "V Gen" },
	{ "I Sense", NULL, "PDE 24" },
	{ "V Sense", NULL, "PDE 24" },
	{ "DP2TX", NULL, "I Sense" },
	{ "DP2TX", NULL, "V Sense" },
};

static int rt1316_set_sdw_stream(struct snd_soc_dai *dai, void *sdw_stream,
				int direction)
{
	snd_soc_dai_dma_data_set(dai, direction, sdw_stream);

	return 0;
}

static void rt1316_sdw_shutdown(struct snd_pcm_substream *substream,
				struct snd_soc_dai *dai)
{
	struct rt1316_sdw_priv *rt1316 =
		snd_soc_component_get_drvdata(dai->component);

	if (rt1316 && rt1316->is_dell_0aff) {
		if (substream->stream == SNDRV_PCM_STREAM_CAPTURE) {
			scoped_guard(mutex, &rt1316->init_lock) {
				rt1316->dp2_substream_active = false;
			}
			rt1316_xps17_guard_lock_and_revert(rt1316, true);
		} else if (substream->stream == SNDRV_PCM_STREAM_PLAYBACK) {
			scoped_guard(mutex, &rt1316->init_lock) {
				rt1316->playback_active = false;
			}
			rt1316_xps17_guard_lock_and_revert(rt1316, false);
		}
	}

	snd_soc_dai_set_dma_data(dai, substream, NULL);
}

static int rt1316_sdw_hw_params(struct snd_pcm_substream *substream,
	struct snd_pcm_hw_params *params, struct snd_soc_dai *dai)
{
	struct snd_soc_component *component = dai->component;
	struct rt1316_sdw_priv *rt1316 =
		snd_soc_component_get_drvdata(component);
	struct sdw_stream_config stream_config = {0};
	struct sdw_port_config port_config = {0};
	struct sdw_stream_runtime *sdw_stream;
	int retval;

	dev_dbg(dai->dev, "%s %s", __func__, dai->name);
	sdw_stream = snd_soc_dai_get_dma_data(dai, substream);

	if (!sdw_stream)
		return -EINVAL;

	if (!rt1316->sdw_slave)
		return -EINVAL;

	/* SoundWire specific configuration */
	snd_sdw_params_to_config(substream, params, &stream_config, &port_config);

	/* port 1 for playback, port 2 for IV-sense capture */
	if (substream->stream == SNDRV_PCM_STREAM_PLAYBACK)
		port_config.num = 1;
	else
		port_config.num = 2;

	retval = sdw_stream_add_slave(rt1316->sdw_slave, &stream_config,
				&port_config, 1, sdw_stream);
	if (retval) {
		dev_err(dai->dev, "%s: Unable to configure port\n", __func__);
		return retval;
	}

	if (rt1316->is_dell_0aff) {
		scoped_guard(mutex, &rt1316->init_lock) {
			unsigned long flags;

			if (substream->stream == SNDRV_PCM_STREAM_PLAYBACK) {
				rt1316->playback_active = true;
			} else {
				rt1316->dp2_substream_active = true;
				spin_lock_irqsave(&rt1316->guard_lock, flags);
				rt1316_xps17_guard_set_dp2_capture_active(
					&rt1316->guard_state,
					rt1316->dp2_substream_active && rt1316->pde24_on);
				spin_unlock_irqrestore(&rt1316->guard_lock, flags);
			}
		}
	}

	return 0;
}

static int rt1316_sdw_pcm_hw_free(struct snd_pcm_substream *substream,
				struct snd_soc_dai *dai)
{
	struct snd_soc_component *component = dai->component;
	struct rt1316_sdw_priv *rt1316 =
		snd_soc_component_get_drvdata(component);
	struct sdw_stream_runtime *sdw_stream =
		snd_soc_dai_get_dma_data(dai, substream);

	if (!rt1316->sdw_slave)
		return -EINVAL;

	if (rt1316->is_dell_0aff) {
		if (substream->stream == SNDRV_PCM_STREAM_CAPTURE) {
			scoped_guard(mutex, &rt1316->init_lock) {
				rt1316->dp2_substream_active = false;
			}
			rt1316_xps17_guard_lock_and_revert(rt1316, true);
		} else if (substream->stream == SNDRV_PCM_STREAM_PLAYBACK) {
			scoped_guard(mutex, &rt1316->init_lock) {
				rt1316->playback_active = false;
			}
		}
	}

	sdw_stream_remove_slave(rt1316->sdw_slave, sdw_stream);
	return 0;
}

/*
 * slave_ops: callbacks for get_clock_stop_mode, clock_stop and
 * port_prep are not defined for now
 */
static const struct sdw_slave_ops rt1316_slave_ops = {
	.read_prop = rt1316_read_prop,
	.update_status = rt1316_update_status,
};

static int rt1316_sdw_parse_dt(struct rt1316_sdw_priv *rt1316, struct device *dev)
{
	unsigned char *params;
	u32 cnt = 0;
	int ret;

	lockdep_assert_held(&rt1316->init_lock);

	/* nothing is applied until this card's properties are read completely */
	rt1316->bq_params_cnt = 0;

	device_property_read_u32(dev, "realtek,bq-params-cnt", &cnt);
	if (!cnt)
		return 0;

	if (cnt % 3) {
		dev_err(dev, "%s: realtek,bq-params-cnt %u is not a multiple of 3\n",
			__func__, cnt);
		return -EINVAL;
	}

	/* reuse the buffer of an earlier card probe instead of adding one */
	params = devm_krealloc(dev, rt1316->bq_params, cnt, GFP_KERNEL);
	if (!params) {
		dev_err(dev, "%s: Could not allocate bq_params memory\n", __func__);
		return -ENOMEM;
	}
	rt1316->bq_params = params;

	ret = device_property_read_u8_array(dev, "realtek,bq-params", params, cnt);
	if (ret < 0) {
		dev_err(dev, "%s: Could not read list of realtek,bq-params\n", __func__);
		return ret;
	}

	rt1316->bq_params_cnt = cnt;
	dev_dbg(dev, "bq_params_cnt=%u\n", cnt);
	return 0;
}

static int rt1316_sdw_component_probe(struct snd_soc_component *component)
{
	struct rt1316_sdw_priv *rt1316 = snd_soc_component_get_drvdata(component);
	bool initialized;
	int ret;

	rt1316->component = component;

	if (rt1316->is_dell_0aff) {
		ret = snd_soc_add_component_controls(component,
						     rt1316_xps17_ro_iv_tag_controls,
						     ARRAY_SIZE(rt1316_xps17_ro_iv_tag_controls));
		if (ret < 0)
			return ret;

		ret = snd_soc_add_component_controls(component,
						     rt1316_xps17_controls,
						     ARRAY_SIZE(rt1316_xps17_controls));
		if (ret < 0)
			return ret;
	} else {
		ret = snd_soc_add_component_controls(component,
						     rt1316_std_iv_tag_controls,
						     ARRAY_SIZE(rt1316_std_iv_tag_controls));
		if (ret < 0)
			return ret;
	}

	/*
	 * The machine driver attaches the BQ params to the device just before
	 * the card probes, so they cannot be read any earlier. Read them under
	 * init_lock: if the amplifier has not been initialized yet,
	 * rt1316_io_init() will see them and apply them; otherwise apply them
	 * here.
	 */
	scoped_guard(mutex, &rt1316->init_lock) {
		rt1316_sdw_parse_dt(rt1316, &rt1316->sdw_slave->dev);
		initialized = rt1316->first_hw_init;
	}

	if (!initialized)
		return 0;

	ret = pm_runtime_resume_and_get(component->dev);
	if (ret < 0 && ret != -EACCES)
		return ret;

	/* if the amplifier is not attached, rt1316_io_init() applies them */
	scoped_guard(mutex, &rt1316->init_lock) {
		if (rt1316->hw_init) {
			if (rt1316->is_dell_0aff)
				rt1316_xps17_sync_iv_slot_tags_locked(rt1316);
			if (rt1316->is_dell_0aff || rt1316->bq_params_cnt)
				rt1316_apply_bq_params(rt1316);
		}
	}

	if (ret >= 0) {
		pm_runtime_mark_last_busy(component->dev);
		pm_runtime_put_autosuspend(component->dev);
	}

	return 0;
}

static const struct snd_soc_component_driver soc_component_sdw_rt1316 = {
	.probe = rt1316_sdw_component_probe,
	.controls = rt1316_snd_controls,
	.num_controls = ARRAY_SIZE(rt1316_snd_controls),
	.dapm_widgets = rt1316_dapm_widgets,
	.num_dapm_widgets = ARRAY_SIZE(rt1316_dapm_widgets),
	.dapm_routes = rt1316_dapm_routes,
	.num_dapm_routes = ARRAY_SIZE(rt1316_dapm_routes),
	.endianness = 1,
};

static const struct snd_soc_dai_ops rt1316_aif_dai_ops = {
	.hw_params = rt1316_sdw_hw_params,
	.hw_free	= rt1316_sdw_pcm_hw_free,
	.set_stream	= rt1316_set_sdw_stream,
	.shutdown	= rt1316_sdw_shutdown,
};

#define RT1316_STEREO_RATES SNDRV_PCM_RATE_48000
#define RT1316_FORMATS (SNDRV_PCM_FMTBIT_S20_3LE | SNDRV_PCM_FMTBIT_S16_LE | \
			SNDRV_PCM_FMTBIT_S24_LE)

static struct snd_soc_dai_driver rt1316_sdw_dai[] = {
	{
		.name = "rt1316-aif",
		.playback = {
			.stream_name = "DP1 Playback",
			.channels_min = 1,
			.channels_max = 2,
			.rates = RT1316_STEREO_RATES,
			.formats = RT1316_FORMATS,
		},
		.capture = {
			.stream_name = "DP2 Capture",
			.channels_min = 1,
			.channels_max = 2,
			.rates = RT1316_STEREO_RATES,
			.formats = RT1316_FORMATS,
		},
		.ops = &rt1316_aif_dai_ops,
	},
};

static int rt1316_sdw_init(struct device *dev, struct regmap *regmap,
				struct sdw_slave *slave)
{
	struct rt1316_sdw_priv *rt1316;
	int ret;

	rt1316 = devm_kzalloc(dev, sizeof(*rt1316), GFP_KERNEL);
	if (!rt1316)
		return -ENOMEM;

	dev_set_drvdata(dev, rt1316);
	rt1316->sdw_slave = slave;
	rt1316->regmap = regmap;

	ret = devm_mutex_init(dev, &rt1316->init_lock);
	if (ret)
		return ret;

	rt1316->is_dell_0aff = dmi_match(DMI_PRODUCT_SKU, RT1316_XPS17_DMI_SKU);
	rt1316->bq_xover_enable = rt1316->is_dell_0aff;
	rt1316->bq_profile = rt1316->is_dell_0aff ?
			     RT1316_BQ_PROFILE_PRECISION_48K :
			     RT1316_BQ_PROFILE_STOCK_DELL;

	spin_lock_init(&rt1316->guard_lock);
	rt1316_xps17_guard_init(&rt1316->guard_state);
	timer_setup(&rt1316->guard_timer, rt1316_xps17_guard_timer_cb, 0);
	INIT_WORK(&rt1316->guard_revert_work, rt1316_xps17_guard_revert_work_fn);

	regcache_cache_only(rt1316->regmap, true);

	/*
	 * Mark hw_init to false
	 * HW init will be performed when device reports present
	 */
	rt1316->hw_init = false;
	rt1316->first_hw_init = false;

	ret =  devm_snd_soc_register_component(dev,
				&soc_component_sdw_rt1316,
				rt1316_sdw_dai,
				ARRAY_SIZE(rt1316_sdw_dai));
	if (ret < 0)
		return ret;

	/* set autosuspend parameters */
	pm_runtime_set_autosuspend_delay(dev, 3000);
	pm_runtime_use_autosuspend(dev);

	/* make sure the device does not suspend immediately */
	pm_runtime_mark_last_busy(dev);

	pm_runtime_enable(dev);

	/* important note: the device is NOT tagged as 'active' and will remain
	 * 'suspended' until the hardware is enumerated/initialized. This is required
	 * to make sure the ASoC framework use of pm_runtime_get_sync() does not silently
	 * fail with -EACCESS because of race conditions between card creation and enumeration
	 */

	dev_dbg(dev, "%s\n", __func__);

	return 0;
}

static int rt1316_sdw_probe(struct sdw_slave *slave,
				const struct sdw_device_id *id)
{
	struct regmap *regmap;

	/* Regmap Initialization */
	regmap = devm_regmap_init_sdw(slave, &rt1316_sdw_regmap);
	if (IS_ERR(regmap))
		return PTR_ERR(regmap);

	return rt1316_sdw_init(&slave->dev, regmap, slave);
}

static void rt1316_sdw_remove(struct sdw_slave *slave)
{
	struct rt1316_sdw_priv *rt1316 = dev_get_drvdata(&slave->dev);

	if (rt1316) {
		unsigned long flags;
		int pm_ret;

		spin_lock_irqsave(&rt1316->guard_lock, flags);
		rt1316_xps17_guard_set_suspended(&rt1316->guard_state, true);
		rt1316_xps17_guard_set_dp2_capture_active(&rt1316->guard_state, false);
		rt1316_xps17_guard_set_xover_reg(&rt1316->guard_state,
						 RT1316_BQ_DISABLE_ALL);
		spin_unlock_irqrestore(&rt1316->guard_lock, flags);

		timer_delete_sync(&rt1316->guard_timer);
		cancel_work_sync(&rt1316->guard_revert_work);

		pm_ret = pm_runtime_get_if_active(&slave->dev);
		if (pm_ret > 0) {
			scoped_guard(mutex, &rt1316->init_lock) {
				if (rt1316->hw_init && rt1316->guard_hw_unlocked)
					rt1316_xps17_apply_guard_regs_locked(rt1316,
									     RT1316_HV_GAIN_STOCK,
									     RT1316_DIG_GAIN_STOCK,
									     RT1316_DIG_GAIN_STOCK);
			}
			pm_runtime_put_noidle(&slave->dev);
		}
	}

	pm_runtime_disable(&slave->dev);
}

static const struct sdw_device_id rt1316_id[] = {
	SDW_SLAVE_ENTRY_EXT(0x025d, 0x1316, 0x3, 0x1, 0),
	{},
};
MODULE_DEVICE_TABLE(sdw, rt1316_id);

static int rt1316_dev_suspend(struct device *dev)
{
	struct rt1316_sdw_priv *rt1316 = dev_get_drvdata(dev);
	unsigned long flags;

	spin_lock_irqsave(&rt1316->guard_lock, flags);
	rt1316_xps17_guard_set_suspended(&rt1316->guard_state, true);
	spin_unlock_irqrestore(&rt1316->guard_lock, flags);

	timer_delete_sync(&rt1316->guard_timer);
	cancel_work_sync(&rt1316->guard_revert_work);

	guard(mutex)(&rt1316->init_lock);

	if (!rt1316->hw_init)
		return 0;

	if (rt1316->is_dell_0aff) {
		if (rt1316->guard_hw_unlocked)
			rt1316_xps17_apply_guard_regs_locked(rt1316,
							     RT1316_HV_GAIN_STOCK,
							     RT1316_DIG_GAIN_STOCK,
							     RT1316_DIG_GAIN_STOCK);
		rt1316_xps17_set_bq_enable_locked(rt1316, false);
	}

	regcache_cache_only(rt1316->regmap, true);

	return 0;
}

#define RT1316_PROBE_TIMEOUT 5000

static int rt1316_dev_resume(struct device *dev)
{
	struct sdw_slave *slave = dev_to_sdw_dev(dev);
	struct rt1316_sdw_priv *rt1316 = dev_get_drvdata(dev);
	unsigned long flags;
	int ret;

	if (!rt1316->first_hw_init) {
		spin_lock_irqsave(&rt1316->guard_lock, flags);
		rt1316_xps17_guard_set_suspended(&rt1316->guard_state, false);
		spin_unlock_irqrestore(&rt1316->guard_lock, flags);
		return 0;
	}

	ret = sdw_slave_wait_for_init(slave, RT1316_PROBE_TIMEOUT);
	if (ret) {
		sdw_show_ping_status(slave->bus, true);
		return ret;
	}

	regcache_cache_only(rt1316->regmap, false);
	ret = regcache_sync(rt1316->regmap);
	if (ret) {
		regcache_cache_only(rt1316->regmap, true);
		regcache_mark_dirty(rt1316->regmap);
		return ret;
	}

	/*
	 * Dell XPS 17 9720 (0AFF) post-regcache_sync restoration:
	 *   1. Re-assert link_id IV-sense slot tags (Amp 1 -> 0xA0/0xB1,
	 *      Amp 2 -> 0xE4/0xF5) so regcache/alsactl can never collide them.
	 *   2. Re-apply selected BQ table + 0xC200 latch pulse so coefficients
	 *      updated during suspend are latched cleanly in silicon.
	 *   3. Restore volatile 0xC202 = 0xC0 + 0xC200 latch whenever
	 *      bq_xover_enable && (classd_on || playback_active) holds across
	 *      s2idle or runtime resume (fixing silent 0xC202 -> 0x00 drop).
	 */
	if (rt1316->is_dell_0aff) {
		scoped_guard(mutex, &rt1316->init_lock) {
			if (rt1316->hw_init) {
				rt1316_xps17_sync_iv_slot_tags_locked(rt1316);
				rt1316_apply_bq_params(rt1316);
				rt1316_xps17_set_bq_enable_locked(
					rt1316,
					rt1316_xps17_should_enable_xover(rt1316));
			}
		}
	}

	spin_lock_irqsave(&rt1316->guard_lock, flags);
	rt1316_xps17_guard_set_suspended(&rt1316->guard_state, false);
	spin_unlock_irqrestore(&rt1316->guard_lock, flags);

	return 0;
}

static const struct dev_pm_ops rt1316_pm = {
	SYSTEM_SLEEP_PM_OPS(rt1316_dev_suspend, rt1316_dev_resume)
	RUNTIME_PM_OPS(rt1316_dev_suspend, rt1316_dev_resume, NULL)
};

static struct sdw_driver rt1316_sdw_driver = {
	.driver = {
		.name = "rt1316-sdca",
		.pm = pm_ptr(&rt1316_pm),
	},
	.probe = rt1316_sdw_probe,
	.remove = rt1316_sdw_remove,
	.ops = &rt1316_slave_ops,
	.id_table = rt1316_id,
};
module_sdw_driver(rt1316_sdw_driver);

MODULE_DESCRIPTION("ASoC RT1316 driver SDCA SDW");
MODULE_AUTHOR("Shuming Fan <shumingf@realtek.com>");
MODULE_LICENSE("GPL");
