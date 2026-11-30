#!/bin/sh
# DKMS PRE_INSTALL safety gate: refuse to install while /var/lib/alsa/asound.state
# holds "XU24 Bypass Switch" true for an rt1316 amplifier, or does not hold both.
# With P2 ("XU24 Bypass" reg_default = 0x00), a saved "true" would genuinely bypass
# XU24 at boot. Verify XU24 is false for both amps before registering DKMS.

set -eu

state_file="${RT1316_ALSA_STATE:-/var/lib/alsa/asound.state}"
if [ ! -r "$state_file" ]; then
	echo "snd-soc-rt1316-sdw: $state_file not readable; refusing DKMS install" >&2
	exit 1
fi

awk '
	/name .rt1316-[0-9]+ XU24 Bypass Switch./ { want = 1; next }
	want && $1 == "value" { n++; if ($2 != "false") bad = 1; want = 0 }
	END { exit (n == 2 && !bad) ? 0 : 1 }
' "$state_file" && exit 0

echo "snd-soc-rt1316-sdw: $state_file does not hold XU24 Bypass Switch false for both amplifiers; refusing install" >&2
exit 1
