#!/usr/bin/env bash
# One terminal: pm_probe (root) in the background, load.py (you) in the foreground.
# Output of both is interleaved; every line carries HH:MM:SS so the phases line up.
set -u
cd "$(dirname "$0")"
[ -x ./pm_probe ] || ./build.sh || exit 1

sudo -v || exit 1                      # ask for the password once, up front
sudo ./pm_probe 40 --list &
PROBE=$!
sleep 6                                # let the probe set up before the load starts
python3 load.py
wait "$PROBE"
