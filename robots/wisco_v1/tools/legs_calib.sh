#!/usr/bin/env bash
# Wisco V1 leg calibration tools on the Orange Pi (or any Linux PC with the leg line plugged in), straight from this
# checkout: no ROS build needed. Every tool here only READS the drives (SDO); nothing enables or moves a motor.
#
#   robots/wisco_v1/tools/legs_calib.sh setup                                  # once: venv with pysoem numpy scipy pyyaml
#   robots/wisco_v1/tools/legs_calib.sh leg_soem scan    --side left --igh 0   # IgH installed (stop legs.launch.py first)
#   robots/wisco_v1/tools/legs_calib.sh leg_soem scan    --side left --soem eth0   # no IgH on that port: SOEM
#   robots/wisco_v1/tools/legs_calib.sh leg_soem monitor --side left --igh 0   # move one joint: its row changes
#   robots/wisco_v1/tools/legs_calib.sh leg_rom passive  --side left --igh 0 --duration 120
#   robots/wisco_v1/tools/legs_calib.sh leg_zero stops   --side left --igh 0
#   robots/wisco_v1/tools/legs_calib.sh leg_zero check   --side left --igh 0
#
# The tools run with sudo (raw sockets for SOEM, /dev/EtherCAT* for IgH); the calibration files and test-log entries
# they write are handed back to you afterwards. Venv: $WISCO_LEGS_VENV (default ~/wisco-legs-venv).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOT="$(dirname "$HERE")"
REPO="$(cd "$ROBOT/../.." && pwd)"
PKG="$REPO/ros2_ws/src/wisco_ethercat_ros2_hw"
VENV="${WISCO_LEGS_VENV:-$HOME/wisco-legs-venv}"

if [[ "${1:-}" == "setup" ]]; then
  # --system-site-packages: keep a ROS install's numpy / yaml when there is one
  python3 -m venv --system-site-packages "$VENV"
  "$VENV/bin/pip" install --upgrade pip >/dev/null
  "$VENV/bin/pip" install pysoem numpy scipy pyyaml
  "$VENV/bin/python" -c "import pysoem, numpy, scipy, yaml; print('ok: pysoem', pysoem.__version__)"
  echo "IgH tool: $(command -v ethercat || echo 'not installed (use --soem IFNAME)')"
  echo "ports:"; ip -br link | grep -v '^lo' || true
  exit 0
fi

tool="${1:?usage: legs_calib.sh setup | leg_soem | leg_zero | leg_rom ...}"; shift
case "$tool" in leg_soem|leg_zero|leg_rom) ;; *) echo "unknown tool $tool" >&2; exit 2 ;; esac
[[ -x "$VENV/bin/python" ]] || { echo "run: $0 setup" >&2; exit 2; }

status=0
sudo env PYTHONPATH="$PKG" PATH="$PATH" "$VENV/bin/python" -m "wisco_ethercat_ros2_hw.$tool" "$@" || status=$?
for d in "$ROBOT/calibration" "$ROBOT/test_logs"; do
  [[ -d "$d" ]] && sudo chown -R "$(id -u):$(id -g)" "$d"
done
exit $status
