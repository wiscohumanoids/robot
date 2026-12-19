#!/usr/bin/env bash
# Wisco V1 leg calibration tools on the Orange Pi (or any Linux PC with the leg line plugged in), straight from this
# checkout: no ROS build needed. Every tool here only READS the drives (SDO); nothing enables or moves a motor.
#
#   robots/wisco_v1/tools/legs_calib.sh leg_soem scan    --side right --igh 0   # preflight: order, firmware, 0x6075,
#                                                                               # encoder, PDO mapping, all disabled
#   robots/wisco_v1/tools/legs_calib.sh leg_soem monitor --side right --igh 0   # move one joint: its row changes
#   robots/wisco_v1/tools/legs_calib.sh leg_rom passive  --side right --igh 0 --duration 120
#   robots/wisco_v1/tools/legs_calib.sh leg_zero stops   --side right --igh 0
#   robots/wisco_v1/tools/legs_calib.sh leg_zero check   --side right --igh 0
#
# Python: the venv $WISCO_LEGS_VENV (default ~/wisco-legs-venv) when there is one, else the system python3, which needs
# numpy, pyyaml (and scipy for `leg_zero fit`). `--igh N` needs only those plus read access to /dev/EtherCAT<N> (no
# sudo when it is world-readable); `--soem IFNAME` also needs pysoem and raw sockets, so it runs under sudo.
#
#   robots/wisco_v1/tools/legs_calib.sh setup                    # venv from PyPI (needs internet)
#   robots/wisco_v1/tools/legs_calib.sh setup --wheels DIR       # offline: wheels downloaded elsewhere, e.g. on a laptop:
#       pip download pysoem numpy scipy pyyaml --only-binary=:all: --platform manylinux2014_aarch64 \
#           --python-version 3.12 -d DIR          # match the Pi's python3 --version; then copy DIR to the Pi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOT="$(dirname "$HERE")"
REPO="$(cd "$ROBOT/../.." && pwd)"
PKG="$REPO/ros2_ws/src/wisco_ethercat_ros2_hw"
VENV="${WISCO_LEGS_VENV:-$HOME/wisco-legs-venv}"

if [[ "${1:-}" == "setup" ]]; then
  # --system-site-packages: keep the system's (or a ROS install's) numpy / scipy / yaml
  python3 -m venv --system-site-packages "$VENV"
  if [[ "${2:-}" == "--wheels" ]]; then
    "$VENV/bin/pip" install --no-index --find-links "${3:?setup --wheels DIR}" pysoem numpy scipy pyyaml
  else
    "$VENV/bin/pip" install pysoem numpy scipy pyyaml
  fi
  "$VENV/bin/python" -c "import pysoem, numpy, scipy, yaml; print('ok: pysoem', pysoem.__version__)"
  echo "IgH tool: $(command -v ethercat || echo 'not installed (use --soem IFNAME)')"
  echo "ports:"; ip -br link | grep -v '^lo' || true
  exit 0
fi

tool="${1:?usage: legs_calib.sh setup [--wheels DIR] | leg_soem | leg_zero | leg_rom ...}"; shift
case "$tool" in leg_soem|leg_zero|leg_rom) ;; *) echo "unknown tool $tool" >&2; exit 2 ;; esac

PY="python3"
[[ -x "$VENV/bin/python" ]] && PY="$VENV/bin/python"
"$PY" -c "import numpy, yaml" 2>/dev/null || {
  echo "$PY has no numpy / pyyaml: install them, or run: $0 setup [--wheels DIR]" >&2; exit 2; }

sudo_cmd=()
if [[ " $* " == *" --soem "* ]]; then
  "$PY" -c "import pysoem" 2>/dev/null || {
    echo "--soem needs pysoem ($0 setup [--wheels DIR]); with IgH installed use --igh N instead" >&2; exit 2; }
  sudo_cmd=(sudo)
elif [[ " $* " == *" --igh "* ]] && ! [[ -r /dev/EtherCAT0 || -r /dev/EtherCAT1 ]]; then
  sudo_cmd=(sudo)                                   # IgH device nodes not readable by this user
fi

status=0
"${sudo_cmd[@]}" env PYTHONPATH="$PKG" PATH="$PATH" "$PY" -m "wisco_ethercat_ros2_hw.$tool" "$@" || status=$?
if [[ ${#sudo_cmd[@]} -gt 0 ]]; then                # hand root-written calibration files and logs back
  for d in "$ROBOT/calibration" "$ROBOT/test_logs"; do
    [[ -d "$d" ]] && sudo chown -R "$(id -u):$(id -g)" "$d"
  done
fi
exit $status
