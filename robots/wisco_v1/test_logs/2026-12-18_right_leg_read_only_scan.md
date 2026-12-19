# 2026-12-18: right leg read-only scan

| | |
|---|---|
| Operator | (robot team; run through Claude session "Humanoid arms control stack review") |
| Commit | `f939873` (the code the Pi ran) |
| Joint table | `robots/wisco_v1/config/legs.yaml`, config hash `c6e80e5902d9be1b` |
| Calibration | none (no calibration version yet) |
| BRINGUP phase | 1/2: Pi and line, feedback only |

## Setup

Orange Pi 5 Plus, right leg line on IgH master 0 (enP4p65s0), drives powered. Run over SSH.

- Pi: kernel `…`, IgH `…`, masters: 0 = left leg (`…`), 1 = right leg (`…`)
- Supply: … V, current limit … A
- Robot: … (not recorded)

## What ran

| Time | Command | Data file |
|---|---|---|
| | `leg_soem scan --side right --igh 0` | none (console output, summarised below) |

## Results

Read-only scan of the RIGHT leg line: `leg_soem scan --side right --igh 0`, run from claude/leg-bringup-00dcc2 at
`f939873` (copied to the Pi at ~/robot). No drive was enabled; nothing was written.

| bus | motor | 0x6075 (mA) | model expects | firmware (0x100A) | name (0x1008) |
|---|---|---|---|---|---|
| 0 | right_hip_pitch | 24880 | 20478 (x8_150, old table) | 2026083101 | MT_Device |
| 1 | right_hip_roll | 24880 | 20478 | 2026083101 | MT_Device |
| 2 | right_hip_yaw | 13400 | 13435 (x6_60), within 0.3 % | 2026090302 | RMD-X6-P20-60 |
| 3 | right_knee | 24880 | 20478 | 2026083101 | MT_Device |
| 4 | right_ankle_motor_a | 8625 | 8627 (x4_36), within 0.1 % | 2026090302 | RMD-X4-P36-36 |
| 5 | right_ankle_motor_b | 8625 | 8627, within 0.1 % | 2026090302 | RMD-X4-P36-36 |

- 6 drives, in the order `legs.yaml` expects. All disabled (status 0x0210), mode 0, no error codes.
- The X8-150's 24880 mA is the datasheet's 17.6 A rms rated phase current (24.89 A peak); the table had a derived
  14.48 A, so every X8 torque would have been ~18 % low. Fixed in `actuator_models.yaml` the same day (17.6 A,
  0.05227 Nm per mille, bring-up cap kept at 21.4 Nm).

## Anomalies

- Firmware is newer than the profile the PDO layout was written for (arm01, 26042402): X8-150 2026083101,
  X6/X4 2026090302. The PDO mapping must be compared before anything is enabled: `leg_soem scan` now reads the drives'
  0x1601 / 0x1A02 entries and 0x2000 / 0x2001 and lists any difference (not yet run on the drives).
- The X8-150 datasheet lists a dual 17/19-bit encoder; `counts_per_rev` 131072 is unverified. Read 0x608F (scan does)
  and check a measured 90 deg hand move with `monitor` before zeroing.
- The right leg is on IgH master 0 (enP4p65s0) for now; legs.yaml has right = master 1 (`--igh` takes the master
  number the Pi uses, `--side` the leg, so the tools work as wired).
- The Pi has no internet: `legs_calib.sh setup` cannot pip install. `--igh` runs on the system python (numpy, scipy and
  pyyaml are installed; /dev/EtherCAT0 is world-rw, so no sudo).

## Open items

- Run the new `scan` (PDO / encoder checks) on both legs before any enable.
- Left leg line: same scan once the second master is up.

**Update 2026-12-18 (same session, later):** every process value reads 0 by SDO in PRE-OP on these drives: 0x6064
position, 0x606C velocity, 0x6077 torque, 0x200B first encoder value, 0x200A voltage, 0x2009 motor temperature (knee,
six reads 1 s apart). Positions need process data (OP, drives disabled): `legs.launch.py side:=right master:=0`
(feedback only) and the passive tools on /joint_states. `leg_soem monitor` also failed once with "Failed to upload SDO:
Input/output error", most likely from a concurrent `ethercat upload` on the same drive; uploads now retry.

**Update 2026-12-18 (preflight, code at 52cbc87):** `legs_calib.sh leg_soem scan --side right --igh 0`:
"preflight: OK", exit 0. 0x6075 ok on all six (X8 24880 vs 24890 expected). 0x608F: X6-60 131072 ok, both X4-36
262144 ok; the three X8-150s do not have 0x608F, so their `counts_per_rev` (131072) still needs a measured move under
the feedback launch. PDO mapping: 0x1601 (8 entries) and 0x1A02 (10 entries) match on all six drives.
