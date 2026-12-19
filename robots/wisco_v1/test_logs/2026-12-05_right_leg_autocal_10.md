# 2026-12-05: right leg autocal

| | |
|---|---|
| Operator | … |
| Commit | `89f46c2f9f3b` (**uncommitted changes**) |
| Joint table | `robots/wisco_v1/config/legs.yaml`, config hash `c6e80e5902d9be1b` |
| Calibration | `2026-12-05_v2.yaml` (v2) |
| BRINGUP phase | 4/5: zeroing and powered checks |

## Setup

…

- Pi: kernel `…`, IgH `…`, masters: 0 = left leg (`…`), 1 = right leg (`…`)
- Supply: … V, current limit … A
- Robot: hanging on the gantry / on the stand / …

## What ran

| Time | Command | Data file |
|---|---|---|
| | | |

## Results

leg_autocal right leg: STOPPED: RuntimeError: right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_motor_a, right_ankle_motor_b report operation enabled: zeroing reads with the drives DISABLED (legs.launch.py without enable_motion). Stages done: none.

## Anomalies

- none

## Open items

- none

## Stage results

```yaml
{}
```
