# 2026-12-05: right leg autocal

| | |
|---|---|
| Operator | … |
| Commit | `8e6bf8740162` |
| Joint table | `robots/wisco_v1/config/legs.yaml`, config hash `c6e80e5902d9be1b` |
| Calibration | none (no calibration version yet) |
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

leg_autocal right leg: STOPPED by the operator. Stages done: preflight.

## Anomalies

- none

## Open items

- none

## Stage results

```yaml
preflight:
  right_hip_pitch: -490.81
  right_hip_roll: 324.74
  right_hip_yaw: 8.85
  right_knee: 289.68
  right_ankle_motor_a: -158.0
  right_ankle_motor_b: -70.84
```
