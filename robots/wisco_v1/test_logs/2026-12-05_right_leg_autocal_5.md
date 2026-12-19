# 2026-12-05: right leg autocal

| | |
|---|---|
| Operator | … |
| Commit | `8e6bf8740162` (**uncommitted changes**) |
| Joint table | `robots/wisco_v1/config/legs.yaml`, config hash `c6e80e5902d9be1b` |
| Calibration | `2026-12-05_v1.yaml` (v1) |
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

leg_autocal right leg: STOPPED: /joint_states stale for 6.1 s. Stages done: hold.

## Anomalies

- none

## Open items

- none

## Stage results

```yaml
hold:
  worst_lag_deg: 0.0
```
