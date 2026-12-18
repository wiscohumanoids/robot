# Wisco V1 legs: hardware bring-up

**Goal:** run both of Wisco V1's legs from the Orange Pi 5 Plus (RK3588) on their own, without the Jetson. Each leg has
its own EtherCAT line into one of the Pi's two RJ45 ports, so the Pi runs two IgH masters. The laptop connects through
a USB Ethernet adapter. We bring the legs up in stages. Each stage is checked in simulation first and logged in
`test_logs/` when it runs on hardware.

Software pieces (all in `ros2_ws/src/wisco_ethercat_ros2_hw` unless noted):

| Piece | Where |
|---|---|
| Leg joint table: one row per motor, `master` 0 = left line, 1 = right line | `robots/wisco_v1/config/legs.yaml` |
| Motor-level hardware description (one revolute joint per motor) | `robots/wisco_v1/urdf/legs.ros2_control.xacro` |
| Legs launch, motion disabled by default | `launch/legs.launch.py` |
| One `<ros2_control>` block per master (`master_id`) | `urdf/ros2_control_macros.xacro`, `hardware_config.py` |
| Losing either bus stops both legs | `ethercat_driver` (shared bus-loss latch), `mock/multi_master_bus.hpp` (sim model) |
| Session log template and helper | `robots/wisco_v1/test_logs/` |
| Range-of-motion sweep (passive, powered) | `wisco_ethercat_ros2_hw/leg_rom.py`, `scripts/leg_rom` |

Owned elsewhere, do not change from here: `ParallelLinkageController`, `parallel_linkage*.hpp` and
`config/wisco_parallel_joints.yaml` (ankle torque mode and stall fallback, a separate session). Leg calibration will
later zero the ankle motors against their actuator stops and check them against the ankle stops. Nothing here assumes
a zeroing method: the ROM tool reads motor angles relative to whatever zero the drives report.

## Phase checklist

Sim = passes without hardware (`colcon test`, or pytest for the Python parts). HW = needs the robot, done by the
user, logged in `test_logs/`.

### Phase 0: software ready (sim)
- [x] Joint table takes a per-drive `master`. Bus positions are checked per master (0..n-1 on each line).
- [x] The launch writes one `<ros2_control>` hardware block per master, each with its own `master_id`.
      A single-master table (arm01, the test bench) generates the same block as before.
- [x] Legs joint table built from `robot.urdf`/`robot.xml` limits, `model/robot_numbers.yaml` motors and
      `linkage.json` (ankle motor ranges).
- [x] `legs.launch.py`: motion disabled by default (drives not enabled, no command controller).
- [x] Bus loss on either master stops both (driver latch; mock two-master test).
- [x] arm01 unchanged; its tests pass.
- [x] Test-log template and `new_entry.py` helper.
- [x] ROM sweep: passive and powered, tested against a simulated leg.

### Phase 1: Pi and network (HW)
- [ ] RK3588 PREEMPT_RT kernel. IgH built with two masters: `MASTER0_DEVICE` = left-leg port,
      `MASTER1_DEVICE` = right-leg port (MACs in `/etc/ethercat.conf`). `ethercat master -m 0` and `-m 1` both list
      their 6 drives in the order of `config/legs.yaml`.
- [ ] Laptop over the USB Ethernet adapter: ROS domain and DDS settings, clock sync.
- [ ] Log: kernel, IgH version, `ethercat slaves -m 0/1` output.

### Phase 2: feedback only (HW, drives disabled)
- [ ] `ros2 launch wisco_ethercat_ros2_hw legs.launch.py` (enable_motion defaults to false). Both lines reach OP at
      1 kHz with no working-counter warnings for 10 minutes. Record the cycle jitter.
- [ ] Move each joint by hand. The right motor moves, the sign matches the URDF (`direction`), and
      `/joint_states` updates for every motor.
- [ ] Unplug one line while both run: both hardware blocks report the loss and stop (expected FATAL in the log).
- [ ] Fill in each motor's `serial`. Read 0x6075 rated current and compare it with `actuator_models.yaml`
      (x8_150 is an estimate).

### Phase 3: passive ROM (HW, drives disabled)
- [ ] `leg_rom passive`: move every joint to both stops by hand. Ankles and waist are reported as pitch/roll
      through `linkage.py`.
- [ ] Mismatches against `robot.urdf` and the soft limits are listed in the report. Fix the model, or record why
      the model is kept.

### Phase 4: zeroing (HW; procedure owned by the leg calibration work)
- [ ] Single-motor joints: zero offsets in a calibration file. Ankles: zero against the actuator stops, then check
      against the ankle stops. Stamp the joint config hash.
- [ ] Repeat passive ROM with the zeros applied.

### Phase 5: powered checks, one joint at a time (HW, leg hanging on a gantry)
- [ ] `legs.launch.py enable_motion:=true`. Mode 5 hold at low kp, one leg at a time.
- [ ] `leg_rom powered`: slow sweeps (0.1 rad/s, low torque cap), each joint toward its soft limits. The operator
      confirms before the last few degrees. The tool never commands past a soft limit.
- [ ] Ankle torque mode and stall fallback (the ankle session's checklist).

### Phase 6: both legs together (HW)
- [ ] Both legs hold a pose. Then joint targets from a laptop script at 50 Hz. Then the walking policy with the
      feet off the ground.

## Open items

- **Which line carries the waist and head?** This table puts only the 12 leg motors on the two lines (6 each). If the
  waist (torso_yaw, waist motors a/b) and the head are daisy-chained onto a leg line, add them to `legs.yaml` with that
  `master`.
- **Drive order on each line is assumed** to be hip_pitch, hip_roll, hip_yaw, knee, ankle_motor_a, ankle_motor_b.
  Confirm with `ethercat slaves -m N` and fix `bus_position`.
- **x8_150 model numbers** (hip pitch/roll, knee) are from the datasheet (Kt 2.97 Nm/Arms, rated 43 Nm). The rated
  current (14.5 A) is derived from them. The encoder resolution and 0x6075 are not measured yet.
- **Directions are all +1** until Phase 2 checks the signs.
- **Ankle motor ranges** in `urdf/legs.ros2_control.xacro` are the linkage's motor angles over the URDF ankle box,
  plus a margin. The real actuator stops are found in Phase 3/4.
- **Stopping on bus loss** means the hardware deactivates: the masters stop sending frames, and every drive on both
  lines faults through its SM watchdog (100 ms, guessed) and drops torque. The legs go limp, so they must hang on the
  gantry until a hold-on-loss behaviour is decided.
- **Design ranges** (from the user, 2026-12-18, Legs V2 assembly) are kept as `design_range_deg` in `legs.yaml`. The ROM
  report checks measured ranges against these too. Hip pitch ±160°, hip roll 160° out / 35° in, hip yaw ±158°, knee
  160° bend / 5° forward and ankle roll ±15° all match `robot.urdf`. **Ankle pitch differs:** the design is 45° up /
  35° down, but the URDF lower limit is -0.546 rad (31.3° down), the linkage's reach in `model/ankle_linkage.json`.
  Passive ROM decides which one is right. Sign convention (pitch up = +) is to be confirmed in Phase 2.
