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
| Leg zeroing (stops, ankle check and linkage fit) | `wisco_ethercat_ros2_hw/leg_zero.py`, `scripts/leg_zero` |
| Leg mass / COM fit on the gantry | `wisco_ethercat_ros2_hw/leg_gravity.py`, `scripts/leg_gravity` |
| CAD inertials (Legs V2, 21.2 kg) | `robots/wisco_v1/model/cad_legs_v2_inertials.json`, `model/cad_inertials.py` |
| Actuator identification (PACE, ankles as host PD) | `training/sim2real/pace.py` |

Owned elsewhere, do not change from here: `ParallelLinkageController`, `parallel_linkage*.hpp` and
`config/wisco_parallel_joints.yaml` (ankle torque mode and stall fallback, a separate session). The ROM tool reads
motor angles relative to whatever zero the drives report, so run it again after zeroing (Calibration, below).

## Pipeline overview

```
 CAD (Onshape Legs V2) ──► model/cad_inertials.py ──► robot_numbers.yaml masses.overrides ──► sync_robot_folder.py
   visible parts, materials,      per-link m, COM, inertia      (the numbers file)            ──► robot.urdf / robot.xml
   datasheet motors, 21.2 kg                                                                   ──► build_training_model.py
                                                                                                      │
 Hardware (gantry, Pi, two leg lines)                                                                 ▼
   1. legs.launch.py (feedback only) ─► leg_rom passive        joint ranges vs URDF / design / soft     training
   2. leg_zero stops / check / fit    ─► calibration/legs/<date>_v<N>.yaml (zeros; ankle rods)  ◄── legs.launch.py
   3. leg_rom passive again (true zeros) ─► soft limits                                           reads the newest
   4. arm kt on the bench rig, per actuator ─► Kt per serial (x4_36, x6_60, x8_150)
   5. leg_gravity poses / collect / fit ─► proposal ─► (review) apply ─► masses.overrides ─► sync ─► training
   6. pace.py plan / (robot plays it) / fit ─► armature, friction, damping, delay per joint ─► robot_numbers.yaml
   7. train with randomization narrowed around 5-6; deploy; log every session in test_logs/
```

Steps 1-3 need no motor torque (drives disabled). Steps 5-6 need powered drives on the gantry. Each writes a dated
file and a test-log entry; nothing writes `robot_numbers.yaml` without a review step.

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
- [x] RK3588 PREEMPT_RT kernel: `6.18.64-current-rockchip64 #1 SMP PREEMPT_RT` (checked 2026-12-18). The RT thread
      runs on isolated CPU4, and the NIC's NAPI thread on CPU5 at FIFO 60. Set up by `tools/pi/setup_opi5plus_rt.sh`.
      **After every reboot**, run `sudo tools/pi/pin_ethercat_irq.sh`: the NIC IRQ and NAPI pinning do not persist.
- [ ] IgH built with two masters: `MASTER0_DEVICE` = left-leg port,
      `MASTER1_DEVICE` = right-leg port (MACs in `/etc/ethercat.conf`). `ethercat master -m 0` and `-m 1` both list
      their 6 drives in the order of `config/legs.yaml`.
- [ ] Laptop over the USB Ethernet adapter: ROS domain and DDS settings, clock sync.
- [ ] Log: kernel, IgH version, `ethercat slaves -m 0/1` output.
- [x] Right leg line answers on the Pi (IgH master 0 for now, `enP4p65s0`): 6 drives in `legs.yaml` order, all
      disabled (2026-12-18, `test_logs/2026-12-18_right_leg_read_only_scan.md`). Left leg line: to do.

### Phase 2: feedback only (HW, drives disabled)
- [ ] `ros2 launch wisco_ethercat_ros2_hw legs.launch.py` (enable_motion defaults to false). Both lines reach OP at
      1 kHz with no working-counter warnings for 10 minutes. Record the cycle jitter.
- [ ] Move each joint by hand. The right motor moves, the sign matches the URDF (`direction`), and
      `/joint_states` updates for every motor.
- [ ] Unplug one line while both run: both hardware blocks report the loss and stop (expected FATAL in the log).
- [ ] **Link under motion (gate for every powered stage).** On 2026-12-18 the right line dropped while the leg was swept by
      hand: the kernel logged `Working counter changed to 0/18` from 13:32, up to 9 per minute, then the bus-loss latch
      tripped (`working counter incomplete for 20 cycles`), and the Pi's `enP4p65s0` lost carrier (7 changes since
      boot). Most likely the cable or connector at the Pi or at drive 1 IN is pulled as the leg moves. Powered, a dropout
      drops the leg: every drive faults through its SM watchdog and goes limp, and no tool can bring it back. So:
      strain-relieve the cable at the Pi and at each drive's IN/OUT so that no leg motion pulls on a connector. Then,
      with the feedback launch up, sweep every joint by hand through its full range twice while a second terminal runs
      `sudo dmesg -w | grep -iE "working counter|link"`. Pass: no working-counter change, the link stays UP, and these
      read the same before and after:
      `cat /sys/class/net/<line>/carrier_changes` and `ethercat master -m N | grep -E "Link|Lost frames"`.
      Repeat after any re-cabling. Readings taken during dropouts are not data: re-measure them.
- [ ] Fill in each motor's `serial`.
- [x] 0x6075 rated current on the right leg: X6-60 and X4-36 match; X8-150 read 24880 mA = the datasheet's 17.6 A rms,
      table corrected (it had a derived 14.48 A). Left leg: check with `scan`.
- [x] Right leg preflight passed 2026-12-18: 0x6075, PDO maps (0x1601, 0x1A02) and the X6/X4 encoder resolution match.
- [ ] `leg_soem scan` preflight passes on both legs: firmware is newer than arm01's (X8 2026083101, X6/X4 2026090302),
      so the drives' RxPDO 0x1601 / TxPDO 0x1A02 entries and the 0x2000/0x2001 gain objects must match what
      `hardware_config.py` configures **before any enable**; 0x608F (encoder resolution) against `counts_per_rev`.
- [x] X8-150 `counts_per_rev` 131072 confirmed 2026-12-18 (right hip pitch: a ~90 deg hand swing read 96 deg under the
      feedback launch). How it was checked: the datasheet lists a 17/19-bit dual encoder and the drives have no 0x608F:
      move hip pitch / roll / knee a known 90 deg by hand under `leg_rom monitor` (feedback launch): it must read
      90 deg (22.5 or 360 deg means counts_per_rev is wrong). Before zeroing.
- [ ] Hip roll and knee `counts_per_rev`: the same 90 deg check, on a clean link. The 2026-12-18 hand-sweep spans
      (hip roll 830, knee 674 deg, i.e. 4x the design) looked like a 19-bit encoder, but they were read during the
      EtherCAT dropouts above, so they are not evidence. Change nothing until the re-measure.

### Phase 3: passive ROM (HW, drives disabled)
- [ ] `leg_rom passive`: move every joint to both stops by hand. Ankles and waist are reported as pitch/roll
      through `linkage.py`.
- [ ] Mismatches against `robot.urdf` and the soft limits are listed in the report. Fix the model, or record why
      the model is kept.

### Phase 4: zeroing (HW, drives disabled; see Calibration)
- [x] `crank_stops_rad` filled in from Onshape (2026-12-19, `make_leg_table.CRANK_STOPS`); `leg_zero check` then
      validates them (+/-2 deg from the CAD; `linkage.json` is 1-4 deg off the CAD at its foot pose).
- [ ] `leg_zero stops --side left` / `right`: hips and knee on their stops, ankle cranks on their actuator stops.
- [ ] `leg_zero check --side ...`: flat-foot jig and the four ankle stops agree within 1 deg; else `leg_zero fit`.
- [ ] **Zeros survive a power cycle:** after zeroing, power the drives off and on, restart the launch, hold the zero
      pose again: every joint must read 0 within 0.5 deg (`leg_rom monitor`). Uncalibrated right-leg readings at rest
      were hip pitch -477, hip roll +326, knee +267 deg (multi-turn counts, or counts_per_rev off): a zero that moves
      at power-on is useless.
- [ ] Repeat passive ROM with the zeros applied.

### Phase 5: powered checks, one joint at a time (HW, leg hanging on a gantry)
- [ ] Only after the Phase 2 link-under-motion check passes on the same cabling: a dropout mid-move drops the leg.
- [ ] `legs.launch.py enable_motion:=true`. Mode 5 hold at low kp, one leg at a time.
- [ ] `leg_rom powered`: slow sweeps (0.1 rad/s, low torque cap), each joint toward its soft limits. The operator
      confirms before the last few degrees. The tool never commands past a soft limit.
- [ ] Ankle torque mode and stall fallback (the ankle session's checklist).

### Phase 5b: identification (HW, gantry, powered)
- [ ] `arm kt` on the bench rig for each leg actuator model (x4_36, x6_60, x8_150).
- [ ] `leg_gravity` poses / collect / fit / review / apply.
- [ ] `pace.py` plan (ankles marked host PD), played on the robot, fit; values into `robot_numbers.yaml`.

### Phase 6: both legs together (HW)
- [ ] Both legs hold a pose. Then joint targets from a laptop script at 50 Hz. Then the walking policy with the
      feet off the ground.

## Calibration

All tools have sim tests and nothing in them runs without an operator on the real robot. The calibration file is the
one the hardware interface reads: `robots/wisco_v1/calibration/legs/<date>_v<N>.yaml`, holding `zero_offsets_rad` per
MOTOR (folded into the drives' PDO scaling, `q = direction * raw - zero`), `joint_config_hash` (sha256 of `legs.yaml`,
16 hex) and, after a linkage fit, `ankle_linkage` (fitted rod lengths and the fit residual). `legs.launch.py` loads the
newest version.

**Running it on the Pi (over SSH).** The leg firmware (2026083101 / 2026090302) reports positions only with process
data running: by SDO in PRE-OP every position, velocity, torque and temperature reads 0 (right leg, 2026-12-18). So:

- **Preflight, no ROS** (configuration objects read fine by SDO): `tools/legs_calib.sh leg_soem scan --side right
  --igh 0` lists the drives, firmware, 0x6075, encoder resolution and each drive's PDO mapping against what the launch
  configures. It must pass before the launch or any enable.
- **Positions: the feedback-only launch** (drives never switched on, process data at 1 kHz), one leg on the master it
  is wired to, then the tools read /joint_states:

```bash
ros2 launch wisco_ethercat_ros2_hw legs.launch.py side:=right master:=0      # enable_motion stays false
python3 -m wisco_ethercat_ros2_hw.leg_rom monitor --side right                # move each joint: right row, sign?
python3 -m wisco_ethercat_ros2_hw.leg_zero pose --side right                  # all 6 motors from the zero pose:
                                                                              # leg straight down, foot flat, toes
                                                                              # forward (level / plumb), twice
# optional cross-checks later: leg_zero stops --side right --joint right_knee (knee hyperextension stop, -5 deg);
# ankle crank stops (crank_stops_rad, filled in 2026-12-19)
# restart the launch (it loads the new calibration version), then:
python3 -m wisco_ethercat_ros2_hw.leg_rom passive --side right --duration 120
```

(after `source install/setup.bash`; or `ros2 run wisco_ethercat_ros2_hw leg_zero ...`). The launch records the
calibration it loaded in `~/.ros/wisco_legs_calibration_in_use`; `leg_zero` starts from those zeros, so restart the
launch after every new calibration version. `--igh` / `--soem` on the position tools refuse a line whose positions all
read 0.

**Powered zeroing from the uncalibrated leg (default): `leg_autocal --side right`** runs preflight, directions,
then `stops_reference` (feedback launch: records where the leg hangs as a relative calibration, whose soft-limit
windows the controller then enforces), and after a relaunch with `enable_motion:=true`: `hold`, `powered_stops` (one
joint at a time, typed YES each: knee first, then the knee folded to 150 deg and held, then hip yaw, roll, pitch;
each stop found twice, repeat within 0.25 deg) and `stops_proposal` (per joint: zero, the estimate from each stop,
their disagreement, span vs table; written only on YES). Torque caps from the CAD gravity on the path to each stop
+ 5 Nm, never above 90 % of the drive cap. Straight-legged, hip pitch (25 Nm) and hip roll outward (23.3 Nm) needed
more than the old 21.4 Nm X8 cap. The cap is now 72 Nm (60 % of peak, 2026-12-18), but the hips are still searched with
the knee folded, which keeps every push small (14.2 / 11.5 Nm).
Aborts and holds on a fault, bus error, torque over the cap, the wrong way, no stop within the travel limit (first
stop: where the table puts it from hanging +/-15 deg; second: the table span + 5 deg past the first). The ankles are
held (windows of +/-60 deg around where they hung, `leg_stop_search.HELD_WINDOW`, so a foot that drifts under the
damped hold is still inside) until their zeros exist.

**Safety rules every powered tool follows** (review of 2026-12-18, `test/test_leg_review_fixes.py`):
- None of them survives a lost link. If the EtherCAT link drops, the drives fault and the leg goes limp. That is why
  the Phase 2 link-under-motion check gates every powered stage.
- The last command is re-sent while the tool is blocked (a prompt, a fit): SafeCommandController would otherwise drop
  to a damped hold after 50 ms and a posed leg would fall. Commands stop (damped) only at the hanging pose.
- Every joint is planned and confirmed before anything moves; any abort, exception or Ctrl-C brings the leg back to
  where it hung, hips first, then the knee, before releasing.
- The push stays inside the controller's clamps: kp <= max_kp (40) plus a ramped feedforward <= max_command; a jog check
  before each joint; no-progress aborts; time budgets on every loop.
- Before the first powered command after every launch, every motor must be inside its calibration window and within
  its tolerance of where the leg hung when the calibration was written (`hang_rad`, in every frame, zeroed or relative):
  hips 8 / 8 / 5 deg, knee 40, ankles 30 (`leg_autocal.HANG_TOL_DEG`; friction leaves the knee and the feet anywhere
  in a wide band). This catches a reading that shifted at power-on (hip roll -125 deg, 2026-12-19), which the slider's
  Return to start would otherwise have driven "back".
- Nothing else may publish `/mit_controller/commands` (`leg_rom.require_sole_commander`), and every drive must be taking
  its commands (0x2001 read over SDO, `leg_soem.require_commands_reach_drives`).
- Before a relaunch (after a new calibration version is written) the leg goes back to where it hung, then the tool
  releases and leaves the ROS graph. Its CommandKeeper would otherwise re-send the last hold, in the OLD coordinates,
  into the new launch (review, 2026-12-19).
- Gravity holds (`leg_gravity.collect`) stop when a joint's torque is more than 10 Nm off the CAD gravity at its angle
  (blocked). `leg_gravity collect` runs only inside `leg_autocal` (its guards); standalone it refuses.
- Calibration windows never carry across frames or new zeros, and `legs.launch.py enable_motion:=true` refuses a
  motor with neither a zero nor a window. Unzeroed ankles are held at their measured position, never solved or posed.
- Gravity holds ramp between poses (0.2 rad/s), never step. Hip yaw's stop search is opt-in (its whole +/-48.5 deg range: check the cable wrap).

**Or the hand-held zero pose instead: `leg_autocal --side right --zeroing pose`** (`wisco_ethercat_ros2_hw/leg_autocal.py`). It runs the stages in
order and stops at the first problem, with a test-log entry at the end:

| Stage | Launch | What |
|---|---|---|
| preflight | feedback only | the leg's six motors live, all disabled, no faults, the launch's calibration known |
| directions | feedback only | by hand, no motion: move each hip/knee joint the way it says ("swing the foot FORWARD"); the encoder must see the URDF's positive direction (a flipped `direction` stops here) |
| pose_zero | feedback only | `leg_zero pose`, a new calibration version |
| reload | restart it | waits until the restarted launch has loaded that version |
| ankle_directions | feedback only | the same check for ankle pitch and roll, through the linkage |
| passive_rom | feedback only | move every joint to both stops; report vs URDF / design / soft limits |
| knee_stops | feedback only | knee seated on both stops (twice each): zero interpolated between the CAD stop angles; measured range vs CAD |
| hold | `enable_motion:=true` | hold the hanging pose at kp 10 Nm/rad for 3 s: enabled, no fault, tracking |
| zero_refine | `enable_motion:=true` | gravity zero-crossing: hip pitch / roll at ±2/4/6° around hanging, knee at 4..16° bent, both-side approach; fitted down the chain (hip first) against the CAD leg's gravity |
| zero_proposal | `enable_motion:=true` | per joint pose zero, refined zero, delta (flag > 0.5°), source (knee: two stops if their range matches CAD, else gravity; hip yaw: pose); a new calibration version only on a typed YES, then reload |
| powered_rom | `enable_motion:=true` | `leg_rom powered` on `--rom-joints` (default the knee), soft limits only |
| gravity | `enable_motion:=true` | static holds and the mass / COM fit: a proposal to review, nothing applied |

Each powered stage needs the operator to type YES, and they refuse to start without a passing `leg_soem scan` of that
leg in the last 24 h (PDO mapping, encoder, rated current; `~/.ros/wisco_legs_preflight.yaml`). Nothing moves
before the zeros exist (they come from the zero pose, held by hand), so no relative-coordinate mode is needed.
`--from powered` resumes at the powered stages; `--until passive_rom` stops before them. Stage results that a later run needs (knee
stops, gravity fits) are kept in `~/leg_logs/leg_autocal_<side>_state.yaml`, tagged with the calibration they were
measured under; the proposal refuses results from another calibration. Caveats of the gravity refinement
(`leg_zero_refine.py`): a constant torque offset (drive offset, cable drag) and an error in the CAD COM direction both
land in the refined zero, ~0.2 deg per 0.1 Nm on the hips but ~1 deg on the knee, which is why the knee prefers its two
stops.

**1. Zeroing by hand, `leg_zero`** (the alternative to the powered stop search above, which is the default). `pose`:
every motor is zeroed from the zero pose, held twice (re-placed in between, must repeat within 0.5 deg). With the foot flat the ankle motors read the cranks' zero-pose angles, so `pose` zeros
them too without the crank-stop angles. `stops` is the cross-check where a stop is reachable (knee, ankle cranks).
 (drives disabled; from `arm_stack/calib/stop_zero.py`'s hand-seated verify and `zero_from_hits`.)
- `stops`: each single-motor joint is seated by hand on one hard stop, twice (the readings must agree within
  0.25 deg); the zero puts the contact at `stop_reference_deg`, the CAD stops (open items: CAD range of motion). Each ankle MOTOR's crank is seated on its actuator stop (the ankleact-hardstop) and zeroed at the CAD crank
  angle, `mechanisms.*.crank_stops_rad` (Onshape; the prompt says which way to move the foot,
  `crank_stop_hint`). Zeroed motors read 0 with the crank where `linkage.json` draws it at the zero pose (foot flat), which is what
  ParallelLinkageController expects.
- `check`: the operator holds the foot flat in the jig, then against each ankle stop (pitch up/down, roll in/out).
  The motor readings go through `linkage.py` to pitch/roll and are compared with the known pose (1 deg tolerance).
  Poses where the motor/joint Jacobian is ill-conditioned (condition number > 8, crank and rod nearly in line) are
  flagged and skipped: there a small motor error is a large joint error.
- `fit`: if the check disagrees, least squares over the check poses for the two motor zeros and the two rod lengths;
  writes a new version with the corrected zeros and the fitted rods (ParallelLinkageController still reads
  `linkage.json`: copy fitted rods there only after review).

**2. Mass / COM, `leg_gravity`** (gantry, pelvis fixed, powered holds; from `arm_stack/calib/gravity.py`'s static
fit). Static torque is linear in each link's mass and first moment (Pinocchio regressor on `robot.urdf` with the
legs free). Each hold is approached from both sides so Coulomb friction cancels; ankle motor torques become joint
torques through J^T (`linkage.py`). The fit is a bounded ridge least squares toward the CAD prior
(`cad_legs_v2_inertials.json`, already in `robot.urdf`), with the weighed total (21.2 kg) as a constraint and each COM
kept within 50 mm of the CAD. On a fixed base single masses trade against first moments, so it is the torque
prediction that is tested (held-out poses, residual under 5% of peak gravity or 0.1 Nm). `fit` writes a proposal and a
review table (CHECK on > 20% mass or > 10 mm COM changes); only `apply` writes `masses.overrides`.

**3. Torque constants, `arm kt`** (bench rig, one actuator at a time): the existing bench flow,
`arm rig --arm bench01 --serial SN --model x8_150` then the kt stage. `bench01.yaml` has test masses for x4_36, x6_60
and now x8_150 (2/4/6 kg at 0.25 m). The result is stored per serial
(`robots/arm01/calibration/bench01/<serial>/`); copy the measured `kt_output_nm_per_a` into the legs' calibration
(`kt_output_nm_per_a` per motor, read by hardware_config.py) once every leg motor's serial is recorded in `legs.yaml`.

**4. Actuators, `pace.py`**: per-joint armature, friction, damping, encoder bias and delay from chirps on the gantry.
The ankles run the host joint-space PD sent as torque (ParallelLinkageController `command_mode: torque`), so `plan`
marks them `host_pd` (`--host-pd`, default the ankle pitch/roll joints, `--host-dt` 1 ms) and their segments are
replayed stepped: torque = clip(kp (q* - q) - kd qdot) every host tick, applied delay_s late, instead of the drive's
mode-5 law. The sim keeps the serial ankle (pitch and roll joints). Checked on synthetic logs (`test_pace.py`).

## Open items

- **Which line carries the waist and head?** This table puts only the 12 leg motors on the two lines (6 each). If the
  waist (torso_yaw, waist motors a/b) and the head are daisy-chained onto a leg line, add them to `legs.yaml` with that
  `master`.
- **Drive order on each line is assumed** to be hip_pitch, hip_roll, hip_yaw, knee, ankle_motor_a, ankle_motor_b.
  Confirm with `ethercat slaves -m N` and fix `bus_position`.
- **x8_150 torque constant**: rated current is now confirmed (17.6 A rms, 0x6075 = 24880 mA), but the datasheet is
  inconsistent on Kt: 2.97 Nm/Arms (used) gives 52 Nm at rated current, while its rated torque is 43 Nm (2.44 Nm/A).
  That is an 18 % question on every X8 torque: `arm kt` on the bench rig settles it. The encoder resolution is
  unconfirmed (see Phase 2).
- **Master numbering on the Pi**: the right leg is on IgH master 0 (`enP4p65s0`) today, while `legs.yaml` (and the
  launch) put right on master 1. The read-only tools take `--igh <master the Pi uses>` and `--side <leg>`, so they work
  as wired; move the cable (or swap MASTER0/1_DEVICE) before `legs.launch.py`.
- **The Pi has no internet**: `legs_calib.sh` runs `--igh` on the system python (numpy, scipy, pyyaml present);
  `--soem` needs pysoem from offline wheels (`setup --wheels DIR`).
- **Directions are all +1** until Phase 2 checks the signs.
- **Ankle motor ranges** in `urdf/legs.ros2_control.xacro` are the linkage's motor angles over the URDF ankle box,
  plus a margin. The real actuator stops are found in Phase 3/4.
- **Drive state across launch restarts** (the Pi, 2026-12-18, cause not known yet):
  - A feedback launch started right after a powered one left all six drives in operation enabled (0x0237) for 20+ s.
    Started with no launch running before it, the same feedback launch keeps them at 0x0250, as it should.
  - The first powered launch after a feedback launch twice left every drive at switch-on-disabled (0x0250). A second
    powered launch enabled them.
  - Workaround: stop the launch and wait about 3 s before starting the next one. Restart a powered launch once if the
    drives stay at 0x0250. The tools refuse either state with this advice.
  - Both launches write control word 0 every cycle (feedback), or step it 0x06 -> 0x07 -> 0x0F (powered), once the
    slave reports OP. So the open question is whether the drives are really in OP and taking the RxPDO in those
    cases. Read `ethercat slaves -m N` and the launch log's `STATE:` / `operational` lines while it happens.
- **A drive that ignores its commands** (the Pi, 2026-12-18). On a powered launch, a random drive (none on some
  launches, one or two on others) reports operation enabled with a full working counter, while its own 0x2000 /
  0x2001 / 0x6071 / 0x607A (read over SDO) stay at their startup values. The domain carries the right values every
  cycle. It ignores every MIT command: J1 sat at 0 deg with a 54 deg lead and 27 Nm feedforward. Its PDO, SM and
  watchdog setup match the working drives.
  - **Detection, in every powered tool:** under the controller's damped hold, each drive's 0x2001 (kd × 1000) must
    read its damping × 1000. `leg_soem.require_commands_reach_drives` does this read before anything is commanded
    (in leg_demo, the leg_autocal powered stages and leg_rom powered). Motor-to-drive mapping comes from
    `~/.ros/wisco_legs_launch.yaml`, which legs.launch.py writes.
  - **Leading hypothesis: DC SYNC0 phase.** The vendored `ec_master.cpp` (as upstream) sets each slave's SYNC0 shift
    to `interval - (CLOCK_MONOTONIC % interval)` at the moment that slave is configured. So every drive's SYNC0 lands
    at its own random phase of the 1 ms cycle on every launch, and the phase of the controller manager's loop is
    random too. A drive whose SYNC0 coincides with its frame's arrival, within the Pi's jitter, may reject the
    outputs and still stay in OP. That would match "random drive per launch, sometimes none".
  - **Timing data** (four powered launches, 2026-12-18):
    - The slaves reach OP one at a time, and several of them take 4.4-5.5 s each. The all-good launch had five of
      six fast (about 0.45 s).
    - In three of the four launches with a stuck drive, the stuck drive was one of the slow ones. Other slow ones
      came up fine.
    - Each drive steps 0x250 -> 0x237 within 10 ms of its OP, as the plugin should.
    - A step of about 5 s matches IgH's slave configuration as recalled, not yet checked against the source: it
      waits up to 5 s (EC_DC_SYNC_WAIT_MS) for the slave's DC system-time difference to settle, then warns "did not
      sync" and starts SYNC0 anyway. SYNC0 started on an unsynced clock may never fire, or fire at the wrong time, so
      the drive never latches its outputs. That would make a stuck drive a slow one only sometimes.
    - Checked against the kernel log of five launches: "Slave did not sync after 5000 ms" occurs, but it does not
      predict the stuck drive. Some drives that warned worked; some that got stuck never warned, though their OP
      steps took about 4.4 s, just under the wait. Slave 0 warns on almost every launch. So DC settling is slow on
      this line, but the warning is not the trigger.
    - Still open: the per-slave SYNC0 phase (the random shift above). Discriminator: the `dc_sync:=false` run below.
      If DC stays in use, read every slave during a stuck launch and compare stuck against working: SYNC0 start
      time 0x0990, system-time difference 0x092C, DC activation 0x0981 (`ethercat reg_read`), and over SDO 0x1C32
      subs 0x01 (sync mode), 0x0B (SM events missed), 0x0C (cycle time too small) and 0x20 (sync error).
  - **Test:** `legs.launch.py ... dc_sync:=false` runs the ESI's SM-synchron mode (no SYNC0; outputs taken when
    the frame arrives). If ten powered launches in a row all pass the 0x2001 check, make that the legs' default.
    If not, compare each drive's SYNC0 start time (`ethercat reg_read -p K 0x0990 8`) against which drive ignores.
- **A `/joint_states stale for 0.8 s`** stopped leg_slider once (2026-12-18) with no EtherCAT warning in the kernel
  log: RosBackend's staleness check fired on something other than the bus. Candidates: the joint_state_broadcaster's
  non-RT publisher thread starved, or DDS; launching under `taskset -c 4-7` puts the executor and DDS threads on the
  isolated cores next to the RT thread (`tools/pi/README.md`). Look at it next session (`ros2 topic hz /joint_states`
  against CPU load).
- **Stopping on bus loss** means the hardware deactivates: the masters stop sending frames, and every drive on both
  lines faults through its SM watchdog (100 ms, guessed) and drops torque. The legs go limp, so they must hang on the
  gantry until a hold-on-loss behaviour is decided.
- **Design ranges** (from the user, 2026-12-18, Legs V2 assembly) are kept as `design_range_deg` in `legs.yaml`. The ROM
  report checks measured ranges against these too. Hip pitch ±160°, hip roll 160° out / 35° in, hip yaw ±158°, knee
  160° bend / 5° forward and ankle roll ±15° all match `robot.urdf`. **Ankle pitch differs:** the design is 45° up /
  35° down, but the URDF lower limit is -0.546 rad (31.3° down), the linkage's reach in `model/ankle_linkage.json`.
  Passive ROM decides which one is right. Sign convention (pitch up = +) is to be confirmed in Phase 2. The 2026-12-18 right-leg hand sweep measured hip pitch at about
  182 deg and hip yaw at about 101 deg, against the design's 320 and 316. Those readings were taken during EtherCAT
  dropouts, so confirm them on a clean link before changing `DESIGN_RANGE_DEG`.
- **CAD range of motion** (2026-12-19). Two sources: `tools/cad_rom_sweep.py` on `robot.urdf`'s visual meshes
  (`reports/cad_rom_both.json`), and an Onshape check of every leg joint in the current "Legs V2 Full Assembly"
  (tangential-face sweep about each revolute mate's axis, CAD pose = zero, +/-1 deg). Onshape wins wherever it differs
  (`make_leg_table.ONSHAPE_STOPS`): `robot.urdf`'s meshes predate it and lack the J3 Hardstop and the printed casings.
  In `legs.yaml` as `cad_range_deg`, and as the stop angles leg_zero and the stop search use (`stop_reference_deg`):

  | joint | right | left | limited by | source |
  |---|---|---|---|---|
  | hip pitch | -124.8 .. +45.1 | -45.0 .. +124.8 | the J1 Spacer lug in the J1 Outer Plate slot (r 35 mm), 170 deg of travel; the same part rotated, not mirrored, left / right | meshes; Onshape within 0.5 deg |
  | hip roll | -16.8 .. +162.0 (assumed) | -16.8 .. +162.0 | out (+): the J2 hardstop (r 42); in: the upper-thigh casing on the hip block casing (r 77) | Onshape, robot-left; right assumed mirrored |
  | hip yaw | -48.5 .. +48.5 | -48.5 .. +48.5 | the J3 Spacer lobe runs under the J3 Hardstop's arcs (0.7 mm clear) and stops on the end tabs | Onshape, both |
  | knee | -3.7 .. +157.6 | -3.7 .. +157.6 | hyperextension: Top Shin Brackets on the R-F / R-R-J4 Hardstops (r 38-41); flexion: the shin casings on the lower thigh casing (r 70), the J4 Hardstops at 159.6 | Onshape, both |
  | ankle pitch | -26.0 .. +44.8 | (artifact) | link contact only (the URDF has no rods); the real range is the linkage's and the crank stops' | meshes |
  | ankle roll | -11.8 .. +11.1 | (artifact) | link contact only | meshes |

  - **Printed casings are hit before the metal hardstops** in five places: hip roll inward (-16.8), knee flexion
    (157.6, the J4 hardstops at 159.6), the left ankle's crank b + end (+70.3, its hardstop at +73.8), the right
    ankle's crank a - end (-65.5, its hardstop at -72.6), and maybe hip pitch (below). Neither ankle motor is zeroed on
    a casing end. The table's stop angles there are casing contacts. A stop search presses the shell (gravity + 5 Nm,
    up to ~19 Nm): watch the casings, and stop the search if a shell flexes or cracks.
  - **Hip pitch FLAG**: the hip block's Front/Back Casing faces may meet the J1 Spacer lug at +/-72.5 deg (r 34, at the
    casing's outer edge), before the slot: left -44.5 .. +72.5, right -72.5 .. +44.5 if the shells really reach there.
    Unconfirmed: check by eye. The right leg flexes only ~45 deg forward (same stop part, rotated, not mirrored).
    Not yet confirmed on hardware either: check that the right hip pitch stops about 45 deg forward.
  - **The URDF's +/-160 deg hip pitch is physically impossible** per the CAD (-125..+45 right, -45..+125 left; hip yaw
    +/-48.5, not +/-158). `robot.urdf` and `robot_numbers.yaml` keep their limits for now: training and sim use them,
    so changing them is a separate decision for the user.
  - **The other leg**: hip roll inward meets the other leg's foot (standing at zero) at about -17.6 deg, 0.8 deg past
    its own (casing) stop at -16.8. With both legs on the rig, keep the other leg clear. `leg_stop_search.plan` notes
    it.
  - The 2026-12-18 hand sweep read hip yaw -40.4 .. +61.3 deg from hanging (101.7 deg span): fits the 97 deg CAD span
    to within the hand sweep's accuracy (taken during EtherCAT dropouts).
  - Hip yaw's stop search stays opt-in (`--stop-joints ... hip_yaw`): it turns the leg through its whole +/-48.5 deg
    range and up to about 15 deg past the first stop it meets, so check the cable wrap first.
  - The left ankle's meshes overlap the shank differently at zero, so its +/-2..9 deg mesh result is a model artifact:
    left out of the table. The linkage and the crank stops set the real ankle range (below).
  - **Ankle crank stops** (Onshape, 2026-12-19, both shins; `make_leg_table.CRANK_STOPS` -> `mechanisms.*`). In
    `linkage.json`'s crank frame (right-hand about `axis_dir` (-1, 0, 0), 0 = the crank ball as it draws it): the
    crank's offset in the CAD (its feet are parked ~32 deg toe-down: robot-left pitch -31.9 / roll -4.1, robot-right
    -32.6 / -9.2) plus a tangential-face sweep from there; +/-1 deg plus ~+/-1 deg for the ball direction.

    | crank | range (deg) | ends | zeroed on (the foot pose that reaches it first) |
    |---|---|---|---|
    | left a (upper X4) | -46.8 .. +83.4 | both on the U-ankleact-hardstop | -46.8: toe down ~26, outer edge up ~19 |
    | left b (lower X4) | -69.8 .. +70.3 | - L-ankleact-hardstop; **+ the R Shin Casing** (hardstop at +73.8) | -69.8: toe up ~46, outer edge up ~10 |
    | right a (upper) | -65.5 .. +71.5 | + the Left leg bottom hardstop; **- the R Shin Casing** (hardstop at -72.6) | +71.5: toe down ~25, outer edge up ~20 |
    | right b (lower) | -83.4 .. +46.6 | both on the Left leg top hardstop | -83.4: toe down ~32, inner edge up ~14 |

    Each motor is zeroed on the metal end nearest the flat foot (+ roll = outer edge up on both legs). The upper crank's
    toe-down end sets the ankle's toe-down limit (about -31 deg at roll 0, as the URDF says).
    **`linkage.json` against the CAD**: at the CAD's foot pose the model puts crank a 4.3 deg and crank b 0.9-1.5 deg off
    the measured crank angles, on both legs (equivalently, the CAD's crank angles solve to a foot 1-1.5 deg off in
    pitch and 3.4-3.8 deg off in roll). The motor zeros don't depend on that (the stops are measured from the drawn ball
    direction), but pitch / roll computed through `linkage.py` may be a few degrees off: run `leg_zero check` (flat
    jig + ankle stops), and `fit` (motor zeros and rod lengths) if it disagrees.
    Onshape, foot vs shin only (rods and screws left out), robot-left from flat: pitch -81.0 .. +59.1, outside the
    design 35 / 45: informational.
