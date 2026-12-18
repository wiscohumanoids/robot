# wisco_ethercat_ros2_hw

Hardware interface and control stack for **arm01**, WiscoHumanoids' 7-DOF test arm: MyActuator RMD-X
drives on EtherCAT, `ros2_control`, one real-time `ArmController`, the `arm` command line for
motion, calibration and logging, and a simulated arm that runs the same code without hardware.
It also carries the humanoid's joint controllers (`JointTargetController`, `ParallelLinkageController`,
`ChainedJointStateBroadcaster`, §17) and the mock EtherCAT drives the simulated robot runs on (§13).

It runs on the **RK3588 (Rockchip)**, the robot's real-time computer; the central computer (**Jetson Thor
or Jetson Orin NX**) sends it targets over ROS 2 and is never inside the real-time loop. The bus driver is
ICube's `ethercat_driver_ros2` with our patches, vendored in `ros2_ws/src/ethercat_driver_ros2/`, on the
IgH EtherCAT master; neither is built in the development container. Bringing up the RK3588 board:
[`infra/rk3588/arm01_bringup.md`](../../../infra/rk3588/arm01_bringup.md).

arm01's model, joint configs, calibration store and payloads are in
[`robots/arm01/`](../../../robots/arm01/README.md) (the `arm01_description` package); bus-level files
(actuator models, PDO template, the bench's joint table) stay in this package's `config/`.

Demos: [1](https://drive.google.com/file/d/1t2eEQImacynxiRTeHf_oAAU96mAUvgAz/view),
[2](https://drive.google.com/file/d/1zwNxs48vFlNf9jD_jDFN_XyyGplYSpis/view).
What comes next, phase by phase, is in [ROADMAP.md](../../../robots/arm01/ROADMAP.md).

**Status (2026-12-04)**
- arm01 runs on real hardware from the dev laptop: 7 drives, no gripper (the PLA rod is on the J7
  flange), 1 kHz, every command in drive MIT mode (mode 5).
- Newest calibration: v26 (2026-12-01, J2 zero corrected). A launch without `calib_version` loads it.
- Target: the RK3588 (Orange Pi 5 Plus, PREEMPT_RT) as the real-time EtherCAT master at 1 kHz, with
  the central computer (laptop now, Jetson later) sending targets over DDS. Not run there yet.
- `arm node` (one owner and supervisor for the arm) is built and passes its acceptance test against a
  stand-in controller. **Not yet run on the arm.**

**Contents**

1. [Quick start](#1-quick-start)
2. [How it works](#2-how-it-works)
3. [Launches](#3-launches)
4. [arm node](#4-arm-node)
5. [Moving the arm](#5-moving-the-arm)
6. [Compliant and hand-guided](#6-compliant-and-hand-guided)
7. [Streaming from another program](#7-streaming-from-another-program)
8. [Watching without moving](#8-watching-without-moving)
9. [Calibration](#9-calibration)
10. [Single-joint bench](#10-single-joint-bench)
11. [Real-time setup](#11-real-time-setup)
12. [Hardware facts and assumptions](#12-hardware-facts-and-assumptions)
13. [Tests and simulation](#13-tests-and-simulation)
14. [Open items](#14-open-items)
15. [Which one do I want?](#15-which-one-do-i-want)
16. [Debugging](#16-debugging)
17. [Humanoid joint controllers](#17-humanoid-joint-controllers)
18. [Motion capture](#18-motion-capture)

---

## 1. Quick start

Needs ROS 2 Jazzy, the IgH EtherCAT master, and the vendored `ethercat_driver_ros2` in
`ros2_ws/src/` (it passes the target position through in mode 5; upstream does not, and MIT then does nothing).

```bash
cd ~/robot/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to wisco_ethercat_ros2_hw && source install/setup.bash   # rebuild after C++ changes

ros2 launch wisco_ethercat_ros2_hw arm01.launch.py use_mock_hardware:=true   # no drives
ros2 launch wisco_ethercat_ros2_hw arm01.launch.py                           # real arm: MIT, motors on, rest, hold
ros2 launch wisco_ethercat_ros2_hw arm01.launch.py enable_motion:=false      # feedback only, drives disabled
ros2 launch wisco_ethercat_ros2_hw arm01.launch.py mit:=false                # CSP session: bring-up, stop searches
```

In this README `arm ...` is short for `ros2 run wisco_ethercat_ros2_hw arm ...` (or
`python3 -m arm_stack.cli ...` from the package folder). Every `arm` command takes `--sim` to run on
the simulated arm instead. With a symlink install, new calibration files and Python changes need no
rebuild; restart the launch to load a new calibration.

One-time setup so the launch runs without sudo, plus real-time limits for your user:

```bash
echo 'KERNEL=="EtherCAT[0-9]*", MODE="0666"' | sudo tee /etc/udev/rules.d/99-ethercat.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
# /etc/security/limits.conf: rtprio and memlock for your user (see §11)
```

rviz2 is handy for watching the joint states live.

---

## 2. How it works

### One control law

Every joint runs one law, computed by the drive in MIT mode (CiA402 mode 5):

```
tau = kp (q* - q) + kd (qd* - qd) + gravity(q, payload) + friction(qd*, load) + tau_ff
```

Float, impedance, gotos, holds and rest are not separate modes. They are this law with different
targets and gains: float is kp = 0, a stiff move is a high kp, a hold is a fixed q*. Everything that
moves the arm (`arm` commands, IK, teleop, a policy) sends targets into the same `ArmController`.

```
 policy / teleop / IK                ┐
 arm goto, rest, joint-test, float … ├─> arm node ─> ArmController ─> drives in mode 5
                                     ┘   (owner,     (soft limits, keep-outs, rate limit,
                                          trips,      torque budget, gravity + payload +
                                          log)        friction feedforward, hold on the last target)
```

Rules:
- **One drive mode per launch, nothing switches at runtime.** MIT (`mit:=true`, the default) is the
  product stack. CSP (`mit:=false`) is kept for bring-up and calibration only.
- **No per-feature models or knobs.** One gravity/payload model, one friction model, one set of
  per-joint kp/kd, shared by everything. A setting tuned for one feature either becomes part of the
  shared law or stays a bring-up tool.
- **CSP drive gains (0x2002-0x2008) are not a fix.** In MIT the stiffness is our kp/kd. Every drive
  runs its factory loop gains.
- **Test features together, under load, in an MIT session.**

### The two sessions

| | MIT session (`mit:=true`, default) | CSP session (`mit:=false`) |
|---|---|---|
| For | Everything: the product stack | Bring-up, calibration, stop searches |
| Drive mode | 5 (PVT/MIT) for the whole session | 8 (CSP) for the whole session |
| Commands without gains ("Mode P": goto, rest, joint-test, `~/joint_position`) | config `gains` per joint | CSP target, gravity/friction feedforward in 0x60B2, velocity ff in 0x60B1 |
| Commands with gains ("Mode T": float, impedance, `--mode T`, `~/joint_torque`) | their own kp/kd | Refused (there is no CST any more) |
| Torque cap | fixed SDO `max_torque_permille` (0x1601 has no 0x6072) | per-cycle 0x6072 |
| Refused | stop searches (`arm limits`, `--stop-zero`), relative references | |

**MIT handoff, once per launch:** the drives start in CSP by SDO, so an enabled drive holds before the
controller is active. At activation each drive is asked for mode 5; until it shows 5 (about 140 ms) it
keeps its last target, then its gains ramp in over 0.1 s.

**Gains** (`gains:` per joint in `robots/arm01/config/arm01.yaml`, 2026-12-02): J1/J2 kp 60, kd 6; J3/J4 60 / 2;
J5 100 / 3.3; J6/J7 60 / 2 (Nm/rad, Nm·s/rad, output side). Lower kp left J3–J5 stuck at stroke starts
(breakaway friction); kd 2 let J1/J2 ring at about 1 Hz with the 5 lb load.

**Friction feedforward:** (coulomb + coulomb_per_nm_gravity × |g|) × tanh(v / 0.02) + viscous × v, from the
calibration's `friction:` block, with v the target velocity, so a hold gets none. The |g| term is gearbox
friction growing with load. **Breakaway** (`breakaway_nm` per joint) is pushed only while a joint sits behind
a moving target, full at 0.15° of lead, off in holds and mid-stroke.

**Torque budget (MIT):** a command's torque clamp bounds the feedforward and leaves the spring at most
clamp − |feedforward|. Without a clamp (gotos, streams, the hold) `csp_torque_margin_nm` is the spring's
budget. q* stays within budget / kp of the joint, so a blocked joint pushes with at most that and its target
gives way instead of winding up. Targets are rate-limited at `rt_max_vel_rad_s`, so a jump in a stream never
reaches a drive.

### Safety, everywhere in the arm

- No command for 50 ms: hold. MIT: the last target, config gains, gravity feedforward. CSP: the current pose with gravity feedforward.
- A drive leaves OPERATION_ENABLED (fault, quick stop): the whole arm holds; the dropped joint's hold follows it.
- Soft limits, keep-out zones, velocity and torque clamps are enforced in the RT loop, whatever sent the command. In MIT, targets are clamped inside the soft limits, so past a limit the spring pulls the joint back.
- Ctrl-C in any `arm` command rests the arm; a second Ctrl-C holds where it is.
- **Hard pulls against a CSP hold** can trip every drive at once (likely regen on the drive supply): all drop off the bus and the arm goes limp. Restore power, stop the dead launch, relaunch.
- The bench `SafeCommandController` (velocity, effort, MIT bench modes) rejects stale or NaN commands (velocity 0, or damping only in effort mode), clamps magnitudes, scales motion toward a soft limit down to zero at the limit, and damps outward motion past it. The pure functions are in `include/wisco_ethercat_ros2_hw/safety_logic.hpp`, unit-tested.

### Drive modes used

| Mode | Name | Who computes torque | Used by |
|---|---|---|---|
| 5 | PVT / MIT | Drive: kp·Δp + kd·Δv + τ_ff with our q*, qd*, kp, kd, τ_ff | The arm (MIT session), bench `mit` |
| 8 | CSP | Drive's position loop, our feedforward in 0x60B2 | The arm (CSP session) |
| 10 | CST | Us, τ in 0x6071 | Bench `effort` only |
| 9 | CSV | Drive's velocity loop | Bench `velocity`, `bringup_check.py` |
| 1 | PP | Drive plans a trapezoidal move | `pp_test` only |

### Layers

| Layer | Owns | Language and rate |
|---|---|---|
| `ArmController` (`src/arm_controller.cpp`, `include/.../arm_law.hpp`) | the law, gravity (Pinocchio, from `robot_description` plus the calibration) and friction ff, soft limits, keep-outs, rate limit, torque budget, the 50 ms watchdog | C++, ros2_control, 1 kHz |
| `arm node` (`arm_stack/hw/arm_node.py`) | who commands the arm, trips, fault recovery, the startup rest, the session log | Python, paced thread at 1 kHz |
| `arm` CLI (`arm_stack/cli.py`) | one command per task; procedures stream through the node | Python, short-lived |

### One joint table

Everything that depends on the wiring is generated at launch:

- **Joint config** (`robots/arm01/config/arm01.yaml` for the arm, `config/joints.yaml` for the bench): one row per drive with URDF joint name, `bus_position` (0 = first drive after the master), `model`, `direction` (±1), limits, gains and friction settings, plus `control_mode`.
- **`config/actuator_models.yaml`**: encoder counts, torque scale, peak and rated torque and speed, bring-up limits, the 0x6072 cap, vendor id and DC sync, per model.
- **Calibration** (`robots/arm01/calibration/arm01/<date>_v<N>.yaml` for the arm, `config/calibration.yaml` for the bench): zero offsets (joint angle = direction × encoder − offset, folded into the PDO scale factors since the drives have no home-offset object), limits, gravity, friction and validation results.

From these the launch writes, into a temp directory removed on shutdown: one slave config per drive (from `config/drive_pdo_template.yaml`), the hardware manifest the xacro reads for the `ros2_control` block, and the controller parameters. The table is checked first: unknown joints or models, duplicate or non-contiguous bus positions, bad directions and calibration entries for unknown joints stop the launch. URDF joints not in the table run on mock hardware (state only), so `/joint_states` always covers the whole robot. **Adding or moving a drive** is one row, then the bring-up check (§10).

### Package layout

| Path | What |
|---|---|
| `src/arm_controller.cpp`, `include/wisco_ethercat_ros2_hw/arm_controller.hpp`, `arm_law.hpp` | The RT arm controller. `~/command` and `~/state` layouts are in the header. |
| `src/safe_command_controller.cpp`, `safety_logic.hpp` | Bench command controller |
| `src/current_sensor_node.cpp`, `src/ads7128.hpp` | Current sensor readout (§12) |
| `src/pp_test*` | Standalone profile-position test (§10) |
| `launch/arm01.launch.py`, `launch/test_bench.launch.py` | The two launches |
| `robots/arm01/config/` | `arm01.yaml` (the arm), `arm01_show.yaml` (show poses, gripper stops), `bench01.yaml` (single-joint rig) |
| `robots/arm01/calibration/<arm>/` | Calibration versions, append-only, written by the stages. Never edit by hand. |
| `robots/arm01/payloads/<arm>/` | Loads measured by `arm payload` |
| `robots/arm01/urdf/`, `meshes/`, `cad/` | The CAD team's export converted by `robots/arm01/cad/import_full_assembly.py` (the ledger at the top lists every frame convention; regenerate, don't hand-edit), `arm01.ros2_control.xacro`, meshes |
| `src/joint_target_controller.cpp`, `src/parallel_linkage_controller.cpp`, `src/joint_state_broadcaster.cpp` | The humanoid's joint controllers (§17) |
| `include/wisco_ethercat_ros2_hw/mock/`, `src/mock/` | Simulated RMD-X drives and CiA 402 master, for the tests and `hsim_mujoco_plugins` (§13) |
| `config/actuator_models.yaml`, `drive_pdo_template.yaml`, `joints.yaml`, `calibration.yaml` | Bus-level files; the bench's joint table and calibration |
| `config/wisco_joint_targets.yaml`, `wisco_parallel_joints.yaml` | Wisco V1's non-arm joints (§17) |
| `arm_stack/` | Python: `calib/` (stages), `control/` (the law in Python, trajectories, float, impedance, goto), `hw/` (`ArmClient` API, `ros_client.py`, `arm_node.py`, `guard.py`), `sim/` (sim arm with injectable errors), `model/` (Pinocchio model, IK), `pace/`, `log/` (MCAP recorder, exports), `cli.py` |
| `scripts/` | `arm` entry point, bench and telemetry scripts |
| `tools/` | Offline analysis, the disabled Isaac backend |
| `test/` | gtest, pytest, mock EtherCAT, arm node acceptance (§13) |

---

## 3. Launches

### arm01

```bash
ros2 launch wisco_ethercat_ros2_hw arm01.launch.py
```

Brings up EtherCAT, `joint_state_broadcaster` and the `ArmController` at 1 kHz with the newest calibration.
With motion enabled it starts `arm node`, which moves to the hanging rest pose and holds.

| Argument | Default | Effect |
|---|---|---|
| `enable_motion` | `true` | Enable the drives and hold. `false`: feedback only (first-time commissioning) |
| `mit` | `true` | MIT session; `false`: CSP session (§2) |
| `go_to_rest` | `true` | With motion enabled, move to rest first |
| `arm_node` | `true` | Start `arm node` (§4). `false`: the old separate `arm rest` + `arm guard` |
| `trip_deg` | `5.0` | arm node: a joint this far behind its target for 0.1 s trips |
| `calib_version` | newest | Load version N (e.g. `calib_version:=18`). Give every `arm` command in that session `--calib-version N` too: a command whose calibration differs from the controller's refuses to run. |
| `calibration_file` | newest | Load a specific file |
| `use_mock_hardware` | `false` | No bus (mock_components). Starts no arm node. |
| `update_rate` | `1000` | Controller rate and EtherCAT cycle (matches `bus.cycle_us: 1000`). 1 kHz runs clean on the Rockchip; the earlier RMD-X RxPDO dropouts at 1 kHz (2026-11-24) were on the laptop. |
| `joint_state_rate` | `50` | `/joint_states` rate |
| `command_timeout` | `0.05` | Seconds without a command before the hold |

**Current hardware (since 2026-11-28): 7 drives, no gripper.** The temporary gripper (an X4-10 at bus
position 7) is off and the PLA rod is back on J7. The `gripper:` block in `arm01.yaml` is commented out,
so the launch expects 7 drives and the gripper joint is mocked. To put it back, uncomment the block and
re-stamp `joint_config_hash` in the calibrations you use. The gripper then gets its own
`gripper_controller` (parallel gripper action, grip force = its fixed 0x6072 cap) and `arm rest` parks it
5° short of its closed stop.

### test_bench

```bash
ros2 launch wisco_ethercat_ros2_hw test_bench.launch.py control_mode:=velocity
```

The generic joint table, for one or a few drives. See §10.

---

## 4. arm node

`arm_stack/hw/arm_node.py`, started by the launch when motion is enabled. It is the one program that
owns the arm. The `arm` commands work as before, through it.

- **One owner at a time.** An `arm` command takes the arm (a lease) on its first motion command and gives it back when it exits. A second command that wants the arm is refused with who holds it: `arm: The arm is busy: "arm goto" (pid 122142) holds it, for 5 s. Stop it first (Ctrl-C), or wait.` Read-only commands (`arm torques`, `arm status`) need no lease.
- **A client that dies** (no heartbeat for 1 s) loses the lease and the arm holds where it is.
- **Trips.** A joint more than `trip_deg` (5°) behind its target for 0.1 s trips. Checked: `~/goto` paths (goto, rest, show) against the controller's per-cycle reference, and Mode P streams with kp ≥ 5. Not checked: Mode T and kp < 5 (float, impedance, torque streams), targets past the soft limits (`arm limits` pushing into a stop on purpose), and the node's own rests. On a trip the node takes the arm back and holds with the RT clamps; the client exits with the reason (`arm node took the arm back: tripped: J4 elbow 5.59 deg behind its path target ...`). The next command clears it.
- **Drive faults** (what `arm guard` did): the controller holds the other joints and the faulted one goes limp. The node resets that drive once (`~/reset_faults`, only drives in FAULT), then rests with the RT clamps. If the drive is not back within 3 s, the other joints keep holding and the node stays in `fault`: support the arm, stop the launch, power-cycle the drives. A second fault within 60 s of a recovery is not reset again. The rest move does not check for obstacles.
- **Session log.** One MCAP per launch, `~/arm_logs/arm01_<date>_<time>_session.mcap`: every controller state at 1 kHz (with `q_target` and `tau_out`), every command sent or forwarded, and events (leases, refusals, gotos, trips, faults, rests). About 360 MB per hour (4× the old 250 Hz figure, not yet measured). Commands still write their own per-command sessions.
- **Status:** `ros2 topic echo /arm_node/status` (JSON, 10 Hz and on change): `state` (`starting`, `idle`, `busy`, `resting`, `tripped`, `fault`, `error`), the owner, last refusal and trip, and `bypass`: anything publishing straight to the controller (`orin_tester.py`, the streaming topics), which still works but is not supervised.
- Interfaces are plain topics under `/arm_node/` (`lease`, `command`, `goto`, `status`). `RosArmClient` takes the lease itself, so there is no separate client class.
- `arm guard` refuses to start next to the node.
- No-arm check of all of the above: stop the launch, then `python3 test/arm_node/acceptance.py` (stand-in controller, the real node and real `arm` commands, about 4 min, 13 checks).

**Still to build**, in order (each phase ends on the arm, bare then with 5 lb):

| Phase | Builds | Done when |
|---|---|---|
| 1–2 (built, arm test pending) | owner, lease, status, startup rest, session log; trips and fault recovery | Every `arm` command runs unchanged through the node; a second one is refused; a goto pushed into a held joint trips; a pulled drive recovers once and rests |
| 3. Native moves | `move` / `move_ee` actions; goto, rest, joint-test, show become thin clients | Same stutter table as today; Ctrl-C at any point holds, then rests |
| 4. Streams | `joint_stream`, `ee_stream` (IK via `IKTracker`), `acquire`; `orin_tester.py` moves to it. One acceleration feedforward (M(q*)·qdd* + payload) and one sticky payload for every source | A 100 Hz end-effector stream (scripted, then Quest) tracks and trips on a blocked joint |
| 5. Close the side doors | controller parameter `exclusive_source:=arm_node` | Only the node can move the arm in a normal launch; `arm_node:=false` keeps today's behaviour for bring-up |

Open questions: the Quest message (rate, deadman button) decides the `ee_stream` contract; whether a
policy keeps a raw torque option through a lease; a gripper action on the node when the gripper returns.

---

## 5. Moving the arm

These need a launch with motion enabled. They plan a min-jerk path, the controller runs it, and the arm
keeps holding the goal afterward. Ctrl-C stops and rests; a second Ctrl-C, or `--no-rest`, holds.
Per the roadmap, Cartesian paths and the show/wave demos are frozen: they keep working but get no new features.

| Command | What |
|---|---|
| `arm rest` | Slow move (0.25 rad/s) to the hanging rest: J1 +90°, all others 0, kept 3° inside the soft limits. The launch runs it at startup. |
| `arm goto J1..J7` | Joint angles in degrees. `--speed` (rad/s, default 0.25). Rejected past a soft limit or in a keep-out. A straight line that would cut the J1/J2 keep-out goes round its corner via a waypoint 3° clear (printed as `via …`); `arm rest` does the same. |
| `arm goto-xyz X Y Z` | tool0 position (m, base frame). IK seeded from the current pose; tries the wrist locked, then wrist locked with the elbow seeded off its stop, then the whole arm, and takes the first legal answer. tool0 is still the old peg tip 16 cm off J7's axis, so J7 moves it a lot. |
| `arm goto-pose X Y Z R P Y` | Position and orientation (fixed-axis RPY, R = Rz·Ry·Rx). No numbers: prints the current pose. No keep-out fallback. Ambiguous near pitch ±90°. |
| `arm wave` | Raise the hand and rock the elbow (`--waves`, `--swing-s`), one goto path, then rest |
| `arm show` | The wishbone demo (needs the gripper). `--gripper-stops`, `--save-pose reach/wave`, `--show-scale F`. Poses are in `arm_stack/control/show.py` and `arm01_show.yaml`. |

IK refuses goals off by more than 1 mm / 0.5°, past a soft limit or in a keep-out. Paths are joint-interpolated,
so the tool does not move in a straight line.

**`--mode T`** (goto, goto-xyz, goto-pose; MIT launch) moves along the impedance min-jerk path with the impedance
spring (`--kp-scale`/`--kd-scale`), springs at the goal for `--duration` (1 s), then holds with the config gains. It lands
within the friction band (about (friction + gravity error) / kp: 1–1.5° on J3/J4), so less exact than a plain
goto. A joint more than 5° short exits 1, so a `&&` chain stops.

**Shared options** on goto, goto-xyz, goto-pose, rest, joint-test and show:
- `--payload KG@x,y,z` (a point mass in the tool0 frame, sticky; `0` clears) or `--payload NAME` (a load from `arm payload`). The 5 lb on the rod: `--payload 5lb` (measured 2026-12-01: 2.27 kg, COM 10 cm back from tool0); older runs used the estimate `2.27@0,0,-0.048`.
- Torque clamps: the RT limits (`rt_max_torque_nm`, 90 % of drive peak: J1/J2 54, J3–J5 30.6, J6/J7 9 Nm) by default since 2026-12-04, and the rest move keeps gravity feedforward. `--procedure-clamp` uses the low procedure limits (`max_torque_nm`) instead, for a bare arm only. `--rt-clamp` is still accepted and changes nothing. 90 % of peak is not a continuous rating: the motors heat on a long hold.

### Joint test and heavy-load runs

```bash
arm joint-test [J1 J2 ...]
```

From the held pose, each joint in turn jogs +A, −A and back while the others hold. It trips on a tracking
error over 2°, another joint moving over 1°, or a speed over 2 × peak + 0.2 rad/s (speed from the measured
position over 30 ms; the drive's speed reading spikes during gearbox stick-slip). Ends holding.

| Option | Effect |
|---|---|
| `--amp-deg A` | Jog amplitude (default 5°) |
| `--rom-frac F` | Sweep F of the soft-limit range, centred on the pose; replaces `--amp-deg` |
| `--speed V` | Peak speed, rad/s (default 0.2) |
| `--side pos\|neg` | One side only |
| `--trip-deg D` | Trip thresholds |
| `--keep-going` | Trips become notes; still stops past 10°, or at the hard speed limits |
| `--yes` | No Enter between joints |

5 lb load test from a level lateral raise (older notes used J2 95 to make up for the J2 zero error that v26 fixed):

```bash
A="--payload 5lb"
arm goto 90 90 0 0 0 0 0 $A --speed 0.3 && sleep 3 && \
  arm joint-test J1 J2 J3 J4 J5 J6 J7 $A --rom-frac 0.5 --speed 1.0 --keep-going --yes
arm rest $A
```

With `--procedure-clamp` the procedure limits (J2 12 Nm, J6 2.5 Nm) are below what 5 lb needs at full reach
(J2 ~16, J6 ~3.1 Nm). Results so far (2026-11-28 to 12-02): J6 needs more than 4 Nm to move the load; J7 gave
1–9° when other joints changed its load and stopped delivering more than ~2 Nm after long runs (cause unknown,
possibly thermal derating); J5 sticks ~100 ms (≤ 0.6°) at each stroke start (static 1.3–1.7 Nm vs 0.3–0.6 moving).

---

## 6. Compliant and hand-guided

These send their own gains, so you can push the arm. They need an MIT launch and a non-relative calibration.
They end at rest unless `--no-rest`.

### `arm float`: teach / hand-guide

kp = 0: the arm floats in gravity comp. Per joint: τ = g(q) + Coulomb help (deadband 0.02 rad/s, smoothstep
ramp; gain < 1, so a joint let go always stops) − damping·qd + spring walls from 10° inside the soft limits.
Any joint above 0.5 × max velocity latches strong damping until all are below 0.25 × for 0.2 s.

| Option | Effect |
|---|---|
| `--lock J,..` | Hold these joints stiff |
| `--friction-gain G` | Coulomb help fraction < 1 (default: joint config `float_friction_gain`, 0.55 on arm01, J3 0.35) |
| `--damping D` | Viscous damping, Nm·s/rad (default `float_damping`: 0.3, J5 0.6) |
| `--payload`, `--duration S` | As above |
| `--record [PATH]` | Log every cycle to MCAP (kinesthetic teaching) |

Float depends entirely on the gravity model: a model error shows up as drift.

### `arm impedance`: spring around a pose

```bash
arm impedance                                   # spring about the current pose
arm impedance 90 10 0 30 0 0 0 --kp-scale 1.5   # min-jerk to the goal, spring there
```

It streams setpoints into the same law: kp, kd = `--kp-scale` / `--kd-scale` × config gains (caps 2.5 / 1.5).
The anchor stays within `--spring-fraction` (default 1.0) × clamp / kp of the measured angle, so a hard push
makes the joint yield and a released push does not snap back. When held back, the anchor never leads by more
than that, and the run ends where the arm is when its time runs out. Checked on arm01 in MIT (2026-11-27):
pushed 6–17° and released, it returned to within ~1°; hands-off it settles 0.1–1.1° off. Joint space only.

`arm float` and `arm impedance` still add their own friction help instead of the shared load-dependent model
(open item, §14).

---

## 7. Streaming from another program

For the Jetson, a policy or teleop. Topics on `/arm_controller/`. **Stream at ≥ 50 Hz** (100+ better):
a 50 ms gap makes the arm hold. The newest message on any of these wins.

These go straight to the controller, around `arm node`: no lease and no trips, and an `arm` command running
at the same time fights them. Supervised streams are arm node phase 4.

| Topic | Type | Mode | Contents |
|---|---|---|---|
| `~/joint_position` | `sensor_msgs/JointState` | P | position (required), velocity (optional ff, extrapolated), effort (optional extra ff). Gravity and friction are added. |
| `~/joint_torque` | `sensor_msgs/JointState` | T | effort per joint; all zeros floats the arm (gravity and friction added unless `torque_compensation:=false`). Optional position adds a config kp/kd hold. |
| `~/goto` | `Float64MultiArray` | P | `[max_speed, q[n]]`, or waypoints `[s1, q1[n], s2, q2[n], ...]` as one path |
| `~/command` | `Float64MultiArray` | P or T | Low level: `[mode (0 P, 1 T), flags, friction_ff_gain, q[n], qd[n], kp[n], kd[n], tau_ff[n], torque_clamp[n]]`, NaN = unset, optional `[kg, x, y, z]` payload |
| `~/joint_state` | out | | position, velocity, measured torque every cycle |
| `~/state` | out | | `[t, mode, fallback, limit_hit, clamped, q, qd, tau_meas, tau_out, q_target, status, mode shown, kp, kd, 0x607A, 0x6071, 0x6072 cap (Nm), 0x60B2 offset (Nm)]` |

The payload block rides on a command, is kept by the controller (added to tool0's parent link, used in every
mode and the watchdog hold), and is cleared by kg = 0.

**`orin_tester.py`** drives this API by hand (`ros2 run wisco_ethercat_ros2_hw orin_tester.py --rate 100 --speed 20 --max-torque 3`):
`p a1..a7` / `p J a` move (deg, min-jerk), `t J n [S]` torque pulse and `tc J n` continuous torque (MIT launch),
`speed`, `s` state, `hold`, `rest`, `q` quit. Everything is capped at `--max-torque`.

---

## 8. Watching without moving

| Command | Needs | What you get |
|---|---|---|
| `arm status` | nothing | Active calibration version, relative or URDF coordinates, contents |
| `arm telemetry --cyclic` | launch **stopped** | Live positions and drive status with enabling off; move the arm by hand. Ctrl-C releases the bus. |
| `arm telemetry --log-angles FILE.csv` | launch stopped | Save labeled poses (`--manual-shoulders` also logs measured J2/J3) |
| `arm telemetry --diagnose-encoders` | launch stopped | Drive encoder registers vs cyclic positions |
| `arm torques` | launch running | Live per-joint table (below), every cycle logged to `~/arm_logs/torques_<time>.csv` |
| `arm torques LOG.csv` | a log | Peaks, time over rating, highest share of cap, largest tracking error, and plots (`--png OUT.png`) |
| `arm reset-faults` | launch running | Re-enable drives in FAULT; the controller holds them where they are |
| `ros2 topic echo /arm_node/status` | launch running | §4 |
| `drive_telemetry.py [--log FILE]` | launch running | Supply voltage, motor current, motor and drive temperature per drive (TxPDO 0x1A02, raw units, check against a meter). Not yet verified on hardware. |
| `arm export pace SESSION.mcap OUT` | logs | Convert a session for PACE |
| `arm export lerobot OUT A.mcap [...]` | logs | LeRobot dataset (`--repo-id`, `--fps`) |

`arm torques` columns: `q`, `err` (target − actual, deg), `tau` (measured 0x6077, Nm), `ff/cmd` (what we sent),
`cap`, `%cap` (in MIT the fixed SDO cap, marked `*`), `peak`, `>rated s`. Flags: `RATED` over the continuous
rating, `CAP` at ≥ 80 % of the cap, `FAULT` / `DISABLED` for a drive not enabled (left out of the peaks).

Stage commands log MCAP sessions to `~/arm_logs` (`--log-dir`, `--no-log`).

---

## 9. Calibration

### Versions

Every stage that passes writes a new `robots/arm01/calibration/arm01/<date>_v<N>.yaml` (`--force` writes a failing one,
marked). Files are append-only and never edited by hand. Restart the launch to load a new one.

- A stage run on a pinned version (`--calib-version 18`) builds on that version and numbers the result after the newest (e.g. a gravity refit on v18 writes v21 with v18's fit plus the new one, stage `gravity on v18`).
- The launch refuses a version whose `joint_config_hash` does not match the current `arm01.yaml`. After an `arm01.yaml` edit, re-stamp the versions you still use.
- `autocal`, `commission`, `reference`, `rig` and `all` refuse `--calib-version`.
- With a **relative** reference (from `arm reference`) the controller only holds: motion is rejected and there is no CAD gravity model.

Recent history: v18 (bare arm + rod), v20 (gripper fit, accepted but not passed), v22–v25 (repeatability,
repin, gravity refits), **v26** (2026-12-01): J2 read ~6° high; the real lower stop is ~−6°, not the CAD
−0.12°. v26 shifts J2's zero and soft limits by −6° and refits gravity. Poses saved in joint angles before v26
sit 6° higher at J2. `arm autocal --cad-align` would undo it.

### First-time calibration of a new arm

Run `arm status` first. Most procedures run their own bus, so the launch must be stopped.

**A. Fastest: resting reference, then local autocal**
1. Motors disabled, electronics powered, arm settled with clearance. `arm reference`, confirm `yes`. Every joint's resting position becomes 0 relative degrees. Nothing moves. Save it once and reuse it; check encoder continuity after a power cycle.
2. Support the arm, `arm autocal`. It captures the start, prints the envelope (±10° default, `--travel-deg` down to 0.5), asks `yes`, holds, waits for Enter once the support is off, then sweeps each joint across the envelope (≤ 12°/s), takes 24 settled measurements from both directions and fits a local gravity model, validated on separate poses. Any tracking, fault, saturation or fit failure aborts and keeps the previous calibration. It stays holding afterward: support the arm before Ctrl-C.
3. This is local commissioning only: no CAD coordinates, no full travel, no physical masses.

**B. From a registered CAD pose.** Place the arm at the printed `home_pose_rad` with a fixture (motors off), `arm autocal`, confirm, remove the fixture when it holds. It sets zero offsets from that pose and fits gravity over a ±3° envelope (`--travel-deg` up to 10). The result is `local_passed`; full gravity feedforward needs fit poses spanning ≥ 30° per loaded joint (`arm gravity --fit-masses`).

**C. Mechanical-stop zeroing** (OpenArm style, no angle gauge). Support the arm roughly at `home_pose_rad` (within `--stop-tolerance-deg`, 10), `arm autocal --stop-zero`. Each joint with hard stops creeps (6°/s, others held) into its nearer stop twice under a clamp of modeled gravity + 12 % of peak; contacts must repeat within 0.25° and lie near the CAD angle; the zero is set so the contact reads the CAD angle and soft limits go 3° inside. J1 has no stop (`hard_stops: false`) and keeps the rough reference: check it with `arm indicator`. Saves only if all pass. `--verify-stop JOINT` seats a stop by hand twice and compares it with the configured endpoint. CSP launch only.

**D. Measured coordinates by hand** (`arm commission --write-config`, launch stopped, drives disabled, exactly 7 drives):
1. Per joint, in the model's angle convention: place it at angle A, let it settle, type the measured angle; repeat at B (≥ 5° apart); return to A (must agree within 0.2°); then the lower and upper usable endpoints (the software takes 3° more off each end). Repeat for all seven. Wait for "Saved measured calibration".
2. Terminal 1: `ros2 launch wisco_ethercat_ros2_hw arm01.launch.py` (arm supported, inside the limits).
3. Terminal 2: `arm bringup`. Confirm each ≤ 3° jog only if that joint alone moves the expected way, then the 10 s hold check must PASS.
4. Terminal 2: `arm indicator` (clear the travel area first: the arm moves home before the first prompt). Steps of up to 90° must agree within 0.5°. Look for a constant offset (e.g. 4° and 94° at 0° and 90°): that is a model-zero error to resolve before accepting.

Then the stages below for torque, gravity and validation.

### Stages

Each prints PASS/FAIL and writes a version if it passes. Hardware stages need a running launch with motion
enabled and end at rest unless `--no-rest`. `--quick` runs fewer poses. Stages that need more joints report SKIP.

| Stage | Mode | What it does | Writes / pass |
|---|---|---|---|
| `bringup` | P (10 % clamp) | Slaves in OP, DC locked; jogs each joint (you confirm by eye); checks the gravity holding-torque sign matches the URDF. A light wrist load can hide a reversed wrist joint: check with an offset load. | Signs match; `--write-config` saves directions |
| `indicator` | P | Commands 0° then 90°; you type the real angle | 90° step within 0.5° |
| `zero` | motors off | Zeroing jig, 5 re-seats | Spread < 0.1° |
| `limits` | P, CSP launch only | Creeps into each hard stop, soft limits 3° inside | `soft_limits_rad` |
| `kt` | P | Known mass on a lever, three loads | `kt_output_nm_per_a`, within 15 % of datasheet |
| `gravity` | P (run on a CSP launch) | Slow up/down sweeps at many poses; fits link first moments (`--fit-masses` also masses, `--fit-tool` only the tool on top of a version, `--fit-poses` / `--test-poses`). Data always saved to `~/arm_logs/gravity_*.yaml`; `--from-data` refits without moving. Refuses to write any fit, `--force` included, when a joint's holding torque correlates under 0.8 with model gravity (a reversed joint). | `link_inertials` |
| `gravity-check` | T (MIT launch) | Floats at N poses for 3 s, gravity residual per joint from the drift; finds the largest non-creeping `float_friction_gain` (`--write-config`) | Drift bounds |
| `friction` | P | Constant-speed sweeps, 5 speeds × 2 directions | `friction`, R² > 0.9 |
| `latency` | P and T | Position chirp (servo lag) and torque chirp (transport delay, 0x6071 sent vs 0x6077 read) | `latency_ms` |
| `pivot` | T, hand-guided | Probe tip in a divot, 20–30 configurations | Spread < 3 mm |
| `plate` | T, hand-guided | Divot plate with and without a load; fits zeros, kinematic overlay, stiffness. Plate numbers are placeholders until the drawing exists. | Held-out RMS < 0.5 mm |
| `mocap-calib` | P | 50–100 poses with a marker cluster | zeros, overlay, stiffness |
| `pace` | P | Chirp per joint, replayed in sim, CMA-ES fits armature, friction, delay (CSP gains from `drive_gains`) | `pace` |
| `mocap-repeat` | P | ISO 9283 with mocap; separates backlash, compliance, drift | `validation.repeatability_rp_mm` |
| `repeat` | P, or T with `--mode T` | ISO 9283: warm-up (`--warm-min`, 20), 5 poses × 30 cycles. `--indicators` (dial-indicator cube; one number per cycle with one indicator), `--approach both` (per-side RP plus the reversal gap), `--here` / `arm repeat J1..J7` (one pose), `--lift-mm L`, `--payload`. | RP < 0.5 mm, drift < 0.25 mm |
| `validate` | P | Release gate: repeatability, hold and more (`--replay` teleop sessions) | All four tests |
| `payload --name N [--mass KG]` | P | Two passes over the same poses, without and with the load, so the arm's own model error cancels; fits mass and COM in tool0 | `robots/arm01/payloads/<arm>/N.yaml`, held-out fit ≥ 75 % |
| `all` | `--sim` only | Every stage in order (`--no-mocap`: plate and indicator chain) | |
| `rig` | bench01 | Single-actuator lever rig (§10) | |

**Hardware repeatability** (the drives' own loop on the output encoders, without our model): CSP launch,
`arm repeat --indicators --approach both`, and give `--payload` for a load so the CSP torque cap (|feedforward| +
`csp_torque_margin_nm`) has room. `--mode T` measures it the way the final robot runs, through MIT.

**Refitting gravity for a new tool** (only the tool's mass and COM on link7, the arm's links stay): CSP launch on
the base version, then `arm gravity --calib-version N --fit-tool --fit-poses 24 --test-poses 8`.

---

## 10. Single-joint bench

`test_bench.launch.py` with the generic table (`config/joints.yaml`) and the `SafeCommandController` in front
of the drives (0.1 s timeout). Defaults: 100 Hz, motion disabled. Commands are `Float64MultiArray`, one entry
per joint in table order.

| `control_mode` | Drive | Topic | Per joint | When stale |
|---|---|---|---|---|
| `velocity` | CSV 9 | `/velocity_controller/commands` | rad/s | 0 |
| `effort` | CST 10 | `/effort_controller/commands` | Nm | Damping only |
| `mit` | PVT 5 | `/mit_controller/commands` | `[p, v, τ_ff, kp, kd]`, optional 6th: drive mode 5 / 8 / 10 | kp 0, kd = damping |
| `arm` | MIT or CSP | ArmController, §7 | | Hold |

MIT bench notes: gains are output-side Nm/rad and Nm·s/rad, clamped to `mit_max_kp` / `mit_max_kd` (default
20 / 2). Needs RxPDO 0x1601 (not on legacy firmware) and our driver fork. Bench check on J5, 2026-11-27: all 7
drives take mode 5; τ_ff ±0.30 Nm commanded gave +0.298 / −0.295 measured; kp 20 to 100 with no buzz; switching
5 ⇄ 8 ⇄ 10 with no bump, 125–155 ms to take effect.

| Command | Needs | What it does |
|---|---|---|
| `check_urdf.py` | offline | URDF axes, limits and effort against the actuator models |
| `bringup_check.py` | velocity mode | Jogs each drive in bus order, checks only that joint moved the right way. Catches a wrong `bus_position` or `direction`. |
| `pp_test --position N [--move]`, `--all [--move]` | **no launch** | Standalone master in PP mode. Without `--move`: checks the live CoE descriptors and PDO mapping (SM2 0x1601+0x1602, SM3 0x1a00) against the 260424 ESI with controlword 0. With `--move`: one +5° step at 2°/s (type `MOVE`), current capped at 10 % of rated; pass = operation enabled, bit 10, within 0.15° for 100 ms. Built only where CMake finds IgH and the driver. |
| `multi_velocity_cmd.py` | velocity | Demo velocity wave (`demo:=true`) |
| `multiple_act_command.py` | effort | Demo torque pulses with stiction feedforward (`demo:=true`) |
| `example_torque_command_ros_node.py` | effort | Torque pulse on one joint (legacy) |

Bring-up order for new wiring: `check_urdf.py`, `ethercat slaves` (count matches), `bringup_check.py` in velocity
mode, zero each joint, and only then raise the bring-up limits.

**bench01 rig** (`robots/arm01/config/bench01.yaml`, `robots/arm01/urdf/bench01.urdf`): one actuator with a lever on its output. Every
actuator, spares included, goes through it; results go to `robots/arm01/calibration/bench01/<serial>/`.

```bash
arm bringup   --arm bench01 --serial SN123 --model x4_36
arm indicator --arm bench01 --serial SN123 --model x4_36
arm rig       --arm bench01 --serial SN123 --model x4_36   # zero, kt on 3 masses, gravity, friction, latency
arm rig --sim --quick --arm bench01 --serial SIM-1 --fresh
```

Hardware runs still need a bench01 launch (the arm01 launch is wired to arm01's table).

---

## 11. Real-time setup

Targets and exit criteria are in [ROADMAP.md](../../../robots/arm01/ROADMAP.md) (Phase 0). In short: the laptop runs 250 Hz on a
non-RT kernel; the Rockchip should run 1 kHz with p99 wake-up well under 1 ms and no missed cycles in 30 min.

- PREEMPT_RT kernel; `ros2_control_node` with RT priority (`limits.conf`: `rtprio`, `memlock`).
- Isolate a core for the control loop (`isolcpus=`, `nohz_full=`) and pin the EtherCAT NIC's IRQs to it.
- DC sync is on (`dc_assign_activate: 0x0300`). Minimum drive cycle is 250 µs.
- Raise `update_rate` only after checking loop timing and bus stability on that machine.
- Joint states are published at 50 Hz; controllers read the state interfaces directly.

---

## 12. Hardware facts and assumptions

**Drives** (MyActuator "EtherCAT control protocol V2.0", ESI `MT-Device_260424.xml`, firmware 26042402):
- 0x6071 / 0x6077 / 0x6072 are per mille of the **rated current** (0x6075), so `effort_nm_per_permille` = Kt × I_rated / 1000. 0x6076 is not implemented.
- **0x6072 = 0 is the stall-current limit, not zero torque**, so the controller never writes less than 1 % of a joint's `max_torque`. In CSP the controller writes each command's clamp to 0x6072 every cycle.
- MIT uses RxPDO 0x1601 (control word, 0x607A, 0x60FF, 0x6071, kp 0x2000, kd 0x2001, 0x6060). It has no 0x6072, so the cap is a fixed SDO `max_torque_permille` (90 % of peak, deliberate; keep it under 3000).
- Arm mode adds RxPDO 0x1603 = [0x60B0, 0x60B1, 0x60B2] for feedforward (firmware 26042402+; older: no gravity ff in CSP).
- Telemetry: on 26042402+ the generator assigns TxPDO 0x1A02 (0x1A00 plus motor temperature 0x2009, drive temperature 0x200C, voltage 0x200A); `drive_telemetry: false` on a row keeps 0x1A00.
- The drive loop gains 0x2002–0x2008 are REAL32, SDO only, cascaded (position P into velocity PI), no units given. All drives run factory values (a `drive_gains:` row would write RAM at startup). Saving to flash: controlword 0 → 0x1000 → 0 within 3 s, motor disabled.
- Vendor 0x00202008, product 0 for every model; DC AssignActivate 0x0300.
- Model table uses the V4 "-E" datasheets (X4-10, X4-36, X6-60). The V4.1 "-L" X4s differ. Marked "verify": the X4-10 ratio (12.5 / 12.6 / 1:13 on the label), the X4s' counts per rev (2^17 assumed) and their Kt.

**Limits.** Two sets per joint in `arm01.yaml`: the RT clamps (`rt_max_torque_nm`, `rt_max_vel_rad_s`; torque at
90 % of peak since the 2026-11-28 load test via `use_peak_torque_limit`) and the procedure limits (`max_torque_nm`,
`max_vel_rad_s`), which every stage and operator mode scales from. Since 2026-12-04 the motion commands (goto, goto-xyz, goto-pose, joint-test, rest, show) clamp torque at the RT limits by default (`--procedure-clamp` for the low ones); the calibration and operator stages still use the procedure limits. Loading refuses values above the datasheet.
The `csp_torque_margin_nm` backstop is set equal to the RT clamp on purpose.

**Model and coordinates.** Zeros, signs and ranges are the CAD export's operating coordinates, corrected by
calibration. q = 0 is the arm stretched forward (worst gravity load); `home_pose_rad` (J1 +90°, others 0) is the
hanging rest. Ranges: J1 ±150 (no hard stop), J2 0..190 (real lower stop ~−6°, see v26), J3 ±90, J4 0..130, J5 ±90,
J6 ±35, J7 ±90°. The wrist is a near-parallelogram: J6's encoder drives `wrist_pitch` 1:1 within 0.25°; crank and
coupler are mimic joints. Link masses are the export's audited model (moving mass 3.92 kg) until weighed.
J3 is mounted inverted. J5 and J6 directions were flipped in v18 (2026-11-27); joint-angle poses saved before that
are mirrored on J5/J6.

**Current sensor.** `current_sensor_node` polls seven ACS758 sensors (`Main_curr`, `Buck24_curr`, `Actuators_curr`,
`Act1..4_curr`) through a TI ADS7128 on I2C (`i2c_device` `/dev/i2c-1`, `i2c_address` 0x10, `poll_period_ms` 100,
`print_raw_counts`). The ACS758 is ratiometric: 13.2 mV/A at 5 V is 8.71 mV/A on the 3.3 V rail
(`sensor_supply_v`, `sensitivity_mv_per_a_at_5v`). Zero offsets are hardcoded at 2048 counts: read the true zeros
with `print_raw_counts:=true` on unloaded rails and update `kSensors`.
It publishes `/power/currents` (`diagnostic_msgs/DiagnosticArray`, one status per rail with
`current_a` and `raw_counts`) every sweep; `print:=true` also prints one line per sweep.

---

## 13. Tests and simulation

| Test | Runs |
|---|---|
| `test/test_arm_law.cpp`, `test_safety_logic.cpp`, `test_gravity_parity.cpp`, `test_pp_*.cpp` | gtest, `colcon test` |
| `test/test_mock_slave.cpp`, `test_arm_controller_mock.cpp` | The real `ArmController` and `SafeCommandController` against mock EtherCAT drives (enable, fault and reset, mode switching, watchdog, clamps, payload) |
| `test/arm_stack/` | pytest: the law in Python, IK, FK against the CAD capture, optimizers, ISO 9283, recorder, plate and cube without mocap, float and gravity-check in sim (~1 min) |
| `ARM_SIM_CHAIN=1 python3 -m pytest test/arm_stack/test_sim_chain.py` | Every procedure recovers its injected errors in sim |
| `python3 test/arm_node/acceptance.py` | arm node against a stand-in controller (launch stopped, ~4 min) |
| `arm all --sim --quick --fresh` | Every calibration stage on one sim arm |

**Mock EtherCAT**

The simulated drive and master (`include/wisco_ethercat_ros2_hw/mock/`, library `wisco_ethercat_ros2_hw_mock_drives`):
`RmdxMockSlave` is an RMD-X drive as a CiA 402 slave (0x6040/0x6041 state machine, CSP, CSV, CST and MyActuator mode
5 with kp / kd from 0x2000 / 0x2001, the 0x6072 torque cap, injectable faults and lost frames), with either its own
one-joint model or a simulator's joint (`external_physics`: `measure()` before each bus cycle, `servo()` at every
physics step); `Cia402DriveMaster` reproduces the `EcCiA402Drive` per-cycle logic of `ethercat_driver_ros2`. The
mock's assumptions about the drive are the `RmdxParams` fields marked "guess".

- Tests (`test/mock/`): `MockEthercatSystem` is a `ros2_control` hardware interface over both, on the toy joint.
  `test_arm_controller_mock` runs the real `ArmController` and `SafeCommandController` against it: enable, fault and
  reset, CSP/CST switching, the watchdog, torque clamps, rejected commands, the payload. `test_mock_slave` covers the
  drive on its own.
- Simulation: `hsim_mujoco_plugins`' `VirtualRobotSystem` puts a drive on every motor of the MuJoCo robot
  (`backend:=ethercat_sim`).

**Mode 5 and upstream `EcCiA402Drive`**: upstream overwrites 0x607A with the actual position whenever 0x6061 is not
CSP, so a mode-5 drive behind it would only ever hold where it is (`UpstreamPositionOverrideFreezesModeFive` shows
it). The mock master lets 0x607A through in mode 5 too (`mit_position_passthrough`), and so does the vendored
driver (`ros2_ws/src/ethercat_driver_ros2`, the "mode-5 target passthrough" patch).

**Sim arm** (`arm_stack/sim/`): Pinocchio + numpy, with injectable calibration errors and an operator who can push
the tool (`apply_external_force`). Coulomb and stiction are a velocity-level impulse. The Isaac Lab PACE backend is
disabled (code kept in `arm_stack/pace/isaac_backend.py`, `tools/isaac/`); sim work moved to MuJoCo
(`wisco_mujoco`).

**Offline tools:** `tools/workspace_map.py` (reachability), `tools/ik_benchmark.py`, `tools/check_model_pinocchio.py`.
Their outputs go under ignored `build/analysis/`.

---

## 14. Open items

1. **Run arm node on the arm** (phases 1–2), bare then with 5 lb.
2. **Sim parity:** MuJoCo should run this exact law (PD, feedforward, caps, rate limit) plus a fitted actuator model, so a policy trained in sim sees the real controller (ROADMAP Phases 1–2).
3. `arm float` and `arm impedance` still send their own friction help instead of the shared load-dependent model.
4. **J6:** measured torque at a repeated pose varies by 0.3–0.4 Nm while J7 (same motor) repeats to 0.006 Nm. Suspect play or friction in the crank-and-rod wrist linkage; check by hand with the drives off.
5. **J5** sticks ~100 ms at stroke starts; friction rises past ±60° (bare too, likely cable twist).
6. **J7** stopped delivering more than ~2 Nm after long loaded runs; cause unknown.
7. **kt** has never been measured on the arm; the X4 torque scales imply more than rated torque at 1000 ‰.
8. Whether 0x6064 reports the output-side encoder (the scale factors assume it).
9. `tool0` is still the old peg tip.
10. The URDF's right arm (for the full robot) was exported in a different pose; see `check_urdf.py`.

---

## 15. Which one do I want?

| I want to... | Run |
|---|---|
| Power up and hold | `arm01.launch.py` |
| Put it back to rest | `arm rest` |
| Send it to joint angles / a point / a pose | `arm goto` / `arm goto-xyz` / `arm goto-pose` |
| ... smoothly and compliant | the same with `--mode T --speed 0.6` |
| Move it by hand with gravity comp | `arm float` |
| Make it springy around a pose | `arm impedance` |
| Test every joint, or under load | `arm joint-test` (§5) |
| Watch torques live | `arm torques` in its own terminal |
| See angles while moving it by hand, motors off | `arm telemetry --cyclic` (launch stopped) |
| Check who has the arm, or why it stopped | `ros2 topic echo /arm_node/status` |
| Teleop / mirror in MIT | `mj teleop --mirror --mirror-mode T` (`wisco_mujoco`) |
| Drive it from code | `/arm_controller/joint_position` or `~/joint_torque` at ≥ 50 Hz |
| Poke it with a torque pulse | `orin_tester.py`, then `t J n` |
| Measure a load | `arm payload --name N` |
| Check the gravity model | `arm gravity-check` |
| Measure repeatability | `arm repeat --indicators --approach both` (add `--mode T` for MIT) |
| Re-zero against the stops | `arm autocal --stop-zero` (CSP launch) |
| Check one actuator | `test_bench.launch.py control_mode:=...` or the bench01 rig |

---

## 16. Debugging

With a launch running, in a second sourced terminal:

- `ros2 topic echo /joint_states`, `ros2 topic hz /joint_states`
- `ros2 control list_controllers`, `ros2 control list_hardware_interfaces`
- `ethercat slaves`: every drive in PREOP/OP, count matches the table
- `ethercat domains`: the working counter should be complete (e.g. `9/9` for 3 drives)
- `arm status`, `arm torques`, `ros2 topic echo /arm_node/status`
- Session logs in `~/arm_logs/`

---

## 17. Humanoid joint controllers

These run Wisco V1's legs, waist and head; arm01 does not use them.

### Policy targets on the robot

On the robot the walking policy runs on the central computer and publishes `/locomotion/joint_targets` (joint names
and positions, 50 Hz). `JointTargetController` takes them into the RK3588's real-time loop:

```
policy (Jetson) --/locomotion/joint_targets--> leg_targets (JointTargetController)
                                                 |-- hips, knees, waist yaw, head --> drives: position + kp + kd
                                                 '-- ankles, waist roll/pitch --> parallel_joints --> 2 motors each
```

| Phase | What it does |
|---|---|
| hold | on activation, hold the measured pose until targets arrive |
| ramp | blend from the measured pose to the policy's (moving) targets over `ramp_time` (2 s; Unitree's deployment does the same before its policy runs) |
| track | pass targets through, clamped to the URDF limits; kp and kd per joint from the policy's `manifest.yaml`, i.e. the PD it was trained with |
| safe | no message for `timeout` (50 ms): `damp` (kp 0, kd 8, Unitree's exit command) or `hold`; the two-motor joints hold. When messages return, ramp again |

It is a safe pass-through, not a whole-body controller: the drives run the PD (mode 5). One instance per policy
output: the walking policy's here; a manipulation policy's arm targets would get their own instance or the
ArmController. Joints a message leaves out keep their last target, and joints not in the instance are ignored.
Tested against fake drives (`test/test_joint_target_controller.cpp`) and chained into `parallel_joints` in a real
controller manager on mock motors (hold, ramp at the expected rate, exact final pose, timeout to damping). Config for
Wisco's 17 non-arm joints: `config/wisco_joint_targets.yaml`. The two computers' network and clock:
[`infra/robot_network/`](../../../infra/robot_network/README.md).

`/joint_states` on the robot: the hardware's joints are the motors, so the upstream joint_state_broadcaster would
publish `left_ankle_motor_a` where the policy, leg odometry and the rest expect `left_ankle_pitch`.
`ChainedJointStateBroadcaster` publishes the URDF's joints in one message, reading the two-motor joints from
`parallel_joints`' exported states (`joints`, `chained_joints`, `chain_prefix`, `topic`; load it after
`parallel_joints`). The whole chain runs in simulation on simulated drives: `sim_stack.launch.py
backend:=ethercat_sim` (`hsim_sim/README.md`).

### Parallel joints: ankles and waist ("PR mode")

Each ankle (pitch, roll) and the waist (roll, pitch) is driven by **two motors through push rods**, but the URDF,
the simulator and the walking policy treat them as two ordinary joints. `ParallelLinkageController` translates
between the two, as Unitree's G1 does in its "PR mode" (`unitree_sdk2`, G1 ankle example: `Mode::PR`, "Series Control
for Pitch/Roll Joints", versus `Mode::AB`, "Parallel Control for A/B Joints"), so the policy only ever sees pitch and
roll:

```
leg controller ──joint references──► ParallelLinkageController ──motor commands──► 2 drives per mechanism
 (pitch, roll)   ◄──joint states────   (rod geometry from CAD)   ◄──motor states──
```

- **Joints → motors** (`include/.../parallel_linkage.hpp`): closed form. Each rod has a fixed length, so each crank
  angle solves `P cos θ + Q sin θ = K`; of the two roots, the one the robot is assembled in (the CAD's) is kept.
- **Motors → joints**: Newton's method on that, warm-started from the last cycle (one or two iterations), with each
  step limited so a bad guess cannot overshoot. Velocities go through the Jacobian J, torques through Jᵀ.
- **Gains**: a joint-space PD seen at the motors is `J⁻ᵀ K J⁻¹`. In `pd_in_drive` mode (MyActuator mode 5) each drive
  gets its diagonal, and the dropped coupling term is reported; `torque` mode computes the exact joint PD here and
  sends motor torques. **At the ankles the diagonal is not enough:** the coupling is about 70 % of the diagonal, so
  with the trained 35 / 35 Nm/rad the ankle becomes about 124 Nm/rad in pitch and 20 in roll (the rod geometry fixes
  the ratio; no per-motor gains fix it). On simulated drives (`backend:=ethercat_sim`) the robot walks at 0.38 m/s
  instead of 0.55 for 0.5 commanded in `pd_in_drive`, and falls about 2 s after it stops; in `torque` mode it walks
  at 0.54 and stops cleanly. The waist's coupling is about 7 % and harmless.
- **Command mode: `torque`** (`config/wisco_parallel_joints.yaml`, and the default), so the robot runs the control
  law the policy was trained with (training and `backend:=ethercat_sim` already do). The drives stay in **mode 5**
  all the time: each cycle the exact joint PD's motor torques go out as the feedforward (0x6071) with kp = kd = 0
  and the target position set to the measured one, so the drive adds nothing. RoboParty's RP1 runs its ankles the
  same way (host joint PD, Jᵀ, torque only with kp = kd = 0 in MIT mode, 250 Hz). Mode 5 rather than CST: the same
  RxPDO carries both a torque and a position hold with gains, so the fallback below is a change of values, never a
  mode switch (about 140 ms on the RMD-X drives, §2), and the simulated drives already run mode 5. Torque mode therefore
  claims `position, velocity, effort, kp, kd` on each motor and refuses to configure without position, effort, kp
  and kd. `pd_in_drive` (the diagonal in the drive) stays available.
- **Fallback hold** (both modes): torque mode needs this controller to run every cycle with a live reference.
  When it cannot, the drives hold the motors where they are with their own PD: the diagonal of `J⁻ᵀ K J⁻¹` at the
  measured pose, kp times `fallback_kp_scale` (0.4: RP1's `reset_joints` holds with kp / 2.5) and kd times
  `fallback_kd_scale` (1.0: the full damping, so the softer hold is not also bouncier). It engages when
  - the references go stale: each cycle the references are consumed and set to NaN, so an upstream that stops
    writing is seen; for `reference_timeout` (50 ms) the last reference is held by the joint PD (without its
    velocity and feedforward), then the drives take over. Staleness counts only after a first reference, so the
    controller holds its starting pose with the joint PD while it runs alone before the leg controller is up;
  - the loop stalls: an update period over `stall_period` (20 ms; the first one after activation is ignored).
    During the stall itself the drive keeps applying the last torque until the stall ends or its EtherCAT watchdog
    trips; the hold starts on the first cycle after it.

  It ends after `recover_cycles` (10) good cycles in a row (a fresh reference, a normal period); the joint PD then
  takes over from the measured pose, its target blended to the reference over `recover_time` (0.1 s), so there is
  no jump. Deactivating the controller leaves the drives in the same hold. Counted (`fallbacks()`) and logged.
- **Safety**: references are clamped to the joint limits. A motor reading the rods cannot produce, or one that only
  fits a physically impossible configuration (another rod assembly, a pose past the limits), holds the motors' target
  where they are, with kp / kd unchanged (torque mode: none, so no torque; in the fallback hold, its gains, which are
  ready from activation), and is counted. The controller will not activate on such readings: that is the check that
  the motors are calibrated and their directions right.
- **Geometry** is `robots/wisco_v1/linkage.json`, measured from the CAD; `robots/wisco_v1/linkage.py` is the Python
  reference, also used in training (per-motor limits through the rods, `training/locomotion/wisco_v1/wisco_mjlab/
  ankle_actuator.py`).

Setup (`config/wisco_parallel_joints.yaml`): one joint-table row per motor; calibrate each motor to read 0 at the
joint's zero pose (foot flat, torso upright), with the direction that turns its crank the way linkage.json does; the
upstream controller then commands `parallel_joints/<joint>/position` (and velocity, effort). Tested against the Python
reference (`test/test_parallel_linkage.cpp`, `test/test_linkage_golden.py`), against fake motors
(`test/test_parallel_linkage_controller.cpp`: both modes, stale references and a stalled cycle into the scaled drive
hold and back), and chained under a position controller in a real controller manager on mock motors. Not yet on the
drives: the motors' calibration and directions, and mode 5 itself (torque feedforward with kp = kd = 0, and the
fallback's switch to drive gains, both untested on hardware).

---

## 18. Motion capture

The arm calibrations that use mocap (`arm mocap-calib`, `mocap-repeat`, `validate`) read a
`geometry_msgs/PoseStamped` topic, set as `mocap.topic` in the arm's joint config. The upstream
[`vrpn_mocap`](https://index.ros.org/p/vrpn_mocap/) client provides it from any system that streams VRPN (OptiTrack
Motive, Vicon, Qualisys):

```bash
# MOCAP_HOST (the mocap computer) in the repo .env; VRPN streaming enabled in the mocap software
ros2 launch wisco_ethercat_ros2_hw mocap.launch.py
ros2 run wisco_ethercat_ros2_hw mocap_check.py /vrpn_mocap/arm01_flange/pose --rate 240   # rigid body held still
```

Then set `mocap.topic: /vrpn_mocap/arm01_flange/pose` and `length_bar_error_m` (from a length-bar test in the mocap
software) in `robots/arm01/config/arm01.yaml`. The same stream gives the walking robot's true base pose for
sim-to-real checks (`training/sim2real/README.md`).
