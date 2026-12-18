# wisco_mujoco

arm01 in MuJoCo, plus the Quest VR teleop scaffold. A tool0 target (from the Quest controller or a script) goes through IK into the MuJoCo arm, and can optionally be mirrored to the real arm.

This is a separate package. It imports from `wisco_ethercat_ros2_hw` (the arm config, URDF, Pinocchio model and `IKTracker` from `arm_stack`) and changes nothing there or in `ethercat_driver_ros2`.

## Install

MuJoCo is not in rosdep. Install the Python package once (this machine has no pip yet):

```bash
sudo apt install python3-pip
```

```bash
python3 -m pip install --user --break-system-packages mujoco
```

Then build:

```bash
colcon build --symlink-install --packages-select wisco_mujoco && source install/setup.bash
```

## Commands

```bash
ros2 run wisco_mujoco mj mjcf -o arm01.xml        # the generated MJCF, to inspect or open in MuJoCo's simulate
ros2 run wisco_mujoco mj check                    # close-match + self-contact checks, PASS/FAIL
ros2 run wisco_mujoco mj demo                     # headless check, prints PASS/FAIL
ros2 run wisco_mujoco mj demo --viewer            # same, in the MuJoCo viewer at real time
ros2 run wisco_mujoco mj teleop --source scripted --viewer      # ROS node, sim only
ros2 run wisco_mujoco mj teleop --source quest --viewer         # ROS node, Quest input, sim only
ros2 run wisco_mujoco mj teleop --source quest --mirror         # ALSO drives the real arm
ros2 run wisco_mujoco mj teleop --source quest --mirror --mirror-mode T   # the same in Mode T (MIT on a mit:=true launch)
```

Every command takes `--nominal` (the URDF as exported, no calibration), `--no-collision` and `--scene FILE`.

`mj check`:
1. The sim body's static torque (gravity + joint springs) must equal the fitted model's, at the calibration's own poses and 200 random ones outside the keep-out zones (to 1e-4 N m; it is ~1e-6).
2. The arm must not touch itself at home or at zero. It also lists self-contacts found over the random poses, to look at: one wrist-into-post pose out of 200 on arm01 today.

`mj demo`:
1. It compares MuJoCo's tool0 against Pinocchio's FK at 200 random poses. They must agree to 1e-6.
2. It drives a 5 cm circle at tool0 through IK into the sim, and passes if the sim tool stays within 5 mm of the target and the arm never touches itself. With the fitted friction the sim tool lags ~2.7 mm (0.8 mm nominal): the placeholder drive PD working against Coulomb friction.

## How it fits together

```
Quest controller pose + grip ──► QuestMapper (clutch, XR→base frame, scale)
          or ScriptedTarget                │ tool0 target (base_link)
                                           ▼
                            JointCommander = arm_stack IKTracker (clik, warm start,
                                           │ rate limit, out-of-reach handling)
                                           ▼ q, qd at 100 Hz
            ┌──────────────────────────────┴───────────────────────────────┐
            ▼                                                              ▼ (--mirror)
   ArmSim (MuJoCo, 1 kHz physics):                          /arm_controller/joint_position
   tau = Kp(q_d−q) + Kd(qd_d−qd) + model.gravity(q)         (JointState, CSP + gravity ff
   clamped at rt_max_torque_nm                               + contact backstop)
```

- **The MJCF is generated** from `wisco_ethercat_ros2_hw/urdf/arm01/arm01.urdf` every time (`mjcf.py`), so it can't drift from the URDF. Never hand-edit it.
- **The sim body is close-match.** It is built from the same `arm_stack` ArmModel the controller and IK use, with the latest calibration applied: each link's fitted mass and centre of mass, Coulomb friction (`frictionloss`), viscous friction (`damping`), joint springs (applied as joint torques) and any kinematic overlay. The wrist crank and rod are merged into link5 the way Pinocchio does, so the sim's gravity equals the fit (`mj check`). A new calibration (e.g. a gravity refit with the gripper on) flows in on the next start; nothing to edit. `--nominal` uses the URDF as exported.
- **The sim emulates position mode (CSP).** A stiff PD stands in for the drive's position loop, plus the controller's gravity feedforward (`model.gravity`: fitted gravity + springs), clamped at the RT torque limit. No friction feedforward, as on the arm.
- **Randomization** (`ArmSim.randomize(rng)`, for training): moves masses, COMs, friction, armature and springs off the fit while the feedforward stays the fit, like the real arm vs its model. `reset_dynamics()` undoes it.
- **IK runs on the latest calibration** too (kinematic fit, soft limits).
- **Contacts are on by default.** The arm's collision meshes (MuJoCo uses their convex hulls) against each other and the scene. Body pairs up to two apart in the tree and the wrist parallelogram are excluded, since neighbours overlap at the joints. The node warns when the sim arm touches itself and, when mirroring, trips to a hold: the sim runs the same command a tick ahead of the real arm.
- **Scene objects** (`scene.py`, `--scene FILE`): one list of plain boxes, cylinders and spheres in base_link, optionally loose (`free: true`, with a mass). A floor is just a big box. Without a file you get one 0.60 m below base_link, under the tool's 0.544 m reach (the real floor is at 0.541 m, so the real tool can just touch it at full stretch).
- **The mirror is joint-space CSP.** It streams the same joint angles the sim gets, so the sim and the real arm get identical commands.
  - **Start-up:** the node waits for the real arm's `/arm_controller/joint_state` and starts the sim and IK at that pose, so the first command is "stay here". If the real pose is outside the IK model's limits, it holds and doesn't mirror.
  - **Trip:** if any joint's command and measured position differ by more than `--mirror-max-err` (default 0.25 rad), it latches the measured pose and keeps streaming that as a hold. It doesn't stop streaming, because the controller's watchdog fallback is gravity comp plus damping, which leaves the arm floating. Restart the node to resume.
  - **Contact:** the controller's CSP contact backstop limits how hard the arm can push.
- **`--mirror-mode T`** streams the same IK targets as Mode T on `~/command`, the way the final robot runs (MIT on a `mit:=true` launch, the controller's CST loop otherwise).
  - **Law:** the joint impedance spring of `arm impedance`: config kp/kd (`--kp-scale`, `--kd-scale`), the IK velocity as the damping reference, gravity comp, Coulomb help along the IK velocity (`--friction-gain`), and an optional `--payload`. The spring target is capped at `d_max` from the measured pose, so a jump in the target can't become a torque spike.
  - **Tracking:** looser than CSP, because of the gravity-fit offset, the friction band and the spring lag. The same `--mirror-max-err` trip applies.
  - **Trip:** holds the latched pose in Mode P (CSP), on the procedure clamp.
  - **Training data:** collected in Mode T, it is tied to the calibration and kp/kd it ran with. The node logs kp/kd at start; keep both fixed for a collection campaign.
- **Quest mapping** (`teleop.QuestMapper`) uses a clutch.
  - **Grip pressed:** the node records where the controller and tool0 are.
  - **While held:** tool0 follows the controller's motion since that moment. Translation is scaled by `--scale`; rotation is 1:1. Both are mapped from the OpenXR stage frame into `base_link` through `R_XR_TO_BASE`.
  - **Released:** the target freezes, so you can re-grip anywhere to ratchet.

## What's real and what's placeholder

| Piece | Status |
|---|---|
| Kinematic tree, joint axes and ranges, link masses, COMs, full inertias | **Real**, straight from the URDF (CAD export) |
| Wrist parallelogram | **Real**, as the URDF models it: crank and rod are mimic joints of `wrist_pitch` (+1 / −1), MuJoCo joint equalities. The rod-to-link6 loop closure isn't modelled (the URDF doesn't either) |
| flange / tool0 frames | **Real**, as sites |
| Torque limits | **Real**: each joint's `rt_max_torque_nm` from `arm01.yaml` |
| IK | **Real**: `arm_stack.model.ik.IKTracker`, imported |
| Mirror path | **Real** controller interface (`~/joint_position`, `~/joint_state`). **Not yet run on the arm** |
| Mirror in Mode T (`--mirror-mode T`) | **Real** controller interface (`~/command`, the same encoding the `arm` procedures use). **Not yet run on the arm** |
| Drive loop gains in the sim (`sim.KP`, `sim.KD`) | **Placeholder**: stiff PD, not identified from the drives (needs step responses on the arm) |
| Link masses, COMs, joint springs | **Fitted** (latest calibration's gravity stage). Rotational inertias are the CAD's, rescaled with the fitted mass |
| Friction | **Fitted** Coulomb + viscous per joint. No stiction / Stribeck |
| Armature (reflected rotor inertia) | **Placeholder** (`mjcf.ARMATURE`) |
| Self-collision | **On**, convex hulls of the CAD meshes. `mj check` lists what it finds; hulls are fuller than the real parts, so a reported contact may be a near miss |
| Scene / objects | Plain shapes from `--scene`; default floor below reach. No objects modelled yet |
| Quest transport | **Placeholder.** The node expects `quest/right/pose` (`geometry_msgs/PoseStamped`, OpenXR stage frame) and `quest/right/grip` (`std_msgs/Bool`). Nothing publishes those yet; pick a bridge (OpenXR app with ROS-TCP / rosbridge, ALVR + a small publisher, ...) |
| XR-to-robot frame (`R_XR_TO_BASE`) | **Placeholder**: assumes the operator faces the arm's +x. Check with the headset |
| Gripper | **Not modelled** (none installed yet) |

## Next steps (not done)

- Pick the Quest bridge and publish the two topics. Confirm `R_XR_TO_BASE` and `--scale` with a person in the headset.
- Identify the drive loop (step responses on the arm) to replace `sim.KP` / `KD`.
- With the gripper: its URDF / CAD, a gravity refit (picked up automatically), and the objects to grab as scene entries.
- Add data recording for training (sim and real joint states, targets, later camera images).
