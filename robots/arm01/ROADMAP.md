# arm01 roadmap

**Goal:** Quest teleop that moves the arm accurately under load, through the same pipeline the
humanoid will use: an RL policy on the drives' MIT PD, trained in a sim whose actuators are
fitted by PACE.

A phase is done when its exit criteria are measured on hardware.

## Rules

- **One law.** MIT PD in the drive: tau = kp(q* − q) + kd(qd* − qd) + tau_ff. The policy, teleop,
  safety hold and sim all use it.
- **Characterize, don't hand-tune.** Measured actuator parameters go into the sim. No more
  feedforward tuning for smoothness.
- **Payload is estimated online,** never edited into the URDF.
- **Keep:** calibration (zero, kinematics, gravity, Kt), safety (caps, limits, keep-outs,
  watchdog, rest on Ctrl-C), telemetry (`arm torques`, MCAP).
- **Freeze:** Cartesian paths, show/wave, per-command motion scripts, hand-tuned friction
  feedforward, and CSP outside bring-up.

## Platforms

| | Dev PC | Target (Rockchip, Armbian) |
|---|---|---|
| Kernel | PREEMPT_DYNAMIC | PREEMPT_RT |
| Rate | 250 Hz | 1 kHz |
| Observation age (q, tau) | 4–7 ms | ~1–2 ms expected |
| Action delay (send → applied) | 1–3 ms | ~1 ms expected |

Bus: EtherCAT, RMD-X drives. Measured timing (7 launches, 11-30 to 12-02):
- SYNC0 phase is stable; the write lands 0.75–1.8 ms before SYNC0 on every launch.
- Drift is 0 ppm, jitter p99 is 0.05–0.1 ms, and rare spikes reach 0.2–1.8 ms.

Observation age and action delay are modelled separately everywhere: PACE, sim, send-ahead.
Delays are re-fitted on the target. Armature and friction carry over.

## Phase 0: Timing

1. RT priority for the control thread: SCHED_FIFO, pinned CPU, mlockall. The `rtprio` limit needs sudo.
2. `arm latency`: write phase vs SYNC0, observation age, action delay, p99 jitter, longest stall,
   missed and dropped cycles.
3. On the Rockchip, early: a 30 min 1 kHz MIT run checking every drive every cycle (sent 607A vs
   the drive's response). 1 kHz dropped targets on 11-24 on the dev PC; the expected cause is non-RT jitter.
4. Only if the Rockchip still misses cycles: a DC/SYNC0 lock in `ethercat_driver_ros2`. That
   needs an explicit OK, and it isn't small (DC start time is set in activateBus(), and
   ros2_control's phase differs). If drives still drop targets after that, escalate to the vendor.

**Exit**
- Dev PC: spikes gone, timing stable across 5 launches, 0 missed cycles in 10 min.
- Rockchip: 1 kHz, action delay ≤ 2 ms, p99 wake-up ≪ 1 ms, 0 missed or ignored cycles in 30 min.

## Phase 1: PACE in MIT form

Port `arm pace` (stage 9) from CSP to MIT, as in the ETH paper and RP1 §4.2.3:
- Chirp one joint at a time through MIT with known kp/kd; the other joints hold.
- Replay in the training sim with the identical law. The action delay is applied after the PD and
  the torque clamp, with a speed-dependent torque–speed envelope.
- Fit per joint: armature, viscous friction, Coulomb friction and encoder bias, plus one shared
  action delay (4n + 1). Add breakaway and load-dependent friction only if residuals demand it.
- Run with no load and with 5 lb. Deployment logs are also fit data.
- Delete the CSP drive-gain fitting.

**Exit:** held-out chirp RMS under 10 % of the amplitude on every joint. The fitted delay matches
Phase 0. Sim and hardware give the same stutter table for the same move.

## Phase 2: Sim parity and payload estimate

1. arm01 in the training sim: fitted masses, PACE actuators, the MIT law, caps, keep-outs, the
   control rate and a 50 Hz policy step.
2. Online payload: tau_meas − g(q) = Y(q)·[m, m·c], using `gravity_first_moment_regressor`.
   Updated on grasp and release or while slow or holding. Published as an observation.

**Exit:** logged runs replayed in sim within the Phase 1 tolerance. The 5 lb payload is recovered
within 5 % on mass and 1 cm on centre of mass.

## Phase 3: RL policy

arm01 is the upper-body slice of the humanoid's whole-body tracker, which takes sparse EE targets
(Quest head and hands, SONIC-style).

- **Action:** a residual on IK joint targets at 50 Hz, tracked by the drive's PD (ULC-style).
  Before training the real policy, compare against an incremental-EE action in sim.
- **Observations:** q, qd and the last actions (history), target pose, measured EE pose, joint
  torque and the payload estimate.
- **Randomization** around the PACE fit: hand payload 0 to rated with random centre of mass,
  friction and armature spread, both delays with their jitter, and kp/kd.

**Exit (no load and 5 lb):** EE p95 < 2 cm and < 2°, then < 1 cm, stretch 5 mm. Stutter at or below
half the CSP baseline. No cap or keep-out trips.

Precedent:
- ULC: residual arm actions, wrist mass randomized 0–2 kg, beats FALCON, AMO and HOMIE in sim.
- HERO: about 2.4 cm EE error; EE-mass randomization was required.
- Fixed arms: sub-cm with RL, mm-level only as residual RL over a model-based controller.
- None of these use PACE-grade actuator fits.

## Phase 4: Quest teleop

- The arm node takes timestamped Quest EE targets (50–90 Hz), filters them, and sends them to
  the policy with send-ahead equal to the action delay plus PD lag.
- One MCAP per episode: targets, measured EE, joint state, payload estimate, cameras. EE actions
  in UMI-compatible form.

**Exit:** an operator places a 5 lb object at marked targets with p95 < 2 cm (then 1 cm). 30 min
sessions with no trips.

## Arm node

One long-running node between every target source (Quest, policy, tests) and `arm_controller`.
It owns the policy loop, the payload estimate, target timestamps, arbitration and logging. The `arm`
commands become its clients; calibration keeps its own loops. It grows through Phases 2–4.

## Humanoid outlook

- Precedented: whole-body tracking from Quest targets, 1–2 kg per hand, 2–5 cm EE error in the
  world frame, about 1 cm standing.
- mm targets apply to arm01 only. Humanoid precision comes from vision in the loop.
- Risks:
  - 20–36:1 RMD-X gearing on the legs, against the 9–15:1 QDD typical of legged RL.
  - Thermal limits of X4-class joints under sustained load.
  
  Both must be in the sim.

## Order

0 → 1 → 2 → 3 → 4. The payload estimate can start alongside Phase 1. The humanoid repeats
Phases 0–2 per actuator model.

## References

- Bjelonic, Tischhauser, Hutter, *Towards bridging the gap* (PACE), arXiv 2509.06342.
- RoboParty RP1 White Paper (2026-10): §3.1 rates and RT, §3.3.3 latency records, §4.2.3 PACE.
- ULC, arXiv 2507.06905. HERO, arXiv 2602.16705.
- Chi et al., *Universal Manipulation Interface*, arXiv 2402.10329.
- OpenArm docs: MIT kp 240 / kd 3 at 1 kHz on similar gear ratios.
