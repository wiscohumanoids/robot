"""`arm <stage> [--sim]`: one command per calibration stage.

  arm reference                  save the resting encoder pose as relative zero; no motor enabling
  arm commission --write-config  passive encoder direction/scale, zeros and usable limits;
                                  stop ROS first and follow the physical angle-reference prompts
  arm autocal                    capture the start, check motion and fit gravity in a bounded envelope;
                                  manages its own arm launch and holds position afterward

  arm bringup | indicator | zero | limits | kt | gravity | friction | latency | pivot | plate
  arm mocap-calib | pace | mocap-repeat | repeat [--indicators] [--approach both] [--mode T] | validate
  arm all --sim [--no-mocap]    every stage in order on one sim arm (the simulation gate);
                                with mocap: mocap-calib + mocap-repeat, without: plate +
                                the indicator cube (repeat, validate)
  arm rig --arm bench01 --serial SN [--model x4_36]
                                lever rig characterization of one actuator: zero, kt, gravity
                                (lever COM), friction, latency, stored per serial
  arm float [--lock J,..] [--friction-gain G] [--damping D] [--payload KG@x,y,z]
            [--duration S] [--record [PATH]]
                                teach / hand-guide in gravity comp (control/float_mode.py)
  arm impedance [J1..J7 deg] [--kp-scale S] [--kd-scale S] [--spring-fraction F] [--speed V]
                [--payload KG@x,y,z] [--duration S]
                                joint impedance (RT Mode T spring-damper + gravity comp) about the
                                current pose, or along a min-jerk path to the goal (control/impedance.py)
  arm show [--waves N] [--swing-s S] [--show-scale F] [--payload KG@x,y,z] [--procedure-clamp] | arm show --save-pose reach|wave | arm show --gripper-stops
                                wishbone demo: rest + open, wave, reach out toward the audience,
                                close on the wishbone, hold while it breaks, rest (control/show.py)
  arm joint-test [JOINTS] [--amp-deg A] [--speed V] [--yes]
                                one joint at a time: +-A deg and back with the rest held,
                                trips on lag, on another joint moving, or on overspeed;
                                run it first whenever the hardware changed (control/joint_test.py)
  arm payload [--mass KG] [--name NAME] [--no-baseline]
                                measure a load's mass and centre of mass: poses without it, then
                                with it; saves robots/<robot>/payloads/<arm>/NAME.yaml for --payload NAME
  arm gravity-check [--payload KG@x,y,z]
                                float drift -> gravity residual per joint, and the largest
                                friction help that does not creep (float_friction_gain)
  arm telemetry --cyclic        start live joint position and drive status with motor enabling off
  arm telemetry --log-angles CSV  save labeled poses from live feedback (Ctrl-C to finish)
  arm status                    latest calibration version and what it holds
  arm reset-faults              re-enable faulted drives (the controller holds them where they are)
  arm guard                     (started by arm01.launch.py) on a drive fault: reset it once, then rest
  arm torques                   live per-joint torque table (measured, sent, cap, vs rating), logged to CSV; read-only
  arm rest                      move a running, powered arm to the hanging rest pose and hold it
  arm autocal --cad-align       re-zero the latest stop-zero so its measured stops sit on the
                                CAD stop angles, with the joint table's current directions
  arm export pace SESSION.mcap OUT
  arm export lerobot OUT SESSION.mcap [...]

Each stage prints its report and, if it passed, writes a new calibration
version (robots/<robot>/calibration/<arm>/<date>_v<N>.yaml; --sim writes to a separate sim
store so sim runs never mix with the arm's files). --force writes a failing
stage too, for debugging. Stage commands record MCAP sessions in --log-dir
with the calibration version in their metadata. Autocal stores its measured
holding torques and validation results in the calibration YAML.

Hardware stage commands use a running arm01.launch.py. Autocal starts its own
launch. Passive commission uses an idle EtherCAT master with the arm launch
stopped. --sim needs Pinocchio and numpy. --arm takes a path or a joint config name under robots/*/config/
(e.g. --arm bench01, the single-joint lever rig). Stages that need more
joints than the arm has (pivot, mocap, validate on the 1-joint rig) report
SKIP.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import importlib
import os
import re
import sys
import tempfile
import time
import zlib
from typing import Dict, List

import numpy as np
import yaml

from .config import CalibrationStore, calibration_hash, git_sha, load_arm
from .model.robot import ArmModel

STAGES = [
    ('bringup', 'bringup'), ('indicator', 'indicator'), ('zero', 'zero'), ('limits', 'limits'),
    ('kt', 'torque_constant'),
    ('gravity', 'gravity'), ('friction', 'friction'), ('latency', 'latency'), ('pivot', 'pivot'),
    # the kinematic stages (plate / mocap-calib) give PACE the joint stiffness
    ('plate', 'plate'), ('mocap-calib', 'mocap_calib'), ('pace', 'pace'), ('mocap-repeat', 'mocap_repeat'),
    ('repeat', 'repeat'), ('validate', 'validate'),
]
MODULES = dict(STAGES)
MODULES['gravity-check'] = 'gravity_check'     # a check, not part of `arm all`
MODULES['payload'] = 'payload'                 # measures a load; writes no calibration
# Stages that need an assembled arm: fewer joints -> SKIP with the reason.
MIN_JOINTS = {'pivot': 4, 'plate': 6, 'mocap-calib': 6, 'mocap-repeat': 6, 'repeat': 6, 'validate': 6}
# Lever rig characterization, per actuator: zero (lever level), Kt on the hook masses, the lever's
# COM (friction subtracts its gravity), friction, latency.
RIG_STAGES = ['zero', 'kt', 'gravity', 'friction', 'latency']
RIG_KT_LINEARITY = 0.05
RIG_FRICTION_R2 = 0.9
SIM_ROOT = os.path.join(os.path.expanduser('~'), '.cache', 'arm_stack', 'sim_calib')


def build_model(arm, calibration) -> ArmModel:
    """Pinocchio model with the calibration applied; refuses a relative reference (no URDF angles)."""
    if calibration.get('coordinate_frame') == 'relative':
        raise ValueError('This reference uses relative angles, not URDF angles. '
                         'CAD gravity and kinematic stages need a registered physical pose first.')
    model = ArmModel(arm.urdf, arm.names, home=arm.home)
    model.apply_calibration(calibration, arm.link_masses_kg)
    soft = calibration.get('soft_limits_rad') or {}
    for i, n in enumerate(arm.names):
        lo, hi = (soft.get(n) or [None, None])
        if lo is not None:
            model.lower[i] = lo
        if hi is not None:
            model.upper[i] = hi
    return model


ACCEL_FF_CAP_FRACTION = 0.25   # accel feedforward cap, of each joint's rt_max_torque_nm


def make_client(args, arm, calibration):
    client = _make_client(args, arm, calibration)
    if not getattr(args, 'no_accel_ff', False):
        # move_to adds M(q) qdd of its path to tau_ff (control/motion.py accel_torque)
        client.accel_ff_model = build_model(arm, calibration)
        client.accel_ff_cap = ACCEL_FF_CAP_FRACTION * np.array([j.rt_max_torque_nm for j in arm.joints], float)
    return client


def _make_client(args, arm, calibration):
    """The simulated arm (with seeded errors) for --sim, otherwise the ROS client to the running controller."""
    if args.sim:
        from .sim.arm_sim import SimArm, SimErrors
        # each actuator serial gets its own unit-to-unit errors
        seed = args.seed + (zlib.crc32(args.serial.encode()) % 100000 if args.serial else 0)
        errors = SimErrors.random(arm.n, seed=seed, scale=args.error_scale)
        return SimArm(arm, calibration, errors, seed=seed, mocap_enabled=not getattr(args, 'no_mocap', False))
    from .hw.ros_client import RosArmClient
    power_on = None
    if args.powered_at:
        # seconds ago the drives were powered, e.g. --powered-at 1200
        power_on = time.monotonic() - float(args.powered_at)
    client = RosArmClient(arm, calibration, power_on_monotonic=power_on)
    if getattr(args, 'no_mocap', False):
        client.mocap = lambda: None
    return client


REST_SPEED = 0.25    # rad/s peak: the first move after a launch, from wherever the arm hangs
# RT clamps (the default on RT_CLAMP_STAGES since 2026-12-04; --procedure-clamp turns them off):
# the rest move keeps the gravity feedforward (and the sticky payload). Without it a lift with
# the load out at full reach would drop its whole holding torque onto the drive loop in one cycle
# when the rest move starts.
REST_GRAVITY_FF = False
RT_CLAMP_STAGES = ('goto', 'goto-xyz', 'goto-pose', 'joint-test', 'rest', 'show')


def cmd_rest(arm, calibration, client, park=False):
    """Move a running, powered arm slowly to rest, the hanging pose stop-zero starts from and
    returns to (J1 +90 deg, every other joint 0, elbow straight; 3 deg inside the soft limits),
    and leave it there: the controller holds the last target after the commands stop.
    park (hardware): then close the gripper to its park position, a sliver short of closed."""
    try:
        rc = go_to_rest(arm, calibration, client)
        if park and rc == 0:
            from .control.show import park_gripper
            print(park_gripper(arm, client))
        return rc
    finally:
        client.close()


def set_payload(client, text):
    """Put --payload in the controller's gravity comp (sticky until changed; '0' clears)."""
    from .control.float_mode import parse_payload
    from .hw.client import Command
    pl = tuple(float(x) for x in parse_payload(text))
    client.send(Command(mode='P', q=client.state().q.copy(), payload=pl))
    client.step(client.cmd_dt)
    print('payload %.2f kg at %s m in tool0 (in the gravity comp, sticky)' % (pl[0], list(pl[1:]))
          if pl[0] > 0 else 'payload cleared')


def set_payload_or_close(client, text):
    """set_payload, closing the client if it raises (a faulted drive): an open ROS node
    at exit aborts the process ("terminate called without an active exception")."""
    try:
        set_payload(client, text)
    except BaseException:
        client.close()
        raise


def rest_pose(arm, model):
    """The hanging rest pose, 3 deg inside the soft limits."""
    from .calib.common import DEG
    from .calib.stop_zero import rough_pose
    margin = np.minimum(3 * DEG, 0.2 * (model.upper - model.lower))
    return np.clip(rough_pose(arm, 'hanging'), model.lower + margin, model.upper - margin)


def go_to_rest(arm, calibration, client) -> int:
    """cmd_rest without closing the client. Ctrl-C during the move stops it; the
    controller then holds where the arm is."""
    from .calib.common import DEG, keep_out_route
    from .control.motion import move_to
    from .hw.client import Command
    try:
        home = rest_pose(arm, build_model(arm, calibration))
        q = client.state().q.copy()
        print('Moving to rest at %.2f rad/s:' % REST_SPEED)
        for n, a, b in zip(arm.names, q, home):
            print('  %-15s %+7.1f -> %+7.1f deg' % (n, a / DEG, b / DEG))
        # A joint can start a little past its soft limit (wrist_pitch rests against its stop,
        # 3 deg outside). The path is a straight line from where it is to home inside the
        # limits, so let the targets pass them instead of snapping the first one inside.
        # A straight line that crosses the shoulder keep-out goes round its corner instead
        # (see keep_out_route); each leg carries on from the last leg's goal.
        route = keep_out_route(arm.keep_out, q, home)
        if len(route) > 1:
            print('  via %s deg (round the keep-out)' % np.round(route[0] / DEG, 1).tolist())
        # MIT (2026-12-02): always keep the gravity feedforward. The hold before this move
        # includes it and kp is all that holds the arm, so dropping it here dropped the
        # arm by gravity / kp in one cycle (bare J2 from 45 deg: 2.6 deg behind the whole
        # way down; ~15 deg with the 5 lb at reach). REST_GRAVITY_FF is the CSP rule.
        gff = REST_GRAVITY_FF or bool(getattr(client, 'mit', False))
        client.send(Command(mode='P', q=q, gravity_ff=gff, ignore_soft_limits=True))
        start = None
        for k, goal in enumerate(route):
            move_to(client, goal, max_speed=REST_SPEED, settle=0.5 if k == len(route) - 1 else 0.0,
                    gravity_ff=gff, ignore_soft_limits=True, q_start=start)
            start = goal
        print('At rest; the controller keeps holding.')
        return 0
    except KeyboardInterrupt:
        print('Rest move stopped; the controller holds where it is.')
        return 1


def cmd_goto(args, arm, calibration, client):
    """arm goto J1..J7 (deg) | arm goto-xyz X Y Z (m) | arm goto-pose X Y Z (m) R P Y (deg):
    move there and keep holding. Ctrl-C during the move goes to rest (--no-rest: holds there)."""
    from .control import goto
    try:
        vals = [float(v) for v in args.paths]
    except ValueError:
        print('goto: numbers only, got %s' % ' '.join(args.paths))
        return 2
    model = build_model(arm, calibration)
    try:
        if args.stage == 'goto':
            plan = goto.plan_joints(model, arm.keep_out, vals)
        elif args.stage == 'goto-pose':
            plan = goto.plan_pose(model, arm.keep_out, vals, client.state().q)
        else:
            plan = goto.plan_xyz(model, arm.keep_out, vals, client.state().q)
        if args.mode == 'T':
            rc = goto.run_mode_t(args, arm, model, client, plan, speed=args.speed or goto.GOTO_SPEED)
        else:
            rc = goto.run(model, arm.keep_out, client, plan, arm.names, speed=args.speed or goto.GOTO_SPEED)
        return rest_after_interrupt(args, arm, calibration, client, rc)
    finally:
        client.close()


def rest_after_interrupt(args, arm, calibration, client, rc):
    """Ctrl-C (rc 130) on hardware ends at rest like every stage, unless --no-rest."""
    if rc == 130 and not args.sim and not args.no_rest:
        go_to_rest(arm, calibration, client)
    return rc


def session_meta(arm, store, calibration, client, operator):
    """Metadata stored with every recorded session: arm, joints, calibration and code versions, operator."""
    return {
        'arm': arm.arm, 'joint_names': arm.names,
        'calibration_version': calibration.get('version'),
        'calibration_hash': calibration_hash(store.latest_path()),
        'joint_config_hash': arm.hash(), 'git_sha': git_sha(),
        'time_since_power_on_s': client.time_since_power_on(), 'operator': operator,
        'actuator_serial': store.serial, 'actuator_models': [j.model for j in arm.joints],
        'started': dt.datetime.now().isoformat(timespec='seconds'),
    }


def update_joint_config(path: str, updates: Dict[str, Dict]) -> List[str]:
    """Targeted edit of per-joint `direction:` (bringup) and `float_friction_gain:`
    (gravity-check) lines in the joint YAML, keeping comments. A missing
    float_friction_gain line is added under the joint's name. The arm-level
    `repeatability_tuning:` block (mocap-repeat) is replaced, or appended."""
    done = []
    if not any((updates.get(k) or {}) for k in ('direction', 'float_friction_gain', 'repeatability_tuning')):
        return done
    text = open(path).read()
    tuning = updates.get('repeatability_tuning') or {}
    if tuning:
        block = 'repeatability_tuning:   # written by `arm mocap-repeat --write-config`\n' + ''.join(
            '  %s: %s\n' % (k, ('%.4g' % v) if isinstance(v, float) else v) for k, v in tuning.items())
        pat = re.compile(r'^repeatability_tuning:[^\n]*\n(?:[ \t]+[^\n]*\n)*', re.M)
        text, k = pat.subn(lambda m: block, text, count=1)
        if not k:
            text = text.rstrip('\n') + '\n\n' + block
        done.append('repeatability_tuning -> %s' % ', '.join('%s %s' % kv for kv in tuning.items()))
    for joint, value in (updates.get('direction') or {}).items():
        pat = re.compile(r'(-\s*name:\s*%s\b(?:(?!\n\s*-\s*name:).)*?\n\s*direction:\s*)(-?1)' % re.escape(joint),
                         re.S)
        text, k = pat.subn(lambda m: m.group(1) + str(int(value)), text, count=1)
        if k:
            done.append('%s direction -> %+d' % (joint, value))
    for joint, value in (updates.get('float_friction_gain') or {}).items():
        v = '%.2f' % float(value)
        pat = re.compile(r'(-\s*name:\s*%s\b(?:(?!\n\s*-\s*name:).)*?\n\s*float_friction_gain:[ \t]*)([^\s#]+)'
                         % re.escape(joint), re.S)
        text, k = pat.subn(lambda m: m.group(1) + v, text, count=1)
        if not k:
            pat = re.compile(r'^([ \t]*-[ \t]*)(name:[ \t]*%s\b[^\n]*\n)' % re.escape(joint), re.M)
            text, k = pat.subn(lambda m: m.group(0) + ' ' * len(m.group(1)) + 'float_friction_gain: %s\n' % v,
                               text, count=1)
        if k:
            done.append('%s float_friction_gain -> %s' % (joint, v))
    with open(path, 'w') as f:
        f.write(text)
    return done


def run_stage(name, args, arm, store, client, recorder=None, extra=None):
    """Run one stage (or skip it when the arm has too few joints), print its report, and write a passing result."""
    from .calib.common import StageContext, skipped
    need = MIN_JOINTS.get(name)
    if need and arm.n < need:
        result = skipped(name, 'skipped: needs an assembled arm (>= %d joints); %s has %d'
                         % (need, arm.arm, arm.n))
        print(result.report())
        if recorder is not None:
            recorder.event('stage_skipped', stage=name, reason=result.lines[0])
        return result
    calibration = store.latest()
    if args.sim and hasattr(client, 'reload_calibration'):
        client.reload_calibration(calibration)
    ctx = StageContext(arm=arm, client=client, calibration=calibration, model=build_model(arm, calibration),
                       sim=args.sim, quick=args.quick, log=recorder,
                       rng=np.random.default_rng(args.seed))
    mod = importlib.import_module('arm_stack.calib.' + MODULES[name])
    if recorder is not None:
        recorder.event('stage_start', stage=name, calibration_version=calibration.get('version'))
    t0 = time.monotonic()
    result = mod.run(ctx, **(extra or {}))
    print(result.report())
    print('  (%.1f s)' % (time.monotonic() - t0))
    if recorder is not None:
        recorder.event('stage_end', stage=name, passed=result.passed)
    path = None
    if result.writes and (result.passed or args.force):
        path = store.write(name, result.writes)
        print('  wrote %s' % path)
        if store.pin is not None:
            print('  (built on v%d, the pinned version; it is now the newest. Restart the launch without '
                  'calib_version to load it)' % store.pin)
    elif result.writes:
        print('  not written (failed; --force to write anyway)')
    if result.joint_config_updates:
        if args.write_config and not args.sim:
            for line in update_joint_config(arm.path, result.joint_config_updates):
                print('  joint config: ' + line)
        elif any(result.joint_config_updates.values()):
            print('  joint config changes (apply with --write-config): %s' % result.joint_config_updates)
            if args.sim and result.joint_config_updates.get('repeatability_tuning'):
                # the operator applies the tuning before validating; in sim do it in memory
                arm.raw['repeatability_tuning'] = dict(result.joint_config_updates['repeatability_tuning'])
                print('  (sim) repeatability_tuning applied in memory for the stages that follow')
    if name == 'gravity' and not args.sim:
        # keep the measured poses and torques whether or not the fit passed (a rerun costs
        # ten minutes of arm time; the data can be refit offline)
        import time as _time
        log_dir = getattr(args, 'log_dir', None) or os.path.join(os.path.expanduser('~'), 'arm_logs')
        os.makedirs(log_dir, exist_ok=True)
        report = os.path.join(log_dir, 'gravity_%s.yaml' % _time.strftime('%Y%m%d_%H%M%S'))
        with open(report, 'w') as f:
            yaml.safe_dump({'passed': result.passed, 'calibration': store.latest_path(),
                            'lines': result.lines, 'flags': result.flags,
                            'metrics': _plain(result.metrics)}, f, sort_keys=False)
        print('  data %s' % report)
    if name == 'validate':
        target = path or store.latest_path()
        if target:
            report = os.path.splitext(target)[0] + '_validate_report.yaml'
            with open(report, 'w') as f:
                yaml.safe_dump({'passed': result.passed, 'lines': result.lines, 'flags': result.flags,
                                'metrics': _plain(result.metrics)}, f, sort_keys=False)
            print('  report %s' % report)
    return result


def _plain(o):
    """Convert numpy values in nested containers to plain Python for YAML."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    return o


def cmd_status(args):
    """`arm status`: print the newest calibration version and what it holds."""
    arm = load_arm(args.arm, model=args.model, serial=args.serial)
    store = CalibrationStore(arm, args.calib_root or (SIM_ROOT if args.sim else None), store_serial(arm),
                             pin=args.calib_version)
    path = store.latest_path()
    if not path:
        print('%s: no calibration yet in %s' % (arm.arm, store.dir))
        return 0
    cal = store.latest()
    print('%s%s: v%s (%s, stage %s) %s' % (arm.arm, ' actuator %s' % store.serial if store.serial else '',
                                           cal.get('version'), cal.get('date'), cal.get('stage'), path))
    print('  coordinates: %s%s' % (cal.get('coordinate_frame', 'urdf'),
          (' (bounded position mode; local holding-torque fit)'
           if (cal.get('commissioning') or {}).get('relative_motion') else
           ' (position holding only; gravity and travel limits uncalibrated)')
          if cal.get('coordinate_frame') == 'relative' else ''))
    if cal.get('joint_config_hash') != arm.hash():
        print('  Joint configuration changed since this calibration.')
        if (cal.get('commissioning') or {}).get('method') == 'passive_relative_reference':
            print('  Run arm autocal from the supported resting pose to capture the updated reference.')
    for key in ('local_gravity', 'zero_offsets_rad', 'soft_limits_rad', 'kt_output_nm_per_a', 'link_inertials', 'friction',
                'latency_ms', 'joint_stiffness_nm_per_rad', 'kinematic_overlay', 'pace', 'validation'):
        v = cal.get(key)
        filled = bool(v) and (not isinstance(v, dict) or any(x not in (None, [None, None], {}) for x in v.values()))
        print('  %-28s %s' % (key, 'set' if filled else '-'))
    return 0


def store_serial(arm):
    """Actuator serial for a 1-joint (bench) arm: --serial or the joint row's `serial`."""
    serials = [j.serial for j in arm.joints if j.serial]
    if not serials:
        return None
    if arm.n != 1:
        raise SystemExit('--serial / joint serial is for a 1-joint bench arm; %s has %d joints'
                         % (arm.arm, arm.n))
    return serials[0]


def run_rig(args, arm, store, client, recorder):
    """Lever rig characterization of the mounted actuator; writes a per-serial summary."""
    print('rig: %s actuator %s (%s): %s' % (arm.arm, store.serial, arm.joints[0].model, ', '.join(RIG_STAGES)))
    results = {}
    for name in RIG_STAGES:
        results[name] = run_stage(name, args, arm, store, client, recorder)
    cal = store.latest()
    joint = arm.names[0]
    kt_m = results['kt'].metrics.get(joint, {})
    fr_m = results['friction'].metrics.get(joint, {})
    loads = len(kt_m.get('masses_kg') or [])
    kt_ok = bool(results['kt'].passed and loads >= 3 and kt_m.get('linearity', 1.0) < RIG_KT_LINEARITY)
    fr_ok = bool(results['friction'].passed and fr_m.get('r2', 0.0) > RIG_FRICTION_R2)
    gate = bool(kt_ok and fr_ok and all(r.passed for r in results.values()))
    summary = {
        'actuator_serial': store.serial, 'actuator_model': arm.joints[0].model, 'arm': arm.arm,
        'joint': joint, 'date': dt.date.today().isoformat(), 'sim': bool(args.sim),
        'calibration_version': cal.get('version'), 'calibration_file': store.latest_path(),
        'kt_output_nm_per_a': (cal.get('kt_output_nm_per_a') or {}).get(joint),
        'kt_nominal_nm_per_a': arm.joints[0].kt_nominal_nm_per_a,
        'kt_linearity': kt_m.get('linearity'), 'kt_loads_kg': kt_m.get('masses_kg'),
        'kt_per_load': kt_m.get('per_load'),
        'friction': (cal.get('friction') or {}).get(joint), 'friction_r2': fr_m.get('r2'),
        'latency_ms': cal.get('latency_ms'),
        'stages': {n: 'PASS' if r.passed else 'FAIL' for n, r in results.items()},
        'gate': {'kt_linear_3_loads': kt_ok, 'friction_r2_above_0_9': fr_ok, 'met': gate},
    }
    os.makedirs(store.dir, exist_ok=True)
    path = os.path.join(store.dir, 'rig_%s_v%s.yaml' % (summary['date'], cal.get('version')))
    with open(path, 'w') as f:
        f.write('# Written by `arm rig` for actuator %s.\n' % store.serial)
        yaml.safe_dump(_plain(summary), f, sort_keys=False)
    print('RIG %s: Kt %s Nm/A (linear across %d loads: %s), friction R^2 %s (> 0.9: %s), latency %s ms -> '
          'rig gate %s' % (store.serial, _fmt(summary['kt_output_nm_per_a']), loads, 'yes' if kt_ok else 'NO',
                               _fmt(summary['friction_r2']), 'yes' if fr_ok else 'NO',
                               _fmt(summary['latency_ms']), 'MET' if gate else 'NOT MET'))
    print('  summary %s' % path)
    return 0 if gate else 1


def _fmt(v):
    """Number or "-"."""
    return '-' if v is None else '%.4g' % v


def cmd_export(args):
    """`arm export pace|lerobot`: convert recorded sessions."""
    from .log import export
    if args.kind == 'pace':
        print(export.export_pace(args.paths[0], args.paths[1]))
    else:
        print(export.export_lerobot(args.paths[1:], args.paths[0], repo_id=args.repo_id, fps=args.fps))
    return 0


def main(argv=None) -> int:
    """Parse the command line and dispatch to the stage, rig, float, export or status command."""
    p = argparse.ArgumentParser(prog='arm', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=[s for s, _ in STAGES] + ['gravity-check', 'payload', 'float', 'impedance', 'all', 'rig', 'status',
                                                               'export', 'commission', 'autocal', 'reference', 'telemetry', 'rest', 'goto', 'goto-xyz', 'goto-pose', 'wave', 'joint-test', 'show', 'torques',
                                                               'guard', 'reset-faults', 'node'])
    p.add_argument('paths', nargs='*', help='export: kind and files; goto, impedance, repeat: J1..J7 (deg); goto-xyz: X Y Z (m, base frame); goto-pose: X Y Z (m) ROLL PITCH YAW (deg, base frame)')
    p.add_argument('--swing-s', type=float, default=0.6, help='wave: seconds per side-to-side swing')
    p.add_argument('--no-startup-rest', action='store_true', help='node: hold where the arm is at start')
    p.add_argument('--show-scale', type=float, default=None, help='show: speed, fraction of normal (0.1..1)')
    p.add_argument('--waves', type=int, default=3, help='wave: number of waves')
    p.add_argument('--speed', type=float, default=None, help='goto, goto-xyz, goto-pose, impedance: peak joint speed, rad/s (default 0.25)')
    p.add_argument('--mode', choices=('P', 'T'), default='P',
                   help='goto, goto-xyz, goto-pose: P (default) moves in CSP; T moves along the impedance '
                        'path in Mode T (the drive MIT mode on a mit:=true launch), springs at the goal '
                        'for --duration (default 1 s), then holds in Mode P. --kp-scale/--kd-scale apply. '
                        'repeat: T reaches and holds every measured pose in Mode T (no CSP loop), settling '
                        '--duration (default 1 s) at each')
    p.add_argument('--manual-shoulders', action='store_true', help='log externally measured J2 and J3 angles alongside telemetry')
    p.add_argument('--log-angles', metavar='CSV', help='telemetry: capture labeled poses from cyclic feedback')
    p.add_argument('--diagnose-encoders', action='store_true', help='telemetry: compare drive encoder registers with cyclic positions')
    p.add_argument('--cyclic', action='store_true', help='telemetry: start cyclic EtherCAT with drive enabling disabled')
    p.add_argument('--sim', action='store_true', help='run on the sim backend')
    p.add_argument('--quick', action='store_true', help='fewer poses and cycles (smoke runs)')
    p.add_argument('--fit-masses', action='store_true', help='gravity: fit masses and centers of mass together')
    p.add_argument('--fit-kt', action='store_true',
                   help='gravity --fit-masses: also fit a torque scale per loaded joint, written as its Kt')
    p.add_argument('--prior-data', nargs='+', default=None,
                   help='gravity: earlier runs (arm_logs/gravity_*.yaml) whose poses join the fit; held-out '
                        'poses stay this run\'s')
    p.add_argument('--soak-s', type=float, default=None, help='bringup: seconds to check position holding')
    stops = p.add_mutually_exclusive_group()
    stops.add_argument('--record-sweep', action='store_true', help='autocal: record a relative joint sweep to CSV')
    stops.add_argument('--check-encoder', metavar='JOINT', help='compare all encoder readings during a small hand movement')
    stops.add_argument('--verify-stop', metavar='JOINT',
                       help='autocal: compare a hand-seated stop with its reference angle, drives disabled')
    stops.add_argument('--cad-align', action='store_true',
                       help='autocal: put the latest stop-zero\'s measured stops on the CAD stop angles')
    stops.add_argument('--stop-zero', action='store_true',
                   help='autocal: zero each axis against its nearer mechanical stop '
                        '(hardware from a rough home pose; --sim: simulated)')
    p.add_argument('--old-directions', default=None,
                   help='autocal --cad-align: joint table directions when an older stop-zero was measured')
    p.add_argument('--stop-tolerance-deg', type=float, default=None,
                   help='autocal --stop-zero: how far off the rough home pose may be per joint (default 10)')
    p.add_argument('--stop-pose', choices=['home', 'hanging'], default=None,
                   help='autocal --stop-zero: rough starting pose, home_pose_rad or hanging (elbow at 0)')
    p.add_argument('--travel-deg', type=float, default=None,
                   help='autocal: maximum travel on each side, degrees (relative default 10, CAD default 3)')
    p.add_argument('--arm', default='arm01', help='joint config name in robots/*/config/ (arm01, bench01) or a path')
    p.add_argument('--serial', default=None, help='bench: serial of the actuator on the rig')
    p.add_argument('--model', default=None, help='bench: actuator model on the rig (x4_10, x4_36, x6_60, x8_150)')
    p.add_argument('--calib-root', default=None, help='calibration store root (default: the arm\'s robots/<robot>/calibration/)')
    p.add_argument('--calib-version', type=int, default=None,
                   help='use this calibration version instead of the newest; a stage that writes builds '
                        'on it and numbers the result after the newest. Start the launch with the same '
                        'calib_version:=N')
    p.add_argument('--png', default=None, help='torques LOG.csv: save the plot here instead of showing it')
    p.add_argument('--log-dir', default=None, help='MCAP session directory (default ~/arm_logs)')
    p.add_argument('--no-log', action='store_true')
    p.add_argument('--tune-joints', default=None,
                   help='gravity-check: tune the friction gain of these joints only (comma names)')
    p.add_argument('--no-tune', action='store_true',
                   help='gravity-check: drift test only, skip the friction-gain kicks')
    p.add_argument('--no-rest', action='store_true',
                   help='hardware: hold where the stage ends (or Ctrl-C stops it) instead of moving to rest '
                        '(goto, wave, show: only Ctrl-C goes to rest; a finished goto holds its goal)')
    p.add_argument('--seed', type=int, default=0, help='sim error seed and pose sampling')
    p.add_argument('--error-scale', type=float, default=1.0, help='sim: scale of the injected errors')
    p.add_argument('--force', action='store_true', help='write results even if the stage failed')
    p.add_argument('--write-config', action='store_true', help='apply joint config changes (bringup directions)')
    p.add_argument('--powered-at', default=None, help='seconds since the drives were powered on')
    p.add_argument('--operator', default=None)
    p.add_argument('--replay', nargs='*', default=None, help='validate: recorded teleop sessions to replay')
    p.add_argument('--repo-id', default=os.environ.get('HF_NAMESPACE', 'local') + '/arm01-teleop',
                   help='export lerobot: dataset repo id (default: $HF_NAMESPACE/arm01-teleop)')
    p.add_argument('--fps', type=int, default=50)
    p.add_argument('--fresh', action='store_true', help='sim: start from an empty sim calibration store')
    p.add_argument('--static', action='store_true',
                   help='gravity: measure each pose held still (settle, then average; approached from both '
                        'sides) instead of the slow sweeps, which stick-slip on factory drive gains')
    p.add_argument('--fit-tool', action='store_true',
                   help='gravity: keep the calibrated arm, fit only the mass + COM a tool adds to link7')
    p.add_argument('--fit-poses', type=int, default=None,
                   help='gravity: poses the fit uses (default 12)')
    p.add_argument('--test-poses', type=int, default=None,
                   help='gravity: held-out poses it is judged on (default 4)')
    p.add_argument('--from-data', default=None,
                   help='gravity --fit-tool: refit a saved run (arm_logs/gravity_*.yaml) without moving')
    p.add_argument('--save-pose', default=None, help='show: save the arm\'s current pose as reach or wave (wave: its wrist only)')
    p.add_argument('--gripper-stops', action='store_true',
                   help='show: drive the gripper into both hard stops (open, closed: empty gripper) and save them')
    p.add_argument('--amp-deg', type=float, default=None, help='joint-test: jog amplitude, deg (default 5)')
    p.add_argument('--yes', action='store_true', help='joint-test: no Enter between joints')
    p.add_argument('--rom-frac', type=float, default=None,
                   help='joint-test: sweep each joint across this fraction of its soft-limit range (0.5 = half), '
                        'centred on the pose and slid inside the limits; replaces --amp-deg')
    p.add_argument('--keep-going', action='store_true',
                   help='joint-test: note trips (tracking, other joints moving, a held joint over 0.25 rad/s) and '
                        'carry on; stops only past 10 deg, the jogged joint over 2 x peak + 0.2 rad/s, or a held joint over 3.5 rad/s '
                        '(speeds from the position over 30 ms; a speed-reading spike is noted)')
    p.add_argument('--side', choices=('both', 'pos', 'neg'), default=None,
                   help='joint-test: jog only out to the positive (pos) or negative (neg) side and back '
                        '(default both); with --rom-frac 1.0, pos goes to the upper soft limit')
    p.add_argument('--trip-deg', type=float, default=None,
                   help='joint-test: trip on this tracking error and on any other joint moving this far, deg '
                        '(default 2 tracking, 1 other joints); a load test lets the held joints give a little. '
                        'node: trip when a joint stays this far behind its commanded target (default 5)')
    p.add_argument('--no-accel-ff', action='store_true',
                   help='moves: leave out the path-acceleration feedforward M(q) qdd (control/motion.py)')
    p.add_argument('--rt-clamp', action='store_true',
                   help='the default now (2026-12-04) on goto, goto-xyz, goto-pose, joint-test, rest, show; accepted so old '
                        'command lines still run')
    p.add_argument('--procedure-clamp', action='store_true',
                   help='goto, goto-xyz, goto-pose, joint-test, rest, show: clamp to the low procedure limits (max_torque_nm) '
                        'instead of the RT limits (rt_max_torque_nm, 90%% of drive peak, the default); bare arm only')
    p.add_argument('--payload', default=None, help='float, impedance, gravity-check, repeat, goto, joint-test, rest, show: '
                   'KG@x,y,z point mass in tool0 (m), '
                   'or NAME of a load measured by arm payload')
    p.add_argument('--mass', type=float, default=None, help='payload: the load\'s weight from a scale, kg (fits it if omitted)')
    p.add_argument('--name', default='payload', help='payload: save as robots/<robot>/payloads/<arm>/NAME.yaml')
    p.add_argument('--no-baseline', action='store_true',
                   help='payload: skip the pass without the load (uses the gravity model instead; faster, less accurate)')
    p.add_argument('--sim-load', default=None, help='payload --sim: KG@x,y,z the sim hangs on tool0 (the truth to recover)')
    p.add_argument('--lock', default=None, help='float: joints held still (names, indices or 0/1 mask)')
    p.add_argument('--friction-gain', default=None, help='float, impedance: Coulomb help, fraction (< 1; default: '
                   'joint config float_friction_gain, else 0.6); one value or one per joint')
    p.add_argument('--damping', default=None, help='float: viscous damping, Nm s/rad (default: joint config float_damping, else 0)')
    p.add_argument('--duration', type=float, default=None,
                   help='float, impedance: seconds (impedance: after the move; default: until Ctrl-C)')
    p.add_argument('--kp-scale', default=None,
                   help='impedance: stiffness, x joint config kp (0..2.5; default 1); one value or one per joint')
    p.add_argument('--kd-scale', default=None,
                   help='impedance: damping, x joint config kd (>0..1.5; default 1); one value or one per joint')
    p.add_argument('--spring-fraction', type=float, default=None,
                   help='impedance: max spring torque, x the torque clamp (0..1; default 1)')
    p.add_argument('--record', nargs='?', const='', default=None,
                   help='float: record every cycle to MCAP (PATH, or a _teach file in --log-dir)')
    p.add_argument('--no-mocap', action='store_true',
                   help='the client reports no mocap (sim: the plate + indicator-cube chain)')
    p.add_argument('--indicators', action='store_true', help='repeat: measure with the dial-indicator cube')
    p.add_argument('--here', action='store_true',
                   help='repeat: measure the pose the arm is holding now instead of the 5 ISO poses '
                        '(or give J1..J7 in deg)')
    p.add_argument('--lift-mm', type=float, default=0.0,
                   help='repeat: arrive straight down onto each pose from this far above it and leave '
                        'straight up (tool orientation held), so nothing sweeps past the indicator')
    p.add_argument('--warm-min', type=float, default=None,
                   help='repeat: warm-up minutes (default 20; 0 skips it, e.g. right after a warm run)')
    p.add_argument('--approach', choices=['fixed', 'both'], default='fixed',
                   help='repeat: fixed = every pose approached from the same side (ISO RP, hides backlash); '
                        'both = alternate sides per cycle, also reports the gap between them (backlash at the tip)')
    args = p.parse_args(argv)
    if args.record_sweep and args.stage != 'autocal':
        p.error('--record-sweep applies to autocal')
    if args.cyclic and args.stage != 'telemetry':
        p.error('--cyclic applies to telemetry')
    if args.manual_shoulders and not args.log_angles:
        p.error('--manual-shoulders requires --log-angles CSV')
    if args.diagnose_encoders and (args.stage != 'telemetry' or args.log_angles or args.duration is not None):
        p.error('--diagnose-encoders needs interactive telemetry without angle logging')
    if args.log_angles and (args.stage != 'telemetry' or args.duration is not None):
        p.error('--log-angles needs telemetry and runs until Ctrl-C')
    if args.check_encoder:
        if args.stage != 'autocal':
            p.error('--check-encoder applies to autocal')
        from .calib.stop_zero import check_encoder
        return check_encoder(args)
    if args.verify_stop:
        if args.stage != 'autocal':
            p.error('--verify-stop applies to autocal')
        from .calib.stop_zero import verify_stop
        return verify_stop(args)
    if args.cad_align:
        if args.stage != 'autocal':
            p.error('--cad-align applies to autocal')
        from .calib.stop_zero import run_cad_align
        try:
            return run_cad_align(args)
        except (RuntimeError, ValueError, OSError) as error:
            print('cad-align: %s' % error, file=sys.stderr)
            return 1
    if args.stop_zero:
        if args.stage != 'autocal':
            p.error('--stop-zero applies to autocal')
        from .calib.stop_zero import run
        return run(args)
    if args.stage == 'autocal':
        from .calib.autocal import run
        return run(args)
    if args.stage == 'reference':
        from .calib.reference import run
        try:
            return run(args)
        except (RuntimeError, ValueError, OSError) as error:
            print('reference: %s' % error, file=sys.stderr)
            return 1
    if args.stage == 'commission':
        from .calib.commission import run
        try:
            return run(args)
        except (RuntimeError, ValueError, OSError) as error:
            print('commission: %s' % error, file=sys.stderr)
            return 1

    if args.stage == 'telemetry':
        if args.sim:
            p.error('telemetry reads the physical EtherCAT bus')
        from .hw.telemetry import run
        return run(args)
    if args.stage in ('guard', 'reset-faults'):
        if args.sim:
            p.error('%s works on the arm launch' % args.stage)
        from .hw import guard
        return guard.guard(args) if args.stage == 'guard' else guard.reset_faults(args)
    if args.stage == 'torques':
        if args.sim:
            p.error('torques reads the arm launch (/arm_controller/state)')
        from .hw.torque_watch import run
        return run(args)
    if args.stage == 'status':
        return cmd_status(args)
    if args.stage == 'export':
        if len(args.paths) < 3 or args.paths[0] not in ('pace', 'lerobot'):
            p.error('arm export pace SESSION.mcap OUT | arm export lerobot OUT SESSION.mcap [...]')
        args.kind = args.paths[0]
        args.paths = args.paths[1:]
        return cmd_export(args)

    arm = load_arm(args.arm, model=args.model, serial=args.serial)
    for flag in ('rt_clamp', 'procedure_clamp'):
        if getattr(args, flag) and args.stage not in RT_CLAMP_STAGES:
            p.error('--%s applies to %s' % (flag.replace('_', '-'), ', '.join(RT_CLAMP_STAGES)))
    if args.rt_clamp and args.procedure_clamp:
        p.error('--rt-clamp and --procedure-clamp: pick one')
    # RT clamps (90 % of drive peak) are the default on the motion stages (user, 2026-12-04)
    if args.stage in RT_CLAMP_STAGES and not args.procedure_clamp:
        global REST_GRAVITY_FF
        REST_GRAVITY_FF = True
        for j in arm.joints:    # what with_procedure_clamp sends on every command
            j.max_torque_nm = j.rt_max_torque_nm
        print('RT torque clamps %s Nm (90%% of drive peak); rest keeps gravity feedforward' % (
            [round(j.max_torque_nm, 1) for j in arm.joints]))
    if args.stage == 'joint-test' and args.payload is not None and args.procedure_clamp:
        # the procedure clamps (J1/J2 12 Nm) cannot stop a jogged load: 2026-12-01, 5 lb,
        # J1 overran its 61 deg jog end to 40 deg and hit a laptop
        p.error('joint-test --payload cannot use --procedure-clamp: the procedure torque clamps (max_torque_nm) '
                'are too low to stop a loaded arm')
    if args.rom_frac is not None and (args.stage != 'joint-test' or not 0 < args.rom_frac <= 1):
        p.error('--rom-frac applies to joint-test, 0 < F <= 1')
    if args.side is not None and args.stage != 'joint-test':
        p.error('--side applies to joint-test')
    serial = store_serial(arm)
    if args.stage == 'rig':
        if arm.n != 1:
            p.error('arm rig is the single-joint lever rig (--arm bench01); %s has %d joints' % (arm.arm, arm.n))
        if not serial:
            if not args.sim:
                p.error('arm rig needs the actuator serial: --serial SN (label on the housing)')
            serial = 'sim-%d' % args.seed
            arm = load_arm(args.arm, model=args.model, serial=serial)
    args.serial = serial
    root = args.calib_root or (SIM_ROOT if args.sim else None)
    if args.sim and args.fresh:
        root = tempfile.mkdtemp(prefix='arm_sim_calib_')
    if args.calib_version is not None and args.stage in ('autocal', 'commission', 'reference', 'rig', 'all'):
        p.error('--calib-version does not apply to %s (it writes its own calibration)' % args.stage)
    store = CalibrationStore(arm, root, serial, pin=args.calib_version)
    try:
        calibration = store.latest()
    except ValueError as e:
        p.error(str(e))
    if calibration.get('coordinate_frame') == 'relative':
        p.error('Relative reference: position holding only. Gravity, automatic motion and '
                'CAD calibration stages require a registered physical pose first.')
    if not args.sim and (args.stage in ('float', 'impedance', 'gravity-check', 'friction', 'latency') or (
            args.stage in ('goto', 'goto-xyz', 'goto-pose') and args.mode == 'T')):
        if not calibration.get('link_inertials') or not (
                calibration.get('gravity_validation') or {'passed': True}).get('passed') and not (
                calibration.get('gravity_validation') or {}).get('accepted'):
            p.error('Run arm gravity --fit-masses successfully and restart the launch before this stage.')
    if calibration.get('version') in (None, 0) and not args.sim and args.stage not in (
            'bringup', 'indicator', 'zero', 'all', 'rig'):
        print('warning: no calibration file yet for %s; run arm bringup and arm zero first' % arm.arm)
    if args.stage == 'node':
        if args.sim:
            p.error('arm node runs with the arm launch (it is started by arm01.launch.py)')
        from .hw import arm_node
        meta = {'arm': arm.arm, 'joint_names': arm.names, 'calibration_version': calibration.get('version') or 0,
                'calibration_hash': calibration_hash(store.latest_path()), 'joint_config_hash': arm.hash(),
                'git_sha': git_sha(), 'operator': args.operator or getpass.getuser(), 'actuator_serial': store.serial,
                'actuator_models': [j.model for j in arm.joints], 'kind': 'arm node session',
                'started': dt.datetime.now().isoformat(timespec='seconds')}
        return arm_node.run(args, arm, calibration, meta)
    if args.stage == 'rest' and not args.sim:
        from .hw.ros_client import RosArmClient
        # started with the launch: the drives can take a minute to reach OP
        client = RosArmClient(arm, calibration, node_name='arm_rest', state_timeout=180.0)
        if args.payload is not None:
            set_payload_or_close(client, args.payload)
        return cmd_rest(arm, calibration, client, park=True)
    client = make_client(args, arm, calibration)
    if args.payload is not None and args.stage in RT_CLAMP_STAGES:
        set_payload_or_close(client, args.payload)
    if args.stage == 'rest':
        return cmd_rest(arm, calibration, client)
    if args.stage in ('goto', 'goto-xyz', 'goto-pose'):
        return cmd_goto(args, arm, calibration, client)
    if args.stage == 'show':
        from .control import show
        try:
            model = build_model(arm, calibration)
            rc = show.run(args, arm, calibration, client, model,
                          lambda: go_to_rest(arm, calibration, client), rest_pose(arm, model))
            return rest_after_interrupt(args, arm, calibration, client, rc)
        finally:
            client.close()
    if args.stage == 'wave':
        from .control import wave
        try:
            home = rest_pose(arm, build_model(arm, calibration))
            rc = wave.run(client, home, arm.keep_out, waves=args.waves, swing_s=args.swing_s)
            return rest_after_interrupt(args, arm, calibration, client, rc)
        finally:
            client.close()
    recorder = None
    if not args.no_log or args.record is not None:
        from .log.recorder import Recorder, RecordingClient, SessionRejected
        log_dir = args.log_dir or os.path.join(os.path.expanduser('~'), 'arm_logs')
        name = '%s_%s_%s%s%s.mcap' % (arm.arm, dt.datetime.now().strftime('%Y%m%d_%H%M%S'), args.stage,
                                      '_teach' if args.record is not None else '', '_sim' if args.sim else '')
        meta = session_meta(arm, store, calibration, client, args.operator or getpass.getuser())
        if meta['calibration_version'] is None:
            meta['calibration_version'] = 0
        try:
            recorder = Recorder(args.record or os.path.join(log_dir, name), meta)
            # --record (teaching): every cycle, on the sim too
            client = RecordingClient(client, recorder, every=10 if args.sim and args.record is None else 1)
        except (ImportError, SessionRejected) as e:
            print('warning: not recording (%s)' % e)
            recorder = None

    extra = {}
    if args.stage == 'gravity':
        extra = {'fit_masses': args.fit_masses, 'fit_tool': args.fit_tool, 'from_data': args.from_data,
                 'static': args.static, 'n_fit': args.fit_poses, 'n_test': args.test_poses,
                 'fit_kt': args.fit_kt, 'prior_data': args.prior_data}
    elif args.stage == 'bringup' and args.soak_s is not None:
        if args.soak_s < 0:
            p.error('--soak-s must be nonnegative')
        extra = {'soak_s': args.soak_s}
    if args.stage == 'validate' and args.replay:
        from .log.recorder import command_array, load_session
        trajs = [command_array(load_session(path), 'q')['q'] for path in args.replay]
        extra = {'replay_trajectories': trajs, 'replay_dt': client.cmd_dt}
    if args.stage == 'gravity-check':
        from .control.float_mode import parse_payload
        extra = {'payload': parse_payload(args.payload), 'bisect': not args.no_tune}
        if args.tune_joints:
            extra['joints'] = [arm.names.index(nme.strip()) for nme in args.tune_joints.split(',')]
    elif args.stage == 'repeat':
        from .control.float_mode import parse_payload
        extra = {'indicators': args.indicators, 'approach': args.approach, 'mode': args.mode,
                 'payload': parse_payload(args.payload)}
        if args.warm_min is not None:
            extra['warm_s'] = 60.0 * args.warm_min
        if args.lift_mm:
            extra['lift_m'] = args.lift_mm / 1000.0
        if args.here or args.paths:
            from .calib.common import clear_of_keep_out
            if args.here and args.paths:
                p.error('repeat: give J1..J7 (deg) or --here, not both')
            if args.here:
                q = client.state().q.copy()
                if np.max(np.abs(q - rest_pose(arm, build_model(arm, calibration)))) < np.radians(2):
                    p.error('repeat --here: the arm is at rest. Float it to the spot first '
                            '(arm float --no-rest, Ctrl-C there), then run repeat --here')
            else:
                if len(args.paths) != arm.n:
                    p.error('repeat: need %d joint angles (deg), got %d' % (arm.n, len(args.paths)))
                q = np.radians([float(x) for x in args.paths])
            model = build_model(arm, calibration)
            if np.any(q < model.lower) or np.any(q > model.upper) or not clear_of_keep_out(arm.keep_out, q):
                p.error('repeat: that pose is past a soft limit or in a keep-out zone')
            extra['poses'] = q[None, :]
            if args.lift_mm:
                from .calib.mocap_repeat import hover_pose
                try:                      # checked here, before the stage: a bad spot does not go to rest
                    _, h = hover_pose(model, arm.keep_out, q, args.lift_mm / 1000.0)
                except RuntimeError as e:
                    p.error(str(e))
                print('repeat: approach from %.0f mm above the pose' % (h * 1e3))
        if args.mode == 'T':
            from .control.impedance import config_from_args
            try:
                extra['impedance'], _ = config_from_args(args, arm, build_model(arm, calibration))
            except ValueError as e:
                p.error(str(e))
            extra['settle_s'] = args.duration
    elif args.stage == 'payload':
        from .control.float_mode import parse_payload
        extra = {'mass': args.mass, 'name': args.name, 'baseline': not args.no_baseline,
                 'force': args.force, 'sim_load': parse_payload(args.sim_load)}
    try:
        if args.stage in ('float', 'impedance', 'joint-test'):
            if args.stage == 'float':
                from .control.float_mode import cli_run
            elif args.stage == 'joint-test':
                from .control.joint_test import cli_run
            else:
                from .control.impedance import cli_run
            if args.sim and hasattr(client, 'reload_calibration'):
                client.reload_calibration(calibration)
            return cli_run(args, arm, build_model(arm, calibration), client, recorder)
        if args.stage == 'all':
            if not args.sim:
                p.error('arm all runs on the sim only; run hardware stages one at a time')
            ok = True
            from .calib.common import chain_skip, skipped
            for name, _ in STAGES:
                why = chain_skip(name, client)
                if why:
                    print(skipped(name, why).report())
                    continue
                r = run_stage(name, args, arm, store, client, recorder)
                ok &= r.passed
            print('ALL STAGES %s' % ('PASS' if ok else 'had failures'))
            return 0 if ok else 1
        if args.stage == 'rig':
            return run_rig(args, arm, store, client, recorder)
        r = run_stage(args.stage, args, arm, store, client, recorder, extra)
        return 0 if r.passed else 1
    except KeyboardInterrupt:
        print('\n%s stopped (Ctrl-C)' % args.stage)
        return 130
    finally:
        if recorder is not None:
            print('  session %s' % recorder.path)
        try:
            if not args.sim and not args.no_rest:
                # every hardware stage ends at rest: done, failed or Ctrl-C (a second
                # Ctrl-C stops the rest move and the controller holds where it is)
                try:
                    go_to_rest(arm, calibration, client)
                except KeyboardInterrupt:
                    print('Rest move stopped; the controller holds where it is.')
                except Exception as error:     # bus down, no state: the controller fallback holds
                    print('rest move failed (%s); the controller holds where it is' % error)
        finally:
            client.close()


if __name__ == '__main__':
    sys.exit(main())
