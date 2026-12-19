"""leg_autocal: calibrate ONE Wisco V1 leg, start to finish, stopping at the first problem.

    leg_autocal --side right                     # zero by the powered stop search (default --zeroing stops)
    leg_autocal --side right --zeroing pose      # zero from the hand-held zero pose + gravity / two-stop refinement
    leg_autocal --side right --from powered      # resume at the powered stages
    leg_autocal --side right --until passive_rom # the passive stages only

The leg hangs on the gantry, its line running under `legs.launch.py side:=right master:=N`. The stages, in order:

  feedback only (the launch as started: enable_motion false, drives never switched on)
    preflight         /joint_states live for the leg's six motors, every drive disabled, the launch's calibration known
    directions        no motion: the operator moves each hip / knee joint the way the tool describes (forward, toes left,
                      ...); the encoder must see the URDF's positive direction. Descriptions come from robot.urdf's
                      axes, so they cannot disagree with the model. A flipped joint stops here: fix `direction` in
                      tools/make_leg_table.py, regenerate, restart.
    pose_zero         leg_zero pose: every motor zeroed from the zero pose (twice), a new calibration version
    reload            the operator restarts the launch; the tool waits until it has loaded that version
    ankle_directions  the same direction check for ankle pitch and roll, through linkage.py (needs the zeros)
    passive_rom       leg_rom passive for this leg, report and test-log entry
    knee_stops        the knee seated by hand on both of its stops, twice each: the zero interpolated between the CAD
                      stop angles, and the measured range against CAD (leg_zero_refine.py)
  powered (only after the operator restarts the launch with enable_motion:=true and types the confirmation)
    hold              hold the hanging pose at low stiffness for 3 s: every drive enabled, no fault, tracking
    zero_refine       hip pitch, hip roll and knee held at +/-2/4/6 deg around hanging (knee: around 10 deg bent), each
                      angle approached from both sides; the gravity zero-crossing of the CAD leg gives each zero's
                      error (leg_zero_refine.py)
    zero_proposal     per joint: pose zero, refined zero, delta (flagged over 0.5 deg), source (knee: its two stops when
                      their range agrees with CAD, else gravity; hip yaw keeps its pose zero). Written as a new
                      calibration version only after a typed YES; then the launch is restarted and reloaded
    powered_rom       leg_rom powered on the chosen joints (soft limits only, confirm near each)
    gravity           static holds over a pose set and the mass / COM fit: a proposal to review (nothing applied)

--zeroing stops (default) runs, instead of pose_zero / reload / ankle_directions / passive_rom / knee_stops /
zero_refine / zero_proposal:
    stops_reference   (feedback) where the leg hangs is recorded as a RELATIVE calibration: the controller's soft limits
                      become windows around that pose (searched joints: table span + 5 deg either way; every other
                      motor +/-2 deg), so nothing can be commanded across the uncalibrated readings
    powered_stops     (powered, typed YES per joint) leg_stop_search.py: knee, then the knee folded to 150 deg and held,
                      hip yaw, roll, pitch; both stops each, twice, torque capped at the path's gravity + 5 Nm
    stops_proposal    per joint: zero, the estimate from each stop, their disagreement, span vs table; written (URDF
                      frame; the not-yet-zeroed ankles held in +/-2 deg windows) only after a typed YES, then reload
With --zeroing pose nothing moves before the zeros exist: the zero pose is held by hand with the drives disabled. Every stage writes what it
measured; the run ends with a test-log entry.
"""

from __future__ import annotations

import argparse
import datetime
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .leg_rom import NOT_ENABLED_HELP, STILL_ENABLED_HELP

DEG = math.pi / 180.0
FEEDBACK_STAGES = ('preflight', 'directions', 'stops_reference', 'pose_zero', 'reload', 'ankle_directions',
                   'passive_rom', 'knee_stops')
POWERED_STAGES = ('hold', 'powered_stops', 'stops_proposal', 'zero_refine', 'zero_proposal', 'powered_rom', 'gravity')
STAGES = FEEDBACK_STAGES + POWERED_STAGES
# --zeroing stops (default): the powered stop search from an uncalibrated leg; --zeroing pose: the hand-held zero pose
# with the gravity / two-stop refinement
SKIP = {'stops': ('pose_zero', 'reload', 'ankle_directions', 'passive_rom', 'knee_stops', 'zero_refine',
                  'zero_proposal'),
        'pose': ('stops_reference', 'powered_stops', 'stops_proposal')}
MOVE_DEG = 15.0                  # how far the operator moves a joint for the direction check
SEEN_DEG = 5.0                   # it must move at least this much to count
SINGLE = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee')
ANKLE = ('ankle_pitch', 'ankle_roll')


class StageFailed(RuntimeError):
    pass


# --------------------------------------------------------------------------- describing a joint's + direction

def _urdf_chain(urdf_path):
    """{joint: (origin at the zero pose, axis)} for robot.urdf (every leg joint origin has rpy 0)."""
    root = ET.parse(urdf_path).getroot()
    parent, info = {}, {}
    for j in root.findall('joint'):
        o = j.find('origin')
        xyz = np.array([float(v) for v in (o.get('xyz') if o is not None else '0 0 0').split()])
        a = j.find('axis')
        axis = np.array([float(v) for v in (a.get('xyz') if a is not None else '1 0 0').split()])
        child = j.find('child').get('link')
        parent[child] = (j.find('parent').get('link'), xyz)
        info[j.get('name')] = (j.find('parent').get('link'), xyz, axis, child)
    origin = {}

    def pos(link):
        if link not in origin:
            origin[link] = np.zeros(3) if link not in parent else pos(parent[link][0]) + parent[link][1]
        return origin[link]
    return {name: (pos(par) + xyz, axis, pos(child)) for name, (par, xyz, axis, child) in info.items()}


def motion_words(joint, urdf_path=None):
    """How to move `joint` by hand in its POSITIVE direction, in words (robot frame: x forward, y left, z up)."""
    from .leg_rom import wisco_dir
    chain = _urdf_chain(urdf_path or os.path.join(wisco_dir(), 'robot.urdf'))
    side = joint.split('_')[0]
    p, axis, _ = chain[joint]
    foot = chain['%s_ankle_roll' % side][2]
    toe = foot + np.array([0.12, 0.0, -0.04])
    if joint.endswith('ankle_roll'):
        edge = foot + np.array([0.0, 0.04, -0.04])
        up = np.cross(axis, edge - p)[2] > 0
        return 'tilt the foot so its %s edge (robot\'s %s) goes UP' % ('LEFT' if up else 'RIGHT',
                                                                         'left' if up else 'right')
    v = np.cross(axis, toe - p)
    if abs(axis[2]) > 0.9:
        return 'turn the toes toward the robot\'s %s' % ('LEFT' if v[1] > 0 else 'RIGHT')
    k = int(np.argmax(np.abs(v)))
    sgn = v[k] > 0
    if joint.endswith('ankle_pitch'):
        return 'lift the toes %s' % ('UP' if v[2] > 0 else 'DOWN')
    if joint.endswith('knee'):
        return 'bend the knee: the foot swings %s' % ('FORWARD' if v[0] > 0 else 'BACKWARD')
    words = {0: ('FORWARD', 'BACKWARD'), 1: ('toward the robot\'s LEFT', 'toward the robot\'s RIGHT'),
             2: ('UP', 'DOWN')}[k]
    return 'swing the foot %s' % words[0 if sgn else 1]


# --------------------------------------------------------------------------- stages

def joint_angles(spec, backend, joint):
    """(angle of `joint`, motor states). A single-motor joint is its motor's reading; an ankle joint goes through its
    own mechanism only, so another mechanism's uncalibrated (unsolvable) readings cannot get in the way."""
    st = backend.read()
    if joint in st:
        return st[joint].q, st
    for name, (mech, motors, dirs, joints) in spec.mechanisms.items():
        if joint in joints:
            theta = dirs * np.array([st[m].q for m in motors])
            try:
                q = mech.joint_angles(theta, guess=(0.0, 0.0))
            except ValueError:
                raise StageFailed('%s: the ankle motors read %s rad, which the linkage cannot reach: zero the leg '
                                  '(pose_zero) before checking the ankle directions' % (joint, np.round(theta, 4)))
            return float(q[joints.index(joint)]), st
    raise StageFailed('%s: not a joint of this leg table' % joint)


def check_direction(spec, backend, joint, ask=input, log=print, words=None, settle=None):
    """The operator moves `joint` the described positive way; returns the measured change (rad). Raises StageFailed
    when it went the other way (a flipped `direction`)."""
    q0, st = joint_angles(spec, backend, joint)
    if any(s.enabled for s in st.values()):
        raise StageFailed('a drive is enabled: the direction check is by hand, with the drives disabled (%s)'
                          % STILL_ENABLED_HELP)
    ask('%s: %s by about %.0f deg, hold it there, then press Enter ' % (joint, words or motion_words(joint), MOVE_DEG))
    if settle:
        settle()
    q1, _ = joint_angles(spec, backend, joint)
    d = q1 - q0
    if abs(d) < SEEN_DEG * DEG:
        raise StageFailed('%s moved only %.1f deg: is it the right joint, and is its drive reporting? (repeat with '
                          'a larger move)' % (joint, d / DEG))
    if d < 0:
        raise StageFailed('%s read %.1f deg for a move in its POSITIVE direction: its direction is flipped. Change '
                          '`direction` for %s in robots/wisco_v1/tools/make_leg_table.py, regenerate legs.yaml, '
                          'restart the launch and run again.' % (joint, d / DEG, joint))
    log('  %s: %+.1f deg, direction ok' % (joint, d / DEG))
    ask('  put %s back, then press Enter ' % joint)
    return d


def stage_directions(spec, backend, side, joints, ask=input, log=print, settle=None):
    return {j: check_direction(spec, backend, '%s_%s' % (side, j), ask, log, settle=settle) for j in joints}


def preflight(spec, backend, motors):
    st = backend.read()
    missing = [m for m in motors if m not in st]
    if missing:
        raise StageFailed('no /joint_states for %s: is legs.launch.py side:=... running?' % ', '.join(missing))
    on = [m for m in motors if st[m].enabled]
    if on:
        raise StageFailed('%s enabled: start the feedback stages with enable_motion false (%s)'
                          % (', '.join(on), STILL_ENABLED_HELP))
    if all(st[m].q == 0.0 for m in motors):
        raise StageFailed('every position reads exactly 0: the drives are not reporting (check the master number)')
    faults = [m for m in motors if st[m].fault]
    if faults:
        raise StageFailed('%s report a fault' % ', '.join(faults))
    return {m: st[m].q for m in motors}


def wait_for_reload(path, read_in_use, timeout_s=600, poll=1.0, sleep=time.sleep, log=print):
    """Wait until the launch has recorded loading `path` (it writes the in-use file at start)."""
    log('Restart legs.launch.py now (Ctrl-C it and start it again, same arguments); waiting for it to load %s ...'
        % os.path.basename(path))
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        found, cur = read_in_use()
        if found and cur and os.path.realpath(cur) == os.path.realpath(path):
            return True
        sleep(poll)
    raise StageFailed('the launch did not load %s within %d s' % (os.path.basename(path), timeout_s))


def stage_hold(spec, backend, seconds=3.0, kp=10.0, kd=0.5, max_lag_deg=3.0):
    """Hold where the leg hangs at low stiffness; every drive must be enabled, fault-free and tracking."""
    st = backend.read()
    target = {m: s.q for m, s in st.items()}
    kps, kds = {m: kp for m in target}, {m: kd for m in target}
    steps = max(1, int(seconds / backend.dt))
    worst = 0.0
    for _ in range(steps):
        backend.command(target, kps, kds)
        backend.wait()
        st = backend.read()
        bad = [m for m, s in st.items() if s.fault or not s.enabled]
        if bad:
            backend.release()
            raise StageFailed('%s not enabled (or faulted) during the hold: is the launch running with '
                              'enable_motion:=true? (%s)' % (', '.join(bad), NOT_ENABLED_HELP))
        worst = max(worst, max(abs(st[m].q - target[m]) for m in target))
    backend.release()
    if worst > max_lag_deg * DEG:
        raise StageFailed('the hold drifted %.1f deg: check the gains, the PDO mapping and the load' % (worst / DEG))
    return worst


# Before the first powered command, every motor this close to where the leg hung when the calibration was written.
# The hips hang repeatably (power cycle: within 0.3 deg, the Pi 2026-12-19); friction leaves the knee anywhere within
# ~30 deg of straight (281 -> 263 deg across v1-v5 in 25 min) and the feet drift tens of degrees under the damped hold.
# What this catches: a reading that shifted (hip roll -125 deg after a power cycle, 2026-12-19), a leg left posed.
HANG_TOL_DEG = {'hip_pitch': 8.0, 'hip_roll': 8.0, 'hip_yaw': 5.0, 'knee': 40.0,
                'ankle_motor_a': 30.0, 'ankle_motor_b': 30.0}


def hang_tol(motor):
    return HANG_TOL_DEG.get(motor.split('_', 1)[1], 5.0) * DEG


def hang_pose(calib):
    """{motor: rad} where the leg hung when `calib` was written, in its coordinates: hang_rad (every file the tools
    write), else a relative reference's commissioning start_rad. None if the file has neither."""
    calib = calib or {}
    if calib.get('hang_rad'):
        return calib['hang_rad']
    if calib.get('coordinate_frame') == 'relative':
        return (calib.get('commissioning') or {}).get('start_rad')
    return None


def at_reference(states, calib, tol=None):
    """Problems that make the first powered command unsafe: a motor outside its calibration window (the controller
    would clamp its hold target into the window: a swing at the drive cap), or a motor further from where the leg hung
    when the calibration was written than its tolerance (tol: rad for every motor, default HANG_TOL_DEG per joint): a
    reading that shifted at power-on, a joint left posed. In every frame, zeroed or relative (review, 2026-12-19).
    Empty list = safe to command."""
    calib = calib or {}
    problems = []
    for m, (lo, hi) in (calib.get('soft_limits_rad') or {}).items():
        if m in states and not lo <= states[m].q <= hi:
            problems.append('%s at %+.1f deg is outside its window %+.1f..%+.1f' % (
                m, states[m].q / DEG, lo / DEG, hi / DEG))
    for m, q0 in (hang_pose(calib) or {}).items():
        t = hang_tol(m) if tol is None else tol
        if m in states and abs(states[m].q - q0) > t:
            problems.append('%s is %+.1f deg from where it hung when this calibration was written (tolerance %.0f): '
                            'a joint left posed, or a reading that shifted' % (m, (states[m].q - q0) / DEG, t / DEG))
    return problems


def hand_over_for_relaunch(searcher, backend, hang, joints, log=print):
    """Before asking the operator to restart the launch: the leg back where it hung, then nothing of this process
    commands it any more (release, and the node leaves the graph). Otherwise the CommandKeeper re-sends the last hold,
    in the OLD coordinates, into the new launch, which applies it in the NEW ones (review, 2026-12-19). Raises
    StageFailed, before anything is written, if the leg did not get back."""
    if searcher is not None:
        stuck = searcher.return_all(hang, joints, log=log)
        if stuck:
            raise StageFailed('%s did not get back to where it hung: not asking for a relaunch (the last command is '
                              'still held; support the leg)' % ', '.join(stuck))
    if backend is not None:
        backend.release()
        if hasattr(backend, 'close'):
            backend.close()


def confirm_powered(stage, text, ask=input):
    ans = ask('\nPOWERED STAGE %s: %s\nThe leg must hang free on the gantry, nobody near it. Type YES to run it: '
              % (stage, text))
    if ans.strip() != 'YES':
        raise StageFailed('%s not confirmed: stopped' % stage)


# --------------------------------------------------------------------------- the run

def run(args, ask=input, log=print):   # pragma: no cover - drives the robot (the stages are tested one by one)
    from . import leg_zero as lz
    from .leg_lines import read_in_use
    from .leg_rom import (DEG as _D, RosBackend, rom_report, run_passive, side_spec,
                          write_outputs)
    side = args.side
    first = STAGES.index(args.start)
    last = STAGES.index(args.until)
    todo = [s for i, s in enumerate(STAGES) if first <= i <= last and s not in SKIP[args.zeroing]]
    done, results = [], {}
    os.makedirs(args.data_dir, exist_ok=True)
    state_path = os.path.join(args.data_dir, 'leg_autocal_%s_state.yaml' % side)   # survives between runs
    state = {}
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = yaml.safe_load(f) or {}

    def save_state(key, value):
        state[key] = value
        with open(state_path, 'w') as f:
            yaml.safe_dump(state, f, sort_keys=False)
    table = lz.LegTable()
    motors = table.side_motors(side)
    searcher = backend = None
    hang, back = {}, []

    def calibration():
        found, cur = read_in_use()
        if not found:
            raise StageFailed('cannot tell which calibration the launch loaded: start legs.launch.py from this '
                              'checkout')
        return cur

    try:
        if any(s in FEEDBACK_STAGES for s in todo):
            calib = calibration()
            from .leg_rom import LegSpec
            spec = LegSpec(None, calib)
            backend = RosBackend(spec, motors=motors)
            for stage in [s for s in todo if s in FEEDBACK_STAGES]:
                log('\n== %s ==' % stage)
                if stage == 'preflight':
                    results[stage] = {m: round(v / _D, 2) for m, v in preflight(spec, backend, motors).items()}
                elif stage == 'directions':
                    results[stage] = {j: round(v / _D, 1) for j, v in
                                      stage_directions(spec, backend, side, SINGLE, ask, log,
                                                       settle=lambda: [backend.wait() for _ in range(10)]).items()}
                elif stage == 'stops_reference':
                    from . import leg_stop_search as ss
                    start = lz.capture_states(lambda: (backend.wait(), backend.read())[1], motors)
                    previous = (yaml.safe_load(open(calib)) or {}) if calib else {}
                    ref = ss.reference_calibration(table, side, start, previous)
                    calib = lz.write_calibration_data(table, ref, previous=calib)
                    save_state('stops_reference', {'calibration': calib, 'start': start})
                    results[stage] = os.path.basename(calib)
                    log('wrote the relative reference %s: where the leg hangs now; the search windows are the table '
                        'span + 5 deg around it, every other motor +/-2 deg.' % calib)
                elif stage == 'pose_zero':
                    seeds = {}
                    if calib:
                        seeds = (yaml.safe_load(open(calib)) or {}).get('zero_offsets_rad') or {}

                    class _R(lz.Reader):
                        def positions(self):
                            return lz.capture_states(lambda: (backend.wait(), backend.read())[1], motors)
                    zeros = lz.run_pose(table, _R(), side, seeds, ask=ask, log=log)
                    calib = lz.write_calibration(table, zeros, previous=calib,
                                                 extra={'zeroing': {'method': 'zero pose (leg_autocal)',
                                                                    'motors': sorted(zeros)}})
                    results[stage] = os.path.basename(calib)
                    log('wrote %s' % calib)
                elif stage == 'reload':
                    wait_for_reload(calib or '', read_in_use, log=log)
                    spec = LegSpec(None, calib)
                    backend.wait_fresh()              # the launch writes in_use before EtherCAT is up
                    results[stage] = 'loaded'
                elif stage == 'ankle_directions':
                    results[stage] = {j: round(v / _D, 1) for j, v in
                                      stage_directions(spec, backend, side, ANKLE, ask, log,
                                                       settle=lambda: [backend.wait() for _ in range(10)]).items()}
                elif stage == 'passive_rom':
                    log('Move every joint of the %s leg by hand to both of its stops; recording for %d s.'
                        % (side, args.rom_seconds))
                    t_end = time.monotonic() + args.rom_seconds
                    rec = run_passive(backend, spec, lambda r: time.monotonic() > t_end)
                    only = [j.name for j in spec.joints if j.name.startswith(side + '_')]
                    report, mism = rom_report(spec, rec.joint, 3 * _D, 'Passive ROM (leg_autocal)', only=only)
                    log(report)
                    paths = write_outputs(spec, 'passive', report, mism, {'mode': 'passive', 'joints': rec.joint},
                                          data_dir=args.data_dir, log_entry=False)
                    results[stage] = {'mismatches': len(mism), 'data': paths['data']}
                    save_state('passive_rom', {'calibration': calib,
                                               'ranges': {j: [float(v) for v in rec.joint[j]] for j in only}})
                elif stage == 'knee_stops':
                    from . import leg_zero_refine as zr
                    knee = '%s_knee' % side

                    class _K(lz.Reader):
                        def positions(self):
                            return lz.capture_states(lambda: (backend.wait(), backend.read())[1], [knee])
                    lo = lz.seat_twice(_K(), knee, '%s: straighten the knee onto its hyperextension stop' % knee, ask)
                    hi = lz.seat_twice(_K(), knee, '%s: fold the knee fully onto its bending stop' % knee, ask)
                    for hits, end in ((lo, 'lower'), (hi, 'upper')):
                        if abs(hits[0] - hits[1]) > lz.STOP_REPEAT:
                            raise StageFailed('%s %s stop did not repeat within %.2f deg (%.2f, %.2f)' % (
                                knee, end, lz.STOP_REPEAT / _D, hits[0] / _D, hits[1] / _D))
                    two = zr.two_stop_zero(float(np.mean(lo)), float(np.mean(hi)),
                                           table.stop_reference(knee, 'lower'), table.stop_reference(knee, 'upper'))
                    two['calibration'] = calib
                    save_state('knee_stops', two)
                    results[stage] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in two.items()}
                    log('  knee: zero error %+.2f deg from the two stops; range %.1f deg measured vs %.1f CAD%s' % (
                        two['delta_rad'] / _D, two['range_measured_deg'], two['range_cad_deg'],
                        '' if two['range_ok'] else '  (OFF: the CAD stop angles are suspect, stops not used)'))
                done.append(stage)
        powered = [s for s in todo if s in POWERED_STAGES]
        if powered:
            from .leg_lines import require_preflight
            require_preflight(side)             # PDO mapping / encoder / rated current checked before any enable
            if backend is not None:             # the feedback stages' node: never commanded, but it is a publisher
                hand_over_for_relaunch(None, backend, {}, [], log)
                backend = None
            log('\nRestart the launch for the powered stages:\n  ros2 launch wisco_ethercat_ros2_hw legs.launch.py '
                'side:=%s master:=N enable_motion:=true' % side)
            ask('Press Enter once it is running and the leg hangs free ')
            calib = calibration()
            spec = side_spec(side, None, calib)
            backend = RosBackend(spec)                 # waits up to 60 s for live /joint_states

            def powered_setup():
                """After every (re)launch: the leg where the calibration expects it, then a searcher (the
                controller's clamps) for every move and for the way back."""
                from . import leg_stop_search as ss
                from .hardware_config import HardwareConfig
                from .leg_lines import package_file
                st = backend.wait_fresh()
                from .leg_rom import require_sole_commander
                try:
                    require_sole_commander(backend)
                except RuntimeError as e:
                    raise StageFailed(str(e))
                cal = (yaml.safe_load(open(calib)) or {}) if calib else {}
                problems = at_reference(st, cal)
                if problems:
                    raise StageFailed('not commanding anything: ' + '; '.join(problems))
                hw = HardwareConfig(package_file('config', 'actuator_models.yaml'), table.path,
                                    open(os.path.join(lz.wisco_dir(), 'urdf', 'legs.urdf')).read())
                from .leg_soem import require_commands_reach_drives
                try:
                    require_commands_reach_drives(hw, motors)      # every drive takes the controller's hold
                except RuntimeError as e:
                    raise StageFailed(str(e))
                lims = ss.controller_limits(hw, motors)
                srch = ss.Searcher(backend, motors, {j.name: j.model_name for j in hw.joints}, log=log, limits=lims)
                return hw, lims, srch, {m: s.q for m, s in st.items()}
            hw, limits, searcher, hang = powered_setup()
            back = ['%s_%s' % (side, j) for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee')]
            for stage in powered:
                log('\n== %s ==' % stage)
                if stage == 'powered_stops':
                    from . import leg_gravity as lg
                    from . import leg_stop_search as ss
                    data = (yaml.safe_load(open(calib)) or {}) if calib else {}
                    com = data.get('commissioning') or {}
                    if data.get('coordinate_frame') != 'relative' or com.get('method') != 'leg_stop_search':
                        raise StageFailed('the launch must run the relative reference stops_reference wrote (it '
                                          'runs %s)' % (calib or 'no calibration'))
                    start = {m: float(v) for m, v in com['start_rad'].items()}
                    caps = ss.drive_caps(hw, motors)
                    plan_ = ss.plan(lg.LegModel(), table, side, caps)
                    for name in [n for n in plan_ if n.split('_', 1)[1] in args.stop_joints]:
                        for end in ('lower', 'upper'):
                            e = plan_[name][end]
                            if e['stop'] is None:
                                log('  %s %s: REFUSED: %s' % (name, end, e['why']))
                                continue
                            log('  %s %s stop %+.0f deg: cap %.1f Nm (path gravity %.1f)%s%s' % (
                                name, end, e['stop'] / _D, e['cap'], e['gravity'],
                                '' if e['feasible'] else '  REFUSED: ' + e['why'],
                                '\n      NOTE: ' + e['note'] if e.get('note') else ''))
                    log('  controller clamps: max_kp %s, max_command %s' % (
                        sorted(set(limits['max_kp'].values())), limits['max_command']))

                    def confirm(joint, lo, hi):
                        confirm_powered('powered_stops', '%s: search both stops (%+.0f and %+.0f deg in the table) '
                                        'at %.2f rad/s, push capped at %.1f / %.1f Nm' % (
                                            joint, lo['stop'] / _D, hi['stop'] / _D, ss.SPEED, lo['cap'], hi['cap']),
                                        ask)
                    try:
                        found = ss.search_leg(searcher, side, plan_, start, table, confirm=confirm,
                                              joints=args.stop_joints, log=log)
                    except ss.SearchAborted as e:
                        backend.release()
                        raise StageFailed('stop search aborted, the leg is held where it is: %s' % e)
                    save_state('powered_stops', {'calibration': calib, 'start': start, 'found': found})
                    results[stage] = {n: {'zero_deg': round(r['delta_rad'] / _D, 3), 'span_ok': r['range_ok'],
                                          'ends_deg': [round(r['lower_estimate_deg'], 3),
                                                       round(r['upper_estimate_deg'], 3)]} for n, r in found.items()}
                elif stage == 'stops_proposal':
                    from . import leg_stop_search as ss
                    rec = state.get('powered_stops') or {}
                    if rec.get('calibration') != calib:
                        raise StageFailed('powered_stops was measured with %s, the launch runs %s: search again'
                                          % (rec.get('calibration'), calib))
                    found = rec['found']
                    for name, r_ in found.items():
                        log('%-20s zero %+9.3f deg   from the lower stop %+9.3f, from the upper %+9.3f (disagree '
                            '%.2f)   span %.1f vs table %.1f  %s' % (
                                name, r_['delta_rad'] / _D, r_['lower_estimate_deg'], r_['upper_estimate_deg'],
                                r_['disagreement_deg'], r_['range_measured_deg'], r_['range_cad_deg'],
                                'ok' if r_['range_ok'] else 'SPAN OFF: not written'))
                    bad = [n for n, r_ in found.items() if not r_['range_ok']]
                    data = ss.stops_calibration(yaml.safe_load(open(calib)) or {}, found, rec['start'], table, side)
                    if bad:
                        log('%s: span disagrees with the table by more than 2 deg; their zeros are NOT written '
                            '(check the stop angles in the table)' % ', '.join(bad))
                    ans = ask('Type YES to write these zeros as a new calibration version: ')
                    if ans.strip() != 'YES':
                        raise StageFailed('stop zeros not written (the relative reference stays loaded)')
                    hand_over_for_relaunch(searcher, backend, hang, back, log)
                    searcher = backend = None
                    calib = lz.write_calibration_data(table, data, previous=calib)
                    results[stage] = os.path.basename(calib)
                    log('wrote %s' % calib)
                    wait_for_reload(calib, read_in_use, log=log)
                    spec = side_spec(side, None, calib)
                    backend = RosBackend(spec)
                    hw, limits, searcher, hang = powered_setup()        # new frame: where it hangs, checked again
                elif stage == 'hold':
                    confirm_powered(stage, 'hold where the leg hangs, kp 10 Nm/rad, 3 s', ask)
                    results[stage] = {'worst_lag_deg': round(stage_hold(spec, backend) / _D, 2)}
                elif stage == 'zero_refine':
                    from . import leg_gravity as lg
                    from . import leg_zero_refine as zr
                    model = lg.LegModel()
                    poses = zr.refine_poses(model, side)
                    confirm_powered(stage, '%d gravity holds: hip pitch and hip roll at +/-2/4/6 deg around hanging, '
                                    'the knee at 4..16 deg bent, each approached from both sides' % len(poses), ask)
                    rows = lg.collect(backend, spec, model, [q for _, q in poses], log=log)
                    fits = zr.fit_chain(model, side, poses, rows)        # hip first: the knee sees hip + knee
                    for name in fits:
                        log('  %s: zero error %+.2f +/- %.2f deg (scale %.2f, residual %.3f Nm)' % (
                            name, fits[name]['delta_rad'] / _D, fits[name]['sigma_rad'] / _D, fits[name]['scale'],
                            fits[name]['rms_nm']))
                    save_state('zero_refine', {'calibration': calib, 'fits': fits, 'holds': rows})
                    results[stage] = {n: round(f['delta_rad'] / _D, 3) for n, f in fits.items()}
                elif stage == 'zero_proposal':
                    from . import leg_zero_refine as zr
                    current = {}
                    if calib:
                        current = (yaml.safe_load(open(calib)) or {}).get('zero_offsets_rad') or {}
                    grav = (state.get('zero_refine') or {})
                    stops = state.get('knee_stops')
                    rom_state = state.get('passive_rom') or {}
                    for key, rec in (('zero_refine', grav), ('knee_stops', stops), ('passive_rom', rom_state)):
                        if rec and rec.get('calibration') != calib:
                            raise StageFailed('%s was measured with %s, but the launch now runs %s: measure it again'
                                              % (key, rec.get('calibration'), calib))
                    fits = grav.get('fits') or {}
                    refs = {m: (table.stop_reference(m, 'lower'), table.stop_reference(m, 'upper'))
                            for m in table.single_joints(side) if table.has_stop_reference(m)}
                    rom = zr.rom_estimates({j: tuple(v) for j, v in (rom_state.get('ranges') or {}).items()}, refs)
                    refinements, candidates = {}, {}
                    for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee'):
                        name = '%s_%s' % (side, j)
                        cand = {'stops': stops if j == 'knee' else None, 'rom': rom.get(name),
                                'gravity': fits.get(name)}
                        if any(v is not None for v in cand.values()):
                            refinements[name] = zr.choose(name, cand['gravity'], cand['stops'], cand['rom'])
                            candidates[name] = cand
                    rows = zr.proposal_rows({m: current.get(m, 0.0) for m in motors}, refinements, candidates)
                    log(zr.proposal_text(rows))
                    results[stage] = rows
                    ans = ask('Type YES to write the refined zeros as a new calibration version (anything else '
                              'keeps the pose zeros): ')
                    if ans.strip() != 'YES':
                        results[stage] = {'written': False, 'rows': rows}
                    else:
                        new = {r['joint']: r['refined_zero_deg'] * _D for r in rows if r['source'] != 'pose'}
                        hand_over_for_relaunch(searcher, backend, hang, back, log)
                        searcher = backend = None
                        calib = lz.write_calibration(table, new, previous=calib,
                                                     extra={'zeroing': {'method': 'pose zero refined (leg_autocal)',
                                                                        'refinement': rows}})
                        results[stage] = {'written': os.path.basename(calib), 'rows': rows}
                        log('wrote %s' % calib)
                        wait_for_reload(calib, read_in_use, log=log)
                        spec = side_spec(side, None, calib)
                        backend = RosBackend(spec)
                        hw, limits, searcher, hang = powered_setup()
                elif stage == 'powered_rom':
                    from . import leg_gravity as lg
                    from . import leg_stop_search as ss
                    joints = ['%s_%s' % (side, j) for j in args.rom_joints]
                    held = spec.held_joints()
                    bad = [j for j in joints if j in held or j not in motors]
                    if bad:
                        raise StageFailed('powered ROM: %s cannot be swept (not a zeroed single-motor joint)'
                                          % ', '.join(bad))
                    plan_ = ss.plan(lg.LegModel(), table, side, ss.drive_caps(hw, motors))
                    confirm_powered(stage, 'slow sweeps (%.2f rad/s) of %s to both soft limits, pushing at most the '
                                    'path gravity + 5 Nm, stopping at anything in the way' % (
                                        ss.SPEED, ', '.join(joints)), ask)
                    out = []
                    for j in joints:
                        soft = spec.by_name[j].soft
                        cap = max(plan_[j]['lower']['cap'], plan_[j]['upper']['cap'])
                        for direction, end in ((-1, soft[0]), (+1, soft[1])):
                            how, reached = searcher.sweep(j, direction, end, cap)
                            out.append((j, direction, how, round(reached / _D, 1)))
                            log('  %s toward %+.1f deg: %s at %+.1f deg' % (j, end / _D, how, reached / _D))
                        searcher.move(j, hang[j], cap)
                    results[stage] = out
                elif stage == 'gravity':
                    from . import leg_gravity as lg
                    model = lg.LegModel()
                    poses = lg.pose_set(model, side, args.gravity_poses)
                    confirm_powered(stage, '%d static holds of the %s leg (hip pitch +/-60, roll -10..35, knee '
                                    '0..100 deg)' % (len(poses), side), ask)
                    rows = lg.collect(backend, spec, model, poses, log=log)
                    measured = [n for n in model.names if n.startswith(side + '_') and n not in spec.held_joints()]
                    prop = lg.proposal(model, [np.array(r['q']) for r in rows], [np.array(r['tau']) for r in rows],
                                       measured=measured)
                    out = os.path.join(args.data_dir, 'leg_gravity_proposal_%s_%s.yaml'
                                       % (side, datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
                    os.makedirs(args.data_dir, exist_ok=True)
                    yaml.safe_dump({'holds': rows, 'measured': measured, 'proposal': prop}, open(out, 'w'),
                                   sort_keys=False)
                    log(lg.review_text(prop))
                    results[stage] = {'proposal': out, 'pass': prop['pass']}
                done.append(stage)
        status = 'complete'
    except KeyboardInterrupt:
        status = 'STOPPED by the operator'
        log('\n' + status)
    except Exception as e:  # noqa: BLE001 - any failure, expected or not, ends the same safe way
        status = 'STOPPED: %s: %s' % (type(e).__name__, e)
        log('\n' + status)
    if searcher is not None and backend is not None:
        # the leg comes back to where it hung before anything stops commanding it (the last command is held meanwhile)
        try:
            stuck = searcher.return_all(hang, back, log=log)
            if stuck:
                log('NOT back: %s. The last command is still held: support the leg, then stop the launch.'
                    % ', '.join(stuck))
            else:
                backend.release()            # hanging: damped is safe
        except KeyboardInterrupt:            # a second Ctrl-C during the return: stop commanding now (damped)
            backend.release()
            status += '; return interrupted by a second Ctrl-C (released, damped)'
            log('second Ctrl-C: stopped commanding; the controller damps the leg')
        except Exception as e:  # noqa: BLE001
            log('could not bring the leg back (%s): the last command is still held; support the leg' % e)
    summary = 'leg_autocal %s leg: %s. Stages done: %s.' % (side, status, ', '.join(done) or 'none')
    log('\n' + summary)
    if not args.no_log_entry:
        import importlib.util
        from .leg_rom import wisco_dir
        spec_ = importlib.util.spec_from_file_location('ne', os.path.join(wisco_dir(), 'test_logs', 'new_entry.py'))
        ne = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(ne)
        found, cur = read_in_use()
        log(ne.create_entry('%s leg autocal' % side, phase='4/5: zeroing and powered checks', results=summary,
                            calibration=cur, extra='## Stage results\n\n```yaml\n%s```\n'
                            % yaml.safe_dump(results, sort_keys=False)))
    return 0 if status == 'complete' else 1


def main(argv=None):   # pragma: no cover - interactive, needs the robot
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--side', choices=['left', 'right'], required=True)
    ap.add_argument('--from', dest='start', choices=STAGES + ('powered',), default=STAGES[0],
                    help="the stage to start at ('powered' = the first powered stage)")
    ap.add_argument('--until', choices=STAGES, default=STAGES[-1])
    ap.add_argument('--rom-seconds', type=int, default=120)
    ap.add_argument('--rom-joints', nargs='+', default=['knee'],
                    help='powered ROM joints, without the side prefix (default: knee)')
    ap.add_argument('--gravity-poses', type=int, default=16)
    ap.add_argument('--zeroing', choices=['stops', 'pose'], default='stops',
                    help='stops: powered stop search from the uncalibrated leg (default); pose: the hand-held zero pose '
                         'and its gravity / two-stop refinement')
    ap.add_argument('--stop-joints', nargs='+', default=['knee', 'hip_roll', 'hip_pitch'],
                    help='powered_stops: these joints, in the order given by leg_stop_search.ORDER (the knee must come '
                         'first when the hips are searched: they are searched with it folded). hip_yaw is opt-in: '
                         'its search turns the leg through its whole range (the Onshape stops, +/-48.5 deg) and up to '
                         'about 15 deg past the first stop it meets, so check the cable wrap first')
    ap.add_argument('--data-dir', default=os.path.expanduser('~/leg_logs'))
    ap.add_argument('--no-log-entry', action='store_true')
    args = ap.parse_args(argv)
    if args.start == 'powered':
        args.start = POWERED_STAGES[0]
    return run(args)


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
