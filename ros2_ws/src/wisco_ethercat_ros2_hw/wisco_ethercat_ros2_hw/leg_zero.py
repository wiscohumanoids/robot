"""Leg zeroing for Wisco V1: encoder zeros for every leg motor, written as a calibration version the hardware
interface reads (zero_offsets_rad -> the drives' PDO scaling, hardware_config.py).

    leg_zero stops    --side left [--calibration v.yaml]   # hand-seated stops, drives disabled -> zeros
    leg_zero check    --side left --calibration v.yaml      # ankle stops + flat-foot jig through linkage.py
    leg_zero fit      --side left --data check.yaml         # check disagrees: LSQ fit of motor zeros + rod lengths

Convention (hardware_config.py): q = direction * raw - zero. A motor read as q_read with the zero it has now, while
it really sits at q_true, needs zero += q_read - q_true (arm_stack/calib/stop_zero.zero_from_hits does the same).

Single-motor joints (hip pitch, roll, yaw, knee): the operator seats the joint against one hard stop by hand, twice,
with the drives disabled (as `arm stop-zero --verify-stop`, not the arm's powered search: a hanging leg is heavy and
nothing here moves a motor). The stop angle is the joint table's stop_reference_deg (CAD). Each joint is seated
twice: the two readings must agree within STOP_REPEAT.

Ankles (two motors, push rods): each MOTOR is zeroed against its own actuator stop (the crank hits the
ankleact-hardstop), using the crank angle at contact from the CAD (legs.yaml mechanisms.*.crank_stops_rad). Motor
zeros put the cranks where linkage.json draws them at the zero pose (foot flat), which is the convention
ParallelLinkageController expects. Then `check`: the operator holds the foot flat in the jig and against the ankle's
own stops; the motor readings go through linkage.py to joint angles and are compared with the known poses. If they
disagree by more than CHECK_TOL, `fit` solves for the two motor zeros and the two rod lengths that best explain all
the check poses (least squares), and reports the residual. Poses where the linkage is near a singularity (the crank
and rod nearly in line: J ill-conditioned) are flagged and left out, because there a small motor error is a large
joint error and the reading says little.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib.util
import math
import os
import re
import sys
import time

import numpy as np
import yaml

DEG = math.pi / 180.0
STOP_REPEAT = 0.25 * DEG        # as arm_stack/calib/stop_zero.py
STOP_TOL = 5 * DEG              # a contact this far from the CAD stop is flagged (the zero still uses the contact)
CHECK_TOL = 1.0 * DEG           # ankle check: joint-angle disagreement that triggers the fit
COND_MAX = 8.0                  # J condition number above which a pose is near a linkage singularity
_VERSION = re.compile(r'(\d{4}-\d{2}-\d{2})_v(\d+)\.yaml')


# --------------------------------------------------------------------------- the leg table and linkage

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wisco_dir():
    from .leg_rom import wisco_dir as _w
    return _w()


class LegTable:
    """config/legs.yaml: motors, directions, stop references, ankle mechanisms."""

    def __init__(self, path=None):
        root = wisco_dir()
        self.path = path or os.path.join(root, 'config', 'legs.yaml')
        with open(self.path) as f:
            self.table = yaml.safe_load(f)
        self.rows = {r['name']: r for r in self.table['joints']}
        self.linkage = _load_module('wisco_linkage', os.path.join(root, 'linkage.py'))
        self.linkage_path = os.path.join(root, 'linkage.json')
        self.mechs = self.table.get('mechanisms') or {}
        self.calib_dir = os.path.join(root, 'calibration', 'legs')

    def config_hash(self):
        with open(self.path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]

    def side_motors(self, side):
        return [n for n in self.rows if n.startswith(side + '_')]

    def single_joints(self, side):
        in_mech = {m for mm in self.mechs.values() for m in mm['motors']}
        return [n for n in self.side_motors(side) if n not in in_mech]

    def has_stop_reference(self, joint):
        return (self.table.get('stop_reference_deg') or {}).get(joint) is not None

    def stop_reference(self, joint, end):
        """CAD stop angle (rad) of a single-motor joint; end 'lower' or 'upper'. Hip yaw has none (no stop in the CAD
        within +/-180 deg): ValueError."""
        ref = (self.table.get('stop_reference_deg') or {}).get(joint)
        if ref is None:
            note = (self.table.get('cad_range_notes') or {}).get(joint, '')
            raise ValueError('%s has no reference stop in %s%s' % (joint, os.path.basename(self.path),
                                                                   ': ' + note if note else ''))
        return ref[0 if end == 'lower' else 1] * DEG

    def travel(self, joint):
        """(lower, upper) rad the joint can travel: its reference stops, else the design range (a joint without a CAD
        stop, hip yaw), else None. Sizes the relative reference's windows."""
        if self.has_stop_reference(joint):
            return self.stop_reference(joint, 'lower'), self.stop_reference(joint, 'upper')
        design = (self.table.get('design_range_deg') or {}).get(joint)
        return (design[0] * DEG, design[1] * DEG) if design else None

    def mechanism(self, name, rod_lengths=None):
        """linkage.Mechanism, optionally with other rod lengths (m)."""
        m = self.linkage.Mechanism(name, self.linkage_path)
        if rod_lengths is not None:
            m.m = copy.deepcopy(m.m)
            for c, L in zip(m.m['cranks'], rod_lengths):
                c['rod_len'] = float(L)
        return m

    def crank_stops(self, mech):
        stops = self.mechs[mech].get('crank_stops_rad')
        if not stops or any(s is None for s in stops):
            raise ValueError('%s: crank_stops_rad is not set in %s. Read the crank angle at contact with each '
                             'ankleact-hardstop from the Onshape Shin Parts (relative to the crank drawn at the '
                             'zero pose) and add it to tools/make_leg_table.py.' % (mech, self.path))
        return [float(s) for s in stops]


# --------------------------------------------------------------------------- stops -> zeros

def zero_from_hits(seed_zero, hits, reference, name, log=print):
    """New zero from two hand-seated readings (rad, current coordinates) of a stop at `reference` (rad)."""
    if abs(hits[0] - hits[1]) > STOP_REPEAT:
        raise RuntimeError('%s: the stop did not repeat within %.2f deg (%.2f, %.2f). Nothing saved.'
                           % (name, STOP_REPEAT / DEG, hits[0] / DEG, hits[1] / DEG))
    correction = float(np.mean(hits)) - reference
    if abs(correction) > STOP_TOL:
        log('  WARNING %s: contact read %.2f deg from the CAD stop. The zero puts the contact at the CAD angle; if '
            'the encoder was already close, the CAD stop angle is what is off.' % (name, correction / DEG))
    return float(seed_zero) + correction


def ankle_motor_zero(seed_zero, hits, crank_stop, direction, name, log=print):
    """A motor zero from its crank seated against the actuator stop. Readings are motor angles in the current
    coordinates; the crank angle is direction * reading (linkage frame)."""
    return zero_from_hits(seed_zero, hits, crank_stop / direction if direction else crank_stop, name, log)


# --------------------------------------------------------------------------- ankle check and fit

def conditioning(mech, q):
    """Condition number of the motor/joint Jacobian at q: large near a singularity."""
    return float(np.linalg.cond(mech.jacobian(q)))


def check_ankle(table, mech_name, readings, poses, rod_lengths=None, tol=CHECK_TOL):
    """readings: motor angles (rad, after zeroing, linkage sign) per pose; poses: the known joint angles [(pitch,
    roll)]. Returns rows [(pose, solved, error rad, cond, ok)] and overall ok (singular poses left out)."""
    mech = table.mechanism(mech_name, rod_lengths)
    rows, ok = [], True
    for th, q in zip(readings, poses):
        c = conditioning(mech, q)
        try:
            solved = mech.joint_angles(np.asarray(th, float), guess=q)
            err = float(np.max(np.abs(solved - np.asarray(q, float))))
        except ValueError:
            solved, err = None, math.inf
        singular = c > COND_MAX
        good = singular or err <= tol
        ok = ok and good
        rows.append({'pose': list(map(float, q)), 'solved': None if solved is None else solved.tolist(),
                     'error_rad': err, 'cond': c, 'singular': singular, 'ok': good})
    return rows, ok


def fit_zeros_and_rods(table, mech_name, readings, poses, fit_rods=True):
    """Least squares over the check poses: motor zeros dz (subtract from the readings) and rod lengths so that
    motor_angles(q_known) = reading - dz. Singular poses are left out. Returns dict with dz, rod lengths, residual."""
    from scipy.optimize import least_squares
    base = table.mechanism(mech_name)
    L0 = np.array([c['rod_len'] for c in base.m['cranks']])
    use = [(np.asarray(th, float), np.asarray(q, float)) for th, q in zip(readings, poses)
           if conditioning(base, q) <= COND_MAX]
    if len(use) * 2 < (4 if fit_rods else 2) + 1:
        raise RuntimeError('%s: %d usable check poses is too few for the fit (need %d)'
                           % (mech_name, len(use), 3 if fit_rods else 2))

    def resid(x):
        dz, L = x[:2], (x[2:] if fit_rods else L0)
        mech = table.mechanism(mech_name, L)
        return np.concatenate([(th - dz) - mech.motor_angles(q) for th, q in use])

    x0 = np.concatenate([np.zeros(2), L0 if fit_rods else []])
    sol = least_squares(resid, x0, x_scale=np.concatenate([[0.01, 0.01], [0.001, 0.001]] if fit_rods
                                                          else [[0.01, 0.01]]))
    r = resid(sol.x)
    return {'zero_correction_rad': sol.x[:2].tolist(),
            'rod_len_m': (sol.x[2:] if fit_rods else L0).tolist(), 'rod_len_cad_m': L0.tolist(),
            'rms_rad': float(np.sqrt(np.mean(r ** 2))), 'max_rad': float(np.max(np.abs(r))), 'poses_used': len(use)}


# --------------------------------------------------------------------------- calibration files

def next_version_path(calib_dir, today=None):
    today = today or datetime.date.today()
    n = 0
    if os.path.isdir(calib_dir):
        for f in os.listdir(calib_dir):
            m = _VERSION.fullmatch(f)
            if m:
                n = max(n, int(m[2]))
    return os.path.join(calib_dir, '%s_v%d.yaml' % (today.isoformat(), n + 1)), n + 1


def write_calibration(table, zeros, *, previous=None, extra=None, calib_dir=None, today=None):
    """A new calibration version: previous zeros (if any) updated with `zeros`. Returns the path."""
    calib_dir = calib_dir or table.calib_dir
    os.makedirs(calib_dir, exist_ok=True)
    path, version = next_version_path(calib_dir, today)
    data = {'version': version, 'robot': 'wisco_v1_legs', 'coordinate_frame': 'urdf',
            'joint_config_hash': table.config_hash(),
            'zero_offsets_rad': {}}
    old = {}
    if previous:
        with open(previous) as f:
            old = yaml.safe_load(f) or {}
        data['zero_offsets_rad'].update(old.get('zero_offsets_rad') or {})
        if 'ankle_linkage' in old:
            data['ankle_linkage'] = old['ankle_linkage']
        data['previous'] = os.path.basename(previous)
    data['zero_offsets_rad'].update({k: float(v) for k, v in zeros.items()})
    # Soft-limit windows are in the coordinates of the file that wrote them. A relative reference's (the stop search)
    # never carry over, and a URDF-frame window only for a motor whose zero this write leaves alone: a window kept
    # across a new zero would sit ~the zero change away, and the controller clamps every target into it (review,
    # 2026-12-18). A motor left with neither a zero nor a window cannot be enabled (hardware_config.unreferenced).
    if old.get('coordinate_frame', 'urdf') != 'relative':
        kept = {m: w for m, w in (old.get('soft_limits_rad') or {}).items() if m not in zeros}
        if kept:
            data['soft_limits_rad'] = kept
    # where the leg hung, carried into the new coordinates (a zero that grows by d moves every reading by -d)
    hang = old.get('hang_rad') or ((old.get('commissioning') or {}).get('start_rad')
                                   if old.get('coordinate_frame') == 'relative' else None)
    if hang:
        old_zeros = old.get('zero_offsets_rad') or {}
        data['hang_rad'] = {m: float(q - (data['zero_offsets_rad'].get(m, 0.0) - old_zeros.get(m, 0.0)))
                            for m, q in hang.items()}
    data.update(extra or {})
    data['written'] = datetime.datetime.now().isoformat(timespec='seconds')
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def write_calibration_data(table, data, *, previous=None, calib_dir=None, today=None):
    """A new calibration version holding `data` as given (frame, zeros, soft limits, commissioning), stamped with the
    version, the joint config hash and the time. Returns the path."""
    calib_dir = calib_dir or table.calib_dir
    os.makedirs(calib_dir, exist_ok=True)
    path, version = next_version_path(calib_dir, today)
    out = {'version': version, 'joint_config_hash': table.config_hash()}
    out.update(data)
    if previous:
        out['previous'] = os.path.basename(previous)
    out['written'] = datetime.datetime.now().isoformat(timespec='seconds')
    with open(path, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    return path


def latest_calibration(calib_dir):
    found = []
    if os.path.isdir(calib_dir):
        for f in os.listdir(calib_dir):
            m = _VERSION.fullmatch(f)
            if m:
                found.append((int(m[2]), os.path.join(calib_dir, f)))
    return max(found)[1] if found else None


# --------------------------------------------------------------------------- procedures (hardware through a reader)

class Reader:
    """What the procedures need: read({motor: rad}) with drives disabled. leg_rom.RosBackend fits (read().q)."""

    def positions(self):
        raise NotImplementedError


def seat_twice(reader, motor, prompt, ask=input):
    hits = []
    for k in range(2):
        ask('%s (%d of 2): seat it against the stop, hold it still, then press Enter ' % (prompt, k + 1))
        hits.append(float(reader.positions()[motor]))
        if k == 0:
            ask('  move it a few degrees off the stop, then press Enter ')
    return hits


def run_stops(table, reader, side, seeds, ends=None, ask=input, log=print, joints=None, ankles=True):
    """Zero the motors of one leg from hand-seated stops. seeds: the zeros the readings were taken with.
    ends: {joint: 'lower'|'upper'} for the single joints (default lower). joints: only these single joints (default
    all); ankles: also the ankle motors (needs crank_stops_rad). Returns {motor: zero}."""
    zeros = {}
    for j in table.single_joints(side):
        if joints and j not in joints:
            continue
        if not table.has_stop_reference(j):
            if joints:
                raise ValueError('%s has no reference stop: zero it with `leg_zero pose`' % j)
            log('%s: no reference stop (hip yaw: none in the CAD), not zeroed here: use `leg_zero pose`' % j)
            continue
        end = (ends or {}).get(j, 'lower')
        ref = table.stop_reference(j, end)
        hits = seat_twice(reader, j, '%s at its %s stop (%.1f deg)' % (j, end, ref / DEG), ask)
        zeros[j] = zero_from_hits(seeds.get(j, 0.0), hits, ref, j, log)
    for mech_name, mech in table.mechs.items():
        if not ankles or not mech_name.startswith(side + '_'):
            continue
        stops = table.crank_stops(mech_name)
        for motor, stop, d in zip(mech['motors'], stops, mech.get('motor_directions', [1, 1])):
            hits = seat_twice(reader, motor, '%s: crank of %s on its actuator stop' % (mech_name, motor), ask)
            zeros[motor] = ankle_motor_zero(seeds.get(motor, 0.0), hits, stop, d, motor, log)
    return zeros


POSE_REPEAT = 0.5 * DEG         # a hand-held jig pose repeats worse than a steel stop
ZERO_POSE_TEXT = ('hanging straight down from the hip, knee straight, foot flat in the jig, toes pointing straight '
                  'forward (check thigh and shin with a level or plumb line)')


def pose_targets(table, side, joints=None, ankles=True):
    """{motor: true motor angle} at the zero pose: 0 for the single joints, and for the ankle motors the crank angle
    linkage.json draws at pitch = roll = 0 (0 by construction, scaled by the motor's direction)."""
    out = {}
    for j in table.single_joints(side):
        if not joints or j in joints:
            out[j] = 0.0
    if ankles:
        for mech_name, mech in table.mechs.items():
            if mech_name.startswith(side + '_'):
                th = table.mechanism(mech_name).motor_angles((0.0, 0.0))
                for motor, t, d in zip(mech['motors'], th, mech.get('motor_directions', [1, 1])):
                    out[motor] = float(t) / d
    return out


def run_pose(table, reader, side, seeds, joints=None, ankles=True, ask=input, log=print):
    """Zero the leg from the zero pose (jig): the operator holds it there twice, re-placing it in between; the two
    captures must agree within POSE_REPEAT. Returns {motor: zero}. Hips have no reachable hard stop on the gantry
    (+/-160 deg), so this is how they are zeroed; the ankles' flat-foot pose zeros both motors without the crank-stop
    angles."""
    targets = pose_targets(table, side, joints, ankles)
    caps = []
    for k in range(2):
        ask('%s leg (%d of 2): hold it %s, keep it still, then press Enter ' % (side, k + 1, ZERO_POSE_TEXT))
        caps.append(reader.positions())
        if k == 0:
            ask('  let go / move the leg away from the pose, then press Enter ')
    zeros = {}
    for m, true in targets.items():
        a, b = caps[0][m], caps[1][m]
        if abs(a - b) > POSE_REPEAT:
            raise RuntimeError('%s: the zero pose did not repeat within %.1f deg (%.2f vs %.2f deg). Nothing saved.'
                               % (m, POSE_REPEAT / DEG, a / DEG, b / DEG))
        zeros[m] = float(seeds.get(m, 0.0)) + 0.5 * (a + b) - true
        moved = zeros[m] - float(seeds.get(m, 0.0))
        if abs(moved) > STOP_TOL and seeds.get(m) is not None:
            log('  NOTE %s: zero moved %.2f deg from the previous calibration' % (m, moved / DEG))
    return zeros


ANKLE_CHECK_POSES = ('flat', 'pitch_up', 'pitch_down', 'roll_in', 'roll_out')


def capture_states(read, motors, samples=20, spacing=0.02, still_deg=0.2, sleep=time.sleep):
    """Averaged positions {motor: rad} of `motors` from read() -> {motor: MotorState} (the /joint_states path),
    refused when a drive is enabled, the leg moved during the capture, or every position reads exactly 0 (no
    process data: the drives are not reporting)."""
    rows = []
    for k in range(samples):
        st = read()
        on = [m for m in motors if st[m].enabled]
        if on:
            raise RuntimeError('%s report operation enabled: zeroing reads with the drives DISABLED '
                               '(legs.launch.py without enable_motion)' % ', '.join(on))
        rows.append([st[m].q for m in motors])
        if k + 1 < samples:
            sleep(spacing)
    rows = np.asarray(rows, float)
    if np.all(rows == 0.0):
        raise RuntimeError('every position reads exactly 0: the drives are not reporting (is the feedback launch '
                           'running on this leg\'s master?)')
    moved = [m for i, m in enumerate(motors) if np.ptp(rows[:, i]) > still_deg * DEG]
    if moved:
        raise RuntimeError('%s moved during the capture: hold the leg still and retry' % ', '.join(moved))
    return dict(zip(motors, rows.mean(axis=0).tolist()))


def check_poses(table, mech_name):
    """The poses the operator holds the foot in for the check: flat (jig) and each ankle stop (URDF limits)."""
    lim = table.table.get('joint_limits_rad') or {}
    pj, rj = table.mechs[mech_name]['joints']
    (plo, phi), (rlo, rhi) = lim[pj], lim[rj]
    return {'flat': (0.0, 0.0), 'pitch_up': (phi, 0.0), 'pitch_down': (plo, 0.0),
            'roll_in': (0.0, rlo), 'roll_out': (0.0, rhi)}


def main(argv=None):   # pragma: no cover - interactive, needs the robot
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['pose', 'stops', 'check', 'fit'],
                    help='pose: zero from the zero pose (hips, knee, flat-foot ankles); stops: from hard stops '
                         '(knee, ankle cranks); check / fit: the ankle linkage check')
    ap.add_argument('--side', choices=['left', 'right'], required=True)
    ap.add_argument('--joints-file', default=None)
    ap.add_argument('--calibration', default=None, help='calibration the readings use (default: newest)')
    ap.add_argument('--data', default=None, help='fit: check data YAML written by `check`')
    ap.add_argument('--upper', action='append', default=[], help='stops: seat this joint at its upper stop')
    ap.add_argument('--joint', action='append', default=[],
                    help='stops: zero only these single joints (repeatable; default all of the leg\'s)')
    ap.add_argument('--no-ankles', action='store_true',
                    help='stops: leave the ankle motors (automatic while crank_stops_rad is not filled in)')
    ap.add_argument('--soem', metavar='IFNAME', default=None,
                    help='read the leg line directly on this PC port (read-only SOEM, no ROS): e.g. enp6s0')
    ap.add_argument('--igh', metavar='MASTER', default=None,
                    help='read the leg line through this idle IgH master (read-only `ethercat upload`; 0 = left)')
    args = ap.parse_args(argv)
    table = LegTable(args.joints_file)
    sdo = args.soem or args.igh is not None
    calib = args.calibration
    if calib is None and not sdo:
        from .leg_lines import IN_USE_FILE, read_in_use
        found, calib = read_in_use()
        if not found:
            raise SystemExit('cannot tell which calibration the running legs.launch.py loaded (%s is missing): '
                             'restart it from this checkout, or pass --calibration' % IN_USE_FILE)
        print('the running launch loaded: %s' % (calib or 'no calibration'))
    elif calib is None:
        calib = latest_calibration(table.calib_dir)
    seeds = {}
    if calib:
        with open(calib) as f:
            seeds = (yaml.safe_load(f) or {}).get('zero_offsets_rad') or {}
    if args.step == 'fit':
        with open(args.data) as f:
            data = yaml.safe_load(f)
        for mech_name, d in data['mechanisms'].items():
            res = fit_zeros_and_rods(table, mech_name, d['readings'], d['poses'])
            print(mech_name, res)
            zeros = {m: seeds.get(m, 0.0) + dz * dirn for m, dz, dirn in
                     zip(table.mechs[mech_name]['motors'], res['zero_correction_rad'],
                         table.mechs[mech_name].get('motor_directions', [1, 1]))}
            print(write_calibration(table, zeros, previous=calib,
                                    extra={'ankle_linkage': {mech_name: res}}))
        return 0
    if args.soem or args.igh is not None:
        from .leg_soem import open_line
        line = open_line(args.side, args.soem, args.igh, args.joints_file, calib)
        line.require_disabled()
        _, errors = line.rated_current_check()
        _, enc = line.encoder_check()          # a wrong counts_per_rev would scale every angle, and the zeros
        if errors or enc:
            raise SystemExit('the drives disagree with the model table (fix actuator_models.yaml first):\n  '
                             + '\n  '.join(errors + enc))

        class _R(Reader):
            def positions(self):
                return line.capture()          # 20 samples, refused if anything moved or is enabled
        reader = _R()
    else:
        from .leg_rom import LegSpec, RosBackend
        motors = table.side_motors(args.side)
        backend = RosBackend(LegSpec(args.joints_file, calib), motors=motors)

        class _R(Reader):
            def positions(self):
                return capture_states(lambda: (backend.wait(), backend.read())[1], motors)
        reader = _R()
        capture_states(backend.read, motors, samples=2, spacing=0.0)       # fails fast: enabled / no data
    print('reading with calibration: %s' % (calib or 'none (raw encoder zeros)'))
    if args.step == 'pose':
        zeros = run_pose(table, reader, args.side, seeds, joints=args.joint or None, ankles=not args.no_ankles)
        path = write_calibration(table, zeros, previous=calib, extra={'zeroing': {'method': 'zero pose (jig)',
                                                                                  'motors': sorted(zeros)}})
        print(path)
        if not sdo:
            print('Restart legs.launch.py so it loads %s before the next step.' % os.path.basename(path))
        return 0
    if args.step == 'stops':
        ankles = not args.no_ankles
        if ankles:
            try:
                for mech_name in table.mechs:
                    if mech_name.startswith(args.side + '_'):
                        table.crank_stops(mech_name)
            except ValueError as e:
                print('ankles skipped: %s' % e)
                ankles = False
        zeros = run_stops(table, reader, args.side, seeds, {j: 'upper' for j in args.upper},
                          joints=args.joint or None, ankles=ankles)
        path = write_calibration(table, zeros, previous=calib)
        print(path)
        if not sdo:
            print('Restart legs.launch.py so it loads %s before the next step.' % os.path.basename(path))
        return 0
    out = {'calibration': calib, 'mechanisms': {}}
    for mech_name in table.mechs:
        if not mech_name.startswith(args.side + '_'):
            continue
        poses = check_poses(table, mech_name)
        readings = []
        for name in ANKLE_CHECK_POSES:
            input('%s: hold the foot %s (%s), then press Enter ' % (mech_name, name,
                                                                    'in the flat-foot jig' if name == 'flat'
                                                                    else 'against the ankle stop'))
            pos = reader.positions()
            dirs = table.mechs[mech_name].get('motor_directions', [1, 1])
            readings.append([d * pos[m] for m, d in zip(table.mechs[mech_name]['motors'], dirs)])
        rows, ok = check_ankle(table, mech_name, readings, [poses[n] for n in ANKLE_CHECK_POSES])
        for n, r in zip(ANKLE_CHECK_POSES, rows):
            print('  %-10s error %.2f deg  cond %.1f %s' % (n, r['error_rad'] / DEG, r['cond'],
                                                            'SINGULAR (skipped)' if r['singular'] else
                                                            ('ok' if r['ok'] else 'DISAGREES')))
        out['mechanisms'][mech_name] = {'readings': readings, 'poses': [list(poses[n]) for n in ANKLE_CHECK_POSES],
                                        'ok': ok}
    path = 'leg_zero_check_%s.yaml' % datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(path, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print('wrote', path, '(run `leg_zero fit --data', path + '` if a mechanism disagrees)')
    return 0


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
