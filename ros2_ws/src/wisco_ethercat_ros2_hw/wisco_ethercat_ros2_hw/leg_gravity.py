"""Leg mass / centre-of-mass fit on the gantry (pelvis fixed, feet clear) for Wisco V1.

    leg_gravity poses   --side left --count 24 --out poses.yaml        # the static pose set (soft limits inside)
    leg_gravity collect --poses poses.yaml --out holds.yaml           # on the robot (powered, gantry): static holds
    leg_gravity fit     --data holds.yaml --out proposal.yaml          # fit + a reviewed diff for robot_numbers.yaml
    leg_gravity apply   --proposal proposal.yaml                       # after review: write masses.overrides

Static joint torque is linear in each link's mass m_k and first moment h_k = m_k c_k (link frame):

    tau_g(q) = Y_m(q) m + Y_h(q) h          (Pinocchio's joint torque regressor, v = a = 0)

as in `arm gravity` (arm_stack/calib/gravity.fit_static_parameters): a ridge-regularized, bounded least squares,
pulled toward the prior: the CAD inertials (model/cad_legs_v2_inertials.json, already in robot.urdf through
masses.overrides). Directions the poses cannot see stay at the prior. The ankles are measured as two MOTOR torques;
joint torques are tau_joint = J^T tau_motor with J = d(motor)/d(joint) from linkage.py at the measured pose.

Friction: each hold is approached from both sides (+/- APPROACH) and the two torques averaged, so Coulomb friction
cancels (the arm's sweep mean, without the continuous sweep).

The proposal lists, per link, mass and COM before/after, and how well the fit explains held-out poses; `apply`
writes mass_kg and com into robot_numbers.yaml masses.overrides (inertia about the COM scaled by the mass ratio)
and reruns sync_robot_folder.py. Nothing is applied without that step.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

import numpy as np
import yaml

DEG = math.pi / 180.0
PRIOR_WEIGHT = 1e-3          # ridge toward the CAD prior, in column-normalized units (see fit)
APPROACH = 1.5 * DEG
HOLD_S = 1.0
LEG_JOINTS = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
PASS_FRACTION = 0.05         # held-out residual under 5% of each joint's peak gravity torque (as gravity.py),
PASS_FLOOR_NM = 0.1          # or under the hold repeatability, whichever is larger
COM_SHIFT_MAX = 0.05         # m: no COM moves further than this from the CAD


def wisco_dir():
    from .leg_rom import wisco_dir as _w
    return _w()


class LegModel:
    """robot.urdf as a fixed-base Pinocchio model with only the 12 leg joints free (the rest locked at 0)."""

    def __init__(self, urdf=None):
        import pinocchio as pin
        self.pin = pin
        urdf = urdf or os.path.join(wisco_dir(), 'robot.urdf')
        full = pin.buildModelFromUrdf(urdf)
        self.names = ['%s_%s' % (s, j) for s in ('left', 'right') for j in LEG_JOINTS]
        lock = [i for i in range(1, full.njoints) if full.names[i] not in self.names]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        self.idx = [self.model.getJointId(n) for n in self.names]           # joint ids, one body each
        self.qidx = [self.model.joints[i].idx_q for i in self.idx]
        self.n = len(self.names)

    def q_full(self, q):
        out = self.pin.neutral(self.model)
        out[self.qidx] = q
        return out

    def regressor(self, q):
        """(n x n) Y_m and (n x 3n) Y_h: torque on each leg joint per unit mass / first moment of each leg body."""
        pin = self.pin
        z = np.zeros(self.model.nv)
        Y = pin.computeJointTorqueRegressor(self.model, self.data, self.q_full(q), z, z)
        rows = [self.model.joints[i].idx_v for i in self.idx]
        Ym = np.zeros((self.n, self.n))
        Yh = np.zeros((self.n, 3 * self.n))
        for k, jid in enumerate(self.idx):
            c = 10 * (jid - 1)
            Ym[:, k] = Y[rows, c]
            Yh[:, 3 * k:3 * k + 3] = Y[rows, c + 1:c + 4]
        return Ym, Yh

    def params(self):
        """Current (prior) masses and first moments of the leg bodies."""
        m = np.array([self.model.inertias[i].mass for i in self.idx])
        h = np.concatenate([self.model.inertias[i].mass * self.model.inertias[i].lever for i in self.idx])
        return m, h

    def gravity(self, q, m=None, h=None):
        Ym, Yh = self.regressor(q)
        m0, h0 = self.params()
        return Ym @ (m0 if m is None else m) + Yh @ (h0 if h is None else h)


def fit(model: LegModel, Q, T, weight=PRIOR_WEIGHT, total_mass=None, measured=None):
    """Bounded ridge fit of (m, h) toward the model's own values. Returns m, h, singular values, identifiable rows.

    On a fixed base a link's mass trades against its first moment along the chain, so single masses are only partly
    identifiable; the weighed total (total_mass, kg, default: the prior's total, which the CAD matched to the scale)
    is added as a heavy row, and each COM may move at most COM_SHIFT_MAX from the CAD. measured: the joints whose
    torques the holds measured (one leg on the bench); the others' bodies stay at the prior."""
    from scipy.optimize import lsq_linear
    m0, h0 = model.params()
    idx = list(range(model.n)) if measured is None else [model.names.index(j) for j in measured]
    scale = np.maximum(np.ptp(np.array([model.gravity(q) for q in Q]), axis=0), 0.2)   # per joint, Nm
    A = np.vstack([np.hstack(model.regressor(q))[idx] / scale[idx, None] for q in Q])
    b = np.concatenate([np.asarray(t)[idx] / scale[idx] for t in T])
    prior = np.concatenate([m0, h0])
    # columns normalized first, so the ridge treats kg and kg m alike: a parameter the poses see well follows the
    # data, one they barely see stays at the CAD prior
    M = float(m0.sum() if total_mass is None else total_mass)
    total_row = np.concatenate([np.ones(model.n), np.zeros(len(h0))])
    A = np.vstack([A, 100.0 * total_row * np.linalg.norm(A) / math.sqrt(len(A))])
    b = np.concatenate([b, [100.0 * M * np.linalg.norm(A[:-1]) / math.sqrt(len(A) - 1)]])
    D = np.maximum(np.linalg.norm(A, axis=0), 1e-9)
    An = A / D
    lam = weight * np.trace(An.T @ An) / An.shape[1]
    w = np.full(len(prior), math.sqrt(lam))
    aug = np.vstack([An, np.diag(w)])
    rhs = np.concatenate([b, w * prior * D])
    dh = COM_SHIFT_MAX * np.repeat(2.0 * m0, 3)
    lo = np.concatenate([0.5 * m0, h0 - dh]) * D
    hi = np.concatenate([2.0 * m0, h0 + dh]) * D
    sol = lsq_linear(aug, rhs, bounds=(lo, hi))
    if not sol.success:
        raise RuntimeError('leg gravity fit did not converge')
    x = sol.x / D
    _, sv, vt = np.linalg.svd(An[:-1], full_matrices=False)
    return x[:model.n], x[model.n:], sv, vt[sv > sv[0] * 1e-6]


# --------------------------------------------------------------------------- poses

def pose_set(model: LegModel, side, count, rng=None, limits=None):
    """Static poses for one hanging leg (the other at zero), spread over hip pitch/roll, knee and ankle, inside
    conservative bounds: hip roll never inward past -10 deg (the other leg), knee 0..100 deg."""
    rng = rng or np.random.default_rng(0)
    box = limits or {'hip_pitch': (-60, 60), 'hip_roll': (-10, 35), 'hip_yaw': (-30, 30), 'knee': (0, 100),
                     'ankle_pitch': (-25, 35), 'ankle_roll': (-12, 12)}
    poses = []
    for _ in range(count):
        q = np.zeros(model.n)
        for j in LEG_JOINTS:
            lo, hi = box[j]
            q[model.names.index('%s_%s' % (side, j))] = rng.uniform(lo, hi) * DEG
        poses.append(q)
    return poses


# --------------------------------------------------------------------------- data collection (robot side)

def ankle_joint_torques(spec, motor_tau, joint_q):
    """{ankle joint: torque} from ankle motor torques: tau_joint = J^T tau_motor (J = d motor / d joint). A mechanism
    whose joint angles are unknown (not zeroed, not solved) is left out."""
    out = {}
    for name, (mech, motors, dirs, joints) in spec.mechanisms.items():
        if not all(j in joint_q for j in joints):
            continue
        J = mech.jacobian([joint_q[j] for j in joints]) * dirs[:, None]
        tj = J.T @ np.array([motor_tau[m] for m in motors])
        out.update(zip(joints, tj))
    return out


RAMP_SPEED = 0.2                 # rad/s, every joint at once, between holds


UNEXPLAINED_NM = 10.0    # collect aborts when a joint's torque differs this much from the CAD gravity at its angle
GUARD_EVERY = 5          # cycles between guard() checks in collect (10 Hz at 50 Hz: a gravity + linkage solve each)


def guard(backend, spec, model, names, where=''):
    """One check while collect() moves or holds: every drive enabled and fault-free, and every posed single-motor
    joint's torque within UNEXPLAINED_NM of the CAD gravity at its measured angle. kp 40 with no feedforward pushes
    kp x (target - q) into anything in the way (a pose 60 deg out: ~40 Nm); gravity and friction explain the rest
    (review, 2026-12-19). Returns the states."""
    st = backend.read()
    bad = [m for m, s in st.items() if s.fault or not s.enabled]
    if bad:
        raise RuntimeError('%s faulted or left operation enabled%s' % (', '.join(bad), where))
    jq = spec.joint_positions({m: s.q for m, s in st.items()}, skip_unsolvable=True)
    g = model.gravity(np.array([jq.get(n, 0.0) for n in model.names]))
    for n in names:
        if n in st and n in model.names:
            extra = st[n].tau - float(g[model.names.index(n)])
            if abs(extra) > UNEXPLAINED_NM:
                raise RuntimeError('%s torque %.1f Nm is %+.1f Nm off the CAD gravity at %+.1f deg%s: blocked, or the '
                                   'model is far off; stopped' % (n, st[n].tau, extra, jq.get(n, 0.0) * 180 / math.pi,
                                                                 where))
    return st


def ramp(backend, spec, model, frm, to, kps, kds, hold, speed=RAMP_SPEED, check=None):
    """Command a straight joint-space line from pose `frm` to `to` (model.names order) at `speed` (the joint moving
    furthest sets the time), held motors staying at `hold`. Never a step: collect() used to jump straight to each
    pose at full stiffness (review, 2026-12-18)."""
    names = [j.name for j in spec.joints if j.name not in spec.held_joints()]
    idx = [model.names.index(n) for n in names if n in model.names]
    dist = float(np.max(np.abs(np.asarray(to)[idx] - np.asarray(frm)[idx]))) if idx else 0.0
    n = max(1, int(math.ceil(dist / (speed * backend.dt))))
    for i in range(1, n + 1):
        q = np.asarray(frm) + (np.asarray(to) - np.asarray(frm)) * (i / n)
        backend.command(spec.motor_targets({nm: q[model.names.index(nm)] for nm in names}, hold), kps, kds)
        backend.wait()
        if check is not None:
            check()


def collect(backend, spec, model: LegModel, poses, kp=40.0, kd=2.0, hold_s=HOLD_S, approach=APPROACH, log=print,
            speed=RAMP_SPEED):
    """Hold each pose, approached from +/- `approach` on every joint, and average the two torques (friction cancels).
    Moves between poses are ramps (RAMP_SPEED), never steps; motors without a zero (spec.held_motors(): an unzeroed
    ankle) are held where they are and left out of the poses. Ends back at the starting pose. Returns rows
    {q: joint angles, tau: joint torques} in model.names order (held joints 0). Raises on a fault or bus error
    without releasing: the caller brings the leg back."""
    from .leg_rom import BusError
    rows = []
    kps = {m: kp for m in spec.motors}
    kds = {m: kd for m in spec.motors}
    steps = max(1, int(hold_s / backend.dt))
    st = backend.read()
    held = {m: st[m].q for m in spec.held_motors()}
    jq0 = spec.joint_positions({m: s.q for m, s in st.items()}, skip_unsolvable=True)
    start = np.array([jq0.get(n, 0.0) for n in model.names])
    cur = start.copy()
    names = [j.name for j in spec.joints if j.name not in spec.held_joints()]
    for k, q in enumerate(poses):
        q = np.asarray(q, float).copy()
        taus, qs = [], []

        cycle = [0]

        def check(k=k):
            cycle[0] += 1
            if cycle[0] % GUARD_EVERY == 0:
                guard(backend, spec, model, names, ' (pose %d)' % k)
        for sgn in (+1, -1):
            for target in (q + sgn * approach, q):
                ramp(backend, spec, model, cur, target, kps, kds, held, speed, check=check)
                cur = target
                pose = {nm: target[model.names.index(nm)] for nm in names}
                for _ in range(steps):
                    backend.command(spec.motor_targets(pose, held), kps, kds)
                    backend.wait()
                    check()
            try:
                st = backend.read()
            except BusError as e:
                raise RuntimeError('bus lost at pose %d: %s' % (k, e))
            if any(s.fault or not s.enabled for s in st.values()):
                raise RuntimeError('a drive left operation enabled at pose %d' % k)
            mq = {m: s.q for m, s in st.items()}
            jq = spec.joint_positions(mq, skip_unsolvable=True)
            jt = {m: s.tau for m, s in st.items()}
            jt.update(ankle_joint_torques(spec, jt, jq))
            # one leg on the bench: the other leg's joints are mock (0) and not measured; held joints too
            taus.append([jt.get(n, 0.0) if n in names else 0.0 for n in model.names])
            qs.append([jq.get(n, 0.0) if n in names else 0.0 for n in model.names])
        rows.append({'q': np.mean(qs, axis=0).tolist(), 'tau': np.mean(taus, axis=0).tolist()})
        log('  pose %d/%d held' % (k + 1, len(poses)))
    ramp(backend, spec, model, cur, start, kps, kds, held, speed)
    return rows


# --------------------------------------------------------------------------- proposal and review

def link_of(joint):
    return joint + '_link'


def proposal(model: LegModel, Q, T, n_test=None, measured=None):
    """Fit on all but n_test poses, test on those. measured: the joints the holds measured (default all). Returns the
    proposal dict (links of the measured joints only)."""
    n_test = n_test if n_test is not None else max(1, len(Q) // 5)
    Qf, Tf, Qt, Tt = Q[:-n_test], T[:-n_test], Q[-n_test:], T[-n_test:]
    m, h, sv, rows = fit(model, Qf, Tf, measured=measured)
    m0, h0 = model.params()
    idx = list(range(model.n)) if measured is None else [model.names.index(j) for j in measured]
    names = [model.names[i] for i in idx]
    peak = np.max(np.abs([model.gravity(q) for q in Q]), axis=0)[idx]
    before = np.sqrt(np.mean([(np.asarray(t) - model.gravity(q))[idx] ** 2 for q, t in zip(Qt, Tt)], axis=0))
    after = np.sqrt(np.mean([(np.asarray(t) - model.gravity(q, m, h))[idx] ** 2 for q, t in zip(Qt, Tt)], axis=0))
    links = {}
    for k, j in enumerate(model.names):
        if k not in idx:
            continue
        c0, c1 = h0[3 * k:3 * k + 3] / m0[k], h[3 * k:3 * k + 3] / m[k]
        links[link_of(j)] = {'mass_kg': [round(float(m0[k]), 4), round(float(m[k]), 4)],
                             'com_m': [np.round(c0, 4).tolist(), np.round(c1, 4).tolist()],
                             'com_moved_mm': round(float(np.linalg.norm(c1 - c0) * 1000), 1)}
    ok = bool(np.all(after <= np.maximum(PASS_FRACTION * peak, PASS_FLOOR_NM)))
    return {'method': 'leg_gravity: static holds, ridge toward the CAD prior (cad_legs_v2_inertials.json)',
            'poses_fit': len(Qf), 'poses_test': len(Qt), 'identifiable_directions': int(len(rows)),
            'held_out_rms_nm': {'before': dict(zip(names, np.round(before, 3).tolist())),
                                'after': dict(zip(names, np.round(after, 3).tolist()))},
            'pass': ok, 'total_mass_kg': [round(float(m0.sum()), 3), round(float(m.sum()), 3)], 'links': links}


def review_text(prop):
    lines = ['%-24s %15s %22s %8s' % ('link', 'mass kg', 'com shift mm', '')]
    for name, v in prop['links'].items():
        flag = '  CHECK' if v['com_moved_mm'] > 10 or abs(v['mass_kg'][1] / v['mass_kg'][0] - 1) > 0.2 else ''
        lines.append('%-24s %6.3f -> %6.3f %22.1f%s' % (name, v['mass_kg'][0], v['mass_kg'][1], v['com_moved_mm'],
                                                         flag))
    lines.append('legs %.3f -> %.3f kg; held-out %s' % (*prop['total_mass_kg'], 'PASS' if prop['pass'] else 'FAIL'))
    return '\n'.join(lines)


def apply(prop, numbers_path=None, sync=True):
    """Write the fitted mass and COM into masses.overrides (inertia scaled by the mass ratio)."""
    numbers_path = numbers_path or os.path.join(wisco_dir(), 'model', 'robot_numbers.yaml')
    text = open(numbers_path).read()
    data = yaml.safe_load(text)
    ov = data['masses'].get('overrides') or {}
    for link, v in prop['links'].items():
        o = dict(ov.get(link) or {})
        m_old = o.get('mass_kg', v['mass_kg'][0])
        o['mass_kg'] = v['mass_kg'][1]
        o['com'] = v['com_m'][1]
        if 'inertia' in o:
            o['inertia'] = [float('%.6g' % (x * v['mass_kg'][1] / m_old)) for x in o['inertia']]
        o['source'] = 'leg_gravity fit (gantry static holds), prior: CAD Legs V2'
        ov[link] = o
    start = text.index('  overrides:')
    end = text.index('\ncontrol:', start)
    block = yaml.safe_dump({'overrides': ov}, sort_keys=False, width=120)
    block = ''.join('  ' + line + '\n' for line in block.rstrip('\n').split('\n'))
    with open(numbers_path, 'w') as f:
        f.write(text[:start] + block.rstrip('\n') + text[end:])
    if sync:
        subprocess.run([sys.executable, 'sync_robot_folder.py'], cwd=os.path.dirname(numbers_path), check=True)


def main(argv=None):   # pragma: no cover - CLI; collect needs the robot
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['poses', 'collect', 'fit', 'apply'])
    ap.add_argument('--side', choices=['left', 'right'], default='left', help='poses: the leg the poses move')
    ap.add_argument('--only-side', choices=['left', 'right'], default=None,
                    help='collect: the launch runs only this leg (legs.launch.py side:=...)')
    ap.add_argument('--count', type=int, default=24)
    ap.add_argument('--poses')
    ap.add_argument('--data')
    ap.add_argument('--proposal')
    ap.add_argument('--out')
    args = ap.parse_args(argv)
    model = LegModel()
    if args.step == 'poses':
        P = [p.tolist() for p in pose_set(model, args.side, args.count)]
        yaml.safe_dump({'joints': model.names, 'poses': P}, open(args.out, 'w'))
    elif args.step == 'collect':
        # Standalone, collect loaded no calibration (every motor "unzeroed", so nothing was posed and every torque
        # recorded as 0) and had none of the powered guards: preflight, the hanging-pose check, the drive check, a
        # single commander, the way back on Ctrl-C (review, 2026-12-19). The guarded path is leg_autocal's stage.
        sys.exit('leg_gravity collect runs inside leg_autocal, with its guards: `leg_autocal --side %s --from gravity '
                 '--until gravity` (powered launch up, leg hanging), then `leg_gravity fit --data ...`'
                 % (args.only_side or args.side))
    elif args.step == 'fit':
        d = yaml.safe_load(open(args.data))
        prop = proposal(model, [np.array(r['q']) for r in d['holds']], [np.array(r['tau']) for r in d['holds']],
                        measured=d.get('measured'))
        print(review_text(prop))
        yaml.safe_dump(prop, open(args.out, 'w'), sort_keys=False)
        print('review it, then: leg_gravity apply --proposal', args.out)
    else:
        apply(yaml.safe_load(open(args.proposal)))
    return 0


if __name__ == '__main__':   # pragma: no cover
    sys.exit(main())
