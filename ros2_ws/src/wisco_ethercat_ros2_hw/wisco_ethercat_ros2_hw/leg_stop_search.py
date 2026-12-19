"""Powered hard-stop search for one Wisco V1 leg, from an UNCALIBRATED leg (leg_autocal stages stops_reference,
powered_stops, stops_proposal). Modelled on arm_stack/calib/limits.py find_stop.

Why a relative reference: before any zero, the drives read arbitrary multi-turn angles (right hip pitch -477 deg at
rest), and SafeCommandController clamps every target to the joint's position limits, so a target would be clamped
hundreds of degrees away. `stops_reference` (feedback launch, drives disabled) records where the leg hangs and writes a
calibration with coordinate_frame: relative whose soft limits are windows around that pose: the searched joints'
whole table travel either way (span + 5 deg), every other motor +/-2 deg (held). The powered launch loads it, so the
controller enforces the windows and the tool enforces the tighter limits below.

The search, per joint (KNEE first, then the knee is folded to KNEE_FOLD_DEG and held, then hip yaw, roll, pitch):
  * slow approach (SPEED), the others held at low stiffness; the target leads the joint by at most LAG_CONTACT and
    kp = cap / LAG_CONTACT, so pushing on a stop reaches the cap and no more;
  * cap = worst gravity torque on the path from hanging to that stop (CAD inertials, knee folded for the hips) +
    MARGIN_NM, never above 90 % of the drive's own cap; a stop that needs more is refused with the numbers;
  * contact = lag over 0.8 x LAG_CONTACT, stalled, torque at >= 85 % of the cap, for CONTACT_CYCLES cycles; back off
    BACKOFF and hit again: the two contacts must repeat within STOP_REPEAT;
  * abort (and hold) on a fault, a bus error, torque above 1.15 x cap, the joint moving the wrong way, or no contact
    within the travel limit: first stop: where it should be from hanging (pitch / roll / knee hang at ~0) within
    HANG_TOL; second stop: the table span + 5 deg past the first;
  * the zero comes from both contacts and the table stop angles (leg_zero_refine.two_stop_zero); a span that disagrees
    with the table by more than 2 deg writes nothing.
Hip yaw has no gravity reference: its first stop may be anywhere within the span (+5 deg); the span check guards it.
"""

from __future__ import annotations

import math

import numpy as np

DEG = math.pi / 180.0
ORDER = ('knee', 'hip_yaw', 'hip_roll', 'hip_pitch')
KNEE_FOLD_DEG = 150.0            # knee held here (10 deg short of its stop) while the hips search: shorter lever
SPEED = 0.1                      # rad/s
LAG_CONTACT = 4.0 * DEG
CONTACT_CYCLES = 5
STALL_RAD_S = 0.03
BACKOFF = 5.0 * DEG
STOP_REPEAT = 0.25 * DEG
HANG_TOL = 15.0 * DEG
EXTRA = 5.0 * DEG
MARGIN_NM = 5.0
HOLD_KP = {'x8_150': 60.0, 'x6_60': 30.0, 'x4_36': 10.0}
HOLD_KD = 1.0
GRAVITY_REFERENCED = ('knee', 'hip_roll', 'hip_pitch')     # these hang at ~0: the first stop's travel is known


class SearchAborted(RuntimeError):
    pass


# --------------------------------------------------------------------------- planning

def plan(model, table, side, drive_caps, knee_fold_deg=KNEE_FOLD_DEG, margin_nm=MARGIN_NM):
    """Per joint and end: {stop (rad), cap (Nm), gravity (Nm), feasible, why}. drive_caps: {motor: Nm} (the drive's
    0x6072 cap). The hips are planned with the knee folded to knee_fold_deg."""
    out = {}
    kk = model.names.index('%s_knee' % side)
    for j in ORDER:
        name = '%s_%s' % (side, j)
        k = model.names.index(name)
        ends = {}
        for end in ('lower', 'upper'):
            stop = table.stop_reference(name, end)
            worst = 0.0
            for a in np.linspace(0.0, stop, 120):
                q = np.zeros(model.n)
                q[k] = a
                if j != 'knee':
                    q[kk] = knee_fold_deg * DEG
                worst = max(worst, abs(float(model.gravity(q)[k])))
            limit = 0.9 * float(drive_caps[name])
            cap = min(worst + margin_nm, limit)
            ok = worst + margin_nm <= limit
            ends[end] = {'stop': stop, 'cap': cap, 'gravity': worst, 'feasible': ok,
                         'why': '' if ok else 'needs %.1f Nm (gravity %.1f + margin %.1f), the drive cap allows %.1f'
                         % (worst + margin_nm, worst, margin_nm, limit)}
        out[name] = ends
    return out


def drive_caps(hw, motors):
    """{motor: Nm} the drive's own torque cap (max_torque_permille x torque per mille) from a HardwareConfig."""
    joints = {j.name: j for j in hw.joints}
    return {m: joints[m].max_torque_permille * float(joints[m].model['effort_nm_per_permille']) for m in motors}


def reference_calibration(table, side, start, previous=None, searched=None):
    """The relative calibration the powered search runs under: windows around `start` ({motor: rad, current
    coordinates}): searched joints +/- (table span + EXTRA), every other motor +/- 2 deg."""
    searched = searched or ['%s_%s' % (side, j) for j in ORDER]
    soft = {}
    for m, q in start.items():
        if m in searched:
            span = table.stop_reference(m, 'upper') - table.stop_reference(m, 'lower')
            w = span + EXTRA
        else:
            w = 2.0 * DEG
        soft[m] = [float(q - w), float(q + w)]
    prev = previous or {}
    return {'robot': 'wisco_v1_legs', 'coordinate_frame': 'relative',
            'zero_offsets_rad': dict(prev.get('zero_offsets_rad') or {}),
            'soft_limits_rad': soft,
            'commissioning': {'method': 'leg_stop_search', 'relative_motion': True,
                              'start_rad': {m: float(q) for m, q in start.items()}, 'searched': list(searched)}}


# --------------------------------------------------------------------------- the search

class Searcher:
    """Drives one leg through its stop searches. backend: read() -> {motor: MotorState}, command(targets, kp, kd),
    wait(), release(), dt. All angles are in the coordinates the backend reports (relative before zeroing)."""

    def __init__(self, backend, motors, models, log=print, speed=SPEED):
        self.b, self.motors, self.log, self.speed = backend, list(motors), log, speed
        st = backend.read()
        self.hold = {m: st[m].q for m in self.motors}
        self.kp = {m: HOLD_KP.get(models.get(m, ''), 20.0) for m in self.motors}
        self.kd = {m: HOLD_KD for m in self.motors}

    def _check(self, st, joint, cap):
        bad = [m for m in self.motors if st[m].fault or not st[m].enabled]
        if bad:
            raise SearchAborted('%s faulted or left operation enabled' % ', '.join(bad))
        if abs(st[joint].tau) > 1.15 * cap:
            raise SearchAborted('%s torque %.1f Nm above 1.15 x the %.1f Nm cap' % (joint, st[joint].tau, cap))

    def _step(self, joint, target, kp):
        targets = dict(self.hold)
        targets[joint] = target
        kps = dict(self.kp)
        kps[joint] = kp
        self.b.command(targets, kps, self.kd)
        self.b.wait()
        return self.b.read()

    def move(self, joint, goal, cap, speed=None):
        """Slowly to `goal` (the joint's own hold stiffness), then hold it there."""
        speed = speed or self.speed
        st = self.b.read()
        target = st[joint].q
        step = speed * self.b.dt
        while abs(goal - target) > 1e-9:
            target += max(-step, min(step, goal - target))
            st = self._step(joint, target, self.kp[joint])
            self._check(st, joint, max(cap, 3.0))
        for _ in range(int(0.5 / self.b.dt)):
            st = self._step(joint, target, self.kp[joint])
        self.hold[joint] = target
        return st[joint].q

    def approach(self, joint, direction, limit, cap, speed=None):
        """Toward `limit` until contact; returns the contact angle. Raises SearchAborted at the limit."""
        speed = speed or self.speed
        kp = cap / LAG_CONTACT
        st = self.b.read()
        q0 = st[joint].q
        target = q0
        step = speed * self.b.dt
        n = 0
        while True:
            q = st[joint].q
            if direction * (limit - target) > 0:
                target += direction * min(step, direction * (limit - target))
            if direction * (target - q) > LAG_CONTACT:                         # never more than LAG_CONTACT ahead:
                target = q + direction * LAG_CONTACT                           # the push on a stop is at most the cap
            st = self._step(joint, target, kp)
            self._check(st, joint, cap)
            s = st[joint]
            if direction * (s.q - q0) < -3.0 * DEG:
                raise SearchAborted('%s moved %.1f deg the wrong way: its direction is flipped, or something pulls '
                                    'it' % (joint, (s.q - q0) / DEG))
            if (direction * (target - s.q) > 0.8 * LAG_CONTACT and abs(s.qd) < STALL_RAD_S
                    and direction * s.tau >= 0.85 * cap):
                n += 1
                if n >= CONTACT_CYCLES:
                    return float(s.q)
            else:
                n = 0
            if direction * (limit - target) <= 0 and direction * (target - s.q) < 0.5 * DEG:
                raise SearchAborted('%s reached its travel limit (%.1f deg from where the search started) with no '
                                    'stop: a missed stop or a flipped direction' % (joint, (limit - q0) / DEG))

    def find_stop(self, joint, direction, limit, cap):
        """Two contacts (backing off BACKOFF between them) that repeat within STOP_REPEAT; returns their mean."""
        hits = []
        for k in range(2):
            hits.append(self.approach(joint, direction, limit, cap))
            self.log('  %s %s stop: contact at %+.2f deg' % (joint, 'upper' if direction > 0 else 'lower',
                                                           hits[-1] / DEG))
            self.move(joint, hits[-1] - direction * BACKOFF, cap)
        if abs(hits[0] - hits[1]) > STOP_REPEAT:
            raise SearchAborted('%s stop did not repeat within %.2f deg (%.2f, %.2f)'
                                % (joint, STOP_REPEAT / DEG, hits[0] / DEG, hits[1] / DEG))
        return float(np.mean(hits)), hits

    def search_joint(self, joint, kind, ends, start, confirm=None):
        """Both stops of one joint. ends: plan()[joint]; start: where it hung (current coordinates). The lower stop
        first; returns {'lower': (mean, hits), 'upper': (mean, hits)}."""
        lo, hi = ends['lower'], ends['upper']
        span = hi['stop'] - lo['stop']
        for end in (lo, hi):
            if not end['feasible']:
                raise SearchAborted('%s: %s' % (joint, end['why']))
        if confirm is not None:
            confirm(joint, lo, hi)
        if kind in GRAVITY_REFERENCED:
            # hanging is ~0: the lower stop should be |lower| away (within HANG_TOL); not later than that
            first_limit = start + (lo['stop'] - HANG_TOL)
        else:
            first_limit = start - (span + EXTRA)
        lower, lhits = self.find_stop(joint, -1, first_limit, lo['cap'])
        if kind in GRAVITY_REFERENCED and abs((lower - start) - lo['stop']) > HANG_TOL:
            raise SearchAborted('%s lower stop found %.1f deg from hanging, the table says %.1f: a flipped '
                                'direction or a different stop' % (joint, (lower - start) / DEG, lo['stop'] / DEG))
        upper, uhits = self.find_stop(joint, +1, lower + span + EXTRA, hi['cap'])
        return {'lower': (lower, lhits), 'upper': (upper, uhits)}


def search_leg(searcher, side, plan_, start, table, confirm=None, joints=ORDER, log=print):
    """The whole leg in ORDER. After the knee, it is folded to KNEE_FOLD_DEG (absolute, from its fresh two-stop zero)
    and held there for the hips; at the end every joint returns to where it hung. Returns {joint: two_stop_zero}."""
    from .leg_zero_refine import two_stop_zero
    if any(j in joints for j in ('hip_roll', 'hip_pitch')) and 'knee' not in joints:
        raise SearchAborted('the hip pitch / roll stops are planned with the knee folded to %.0f deg, which needs the '
                            'knee searched first: include the knee' % KNEE_FOLD_DEG)
    out = {}
    for j in [j for j in ORDER if j in joints]:
        name = '%s_%s' % (side, j)
        log('\n-- %s --' % name)
        found = searcher.search_joint(name, j, plan_[name], start[name], confirm)
        res = two_stop_zero(found['lower'][0], found['upper'][0], plan_[name]['lower']['stop'],
                            plan_[name]['upper']['stop'])
        res['contacts_deg'] = {e: [h / DEG for h in found[e][1]] for e in ('lower', 'upper')}
        out[name] = res
        log('  %s: zero %+.2f deg (lower end %+.2f, upper end %+.2f); span %.1f vs table %.1f%s' % (
            name, res['delta_rad'] / DEG, res['lower_estimate_deg'], res['upper_estimate_deg'],
            res['range_measured_deg'], res['range_cad_deg'], '' if res['range_ok'] else '  SPAN OFF'))
        if j == 'knee':
            fold = KNEE_FOLD_DEG * DEG + res['delta_rad']             # absolute 150 deg in these coordinates
            searcher.move(name, fold, plan_[name]['upper']['cap'])
        else:
            searcher.move(name, start[name], max(plan_[name]['lower']['cap'], plan_[name]['upper']['cap']))
    knee = '%s_knee' % side
    if knee in out:
        searcher.move(knee, start[knee], plan_[knee]['upper']['cap'])
    return out


def stops_calibration(previous, results, start, table, side, written_zeros=None):
    """The URDF-frame calibration after the search: zero += delta for every joint whose span agreed with the table;
    motors without a zero yet (the ankles) keep +/-2 deg windows around where they are, so nothing is commanded
    across their uncalibrated readings."""
    prev_zeros = dict((previous or {}).get('zero_offsets_rad') or {})
    zeros = dict(prev_zeros)
    for name, res in results.items():
        if res['range_ok']:
            zeros[name] = float(prev_zeros.get(name, 0.0) + res['delta_rad'])
    soft = {}
    for m, q in start.items():
        if m not in zeros:
            soft[m] = [float(q - 2.0 * DEG), float(q + 2.0 * DEG)]
    data = {'robot': 'wisco_v1_legs', 'coordinate_frame': 'urdf', 'zero_offsets_rad': zeros,
            'zeroing': {'method': 'powered stop search (leg_autocal)',
                        'joints': {n: {k: v for k, v in r.items() if k != 'delta_rad'} | {'delta_deg': r['delta_rad'] / DEG}
                                   for n, r in results.items()}}}
    if soft:
        data['soft_limits_rad'] = soft
        data['zeroing']['held_uncalibrated'] = sorted(soft)
    return data
