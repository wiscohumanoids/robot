"""Powered hard-stop search for one Wisco V1 leg, from an UNCALIBRATED leg (leg_autocal stages stops_reference,
powered_stops, stops_proposal). Modelled on arm_stack/calib/limits.py find_stop.

Why a relative reference: before any zero, the drives read arbitrary multi-turn angles (right hip pitch -477 deg at
rest), and SafeCommandController clamps every target to the joint's position limits, so a target would be clamped
hundreds of degrees away. `stops_reference` (feedback launch, drives disabled) records where the leg hangs and writes a
calibration with coordinate_frame: relative whose soft limits are windows around that pose: the searched joints'
whole table travel either way (span + 5 deg), every other motor +/-2 deg (held). The powered launch loads it, so the
controller enforces the windows and the tool enforces the tighter limits below.

The search, per joint (KNEE first, then the knee is folded to KNEE_FOLD_DEG and held, then hip yaw, roll, pitch):
  * a jog check first: a +/-2 deg command that /joint_states must show the right way (commands that never reach the
    drive look exactly like a hold);
  * slow approach (SPEED), the others held at low stiffness; the target leads the joint by at most LAG_CONTACT. The
    push is kp x lead + a feedforward: kp at most the controller's max_kp (SafeCommandController clamps it: legs.yaml
    mit_max_kp 40), the feedforward ramping while the joint lags, within max_command and cap - kp x LAG_CONTACT, so
    pushing on a stop reaches the cap and no more; ahead of the target (friction broke) it unwinds;
  * no progress (< 1 deg in NO_PROGRESS_S) while the push is still below the cap: abort (commands not applied);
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
EXTRA = 5.0 * DEG                # the tool's travel limit past the table span
WINDOW_EXTRA = 10.0 * DEG        # the controller's window past it: clear of SafeCommandController's 0.1 rad soft
                                 # margin, where it scales the feedforward down
MARGIN_NM = 5.0
HOLD_KP = {'x8_150': 60.0, 'x6_60': 30.0, 'x4_36': 10.0}
HOLD_KD = 1.0
GRAVITY_REFERENCED = ('knee', 'hip_roll', 'hip_pitch')     # these hang at ~0: the first stop's travel is known
RAMP_S = 2.0                     # the feedforward reaches its share of the cap in ~2 s of full lag
NO_PROGRESS_S = 4.0              # less than 1 deg in this long, below the cap: abort
JOG = 2.0 * DEG                  # the pre-search jog
HELD_WINDOW = 60.0 * DEG         # window of a motor that is only held (an unzeroed ankle): where the foot may drift
                                 # under the damped hold and still be commanded (2026-12-05_v6.yaml, user 2026-12-18)
JOG_SEEN = 1.0 * DEG
JOG_TIMEOUT_S = 3.0
SETTLE_S = 3.0                   # a move: this long at its target to settle within 1 deg ...
MOVE_TOL = 3.0 * DEG             # ... else it is accepted within this, or aborts
MOVE_SLACK_S = 15.0              # every loop has a time budget: distance / speed + slack
APPROACH_SLACK_S = 30.0
RETURN_CAP_NM = 12.0             # the way back to hanging: gravity helps it down, this beats friction


class SearchAborted(RuntimeError):
    pass


# --------------------------------------------------------------------------- planning

def plan(model, table, side, drive_caps, knee_fold_deg=KNEE_FOLD_DEG, margin_nm=MARGIN_NM):
    """Per joint and end: {stop (rad), cap (Nm), gravity (Nm), feasible, why}. drive_caps: {motor: Nm} (the drive's
    0x6072 cap). The hips are planned with the knee folded to knee_fold_deg."""
    out = {}
    kk = model.names.index('%s_knee' % side)
    other_leg = table.table.get('cad_other_leg_contact_deg') or {}
    for j in ORDER:
        name = '%s_%s' % (side, j)
        k = model.names.index(name)
        ends = {}
        if not table.has_stop_reference(name):
            why = 'no reference stop in the table (stop_reference_deg): not searched' 
            out[name] = {end: {'stop': None, 'cap': 0.0, 'gravity': 0.0, 'feasible': False, 'why': why, 'note': ''}
                         for end in ('lower', 'upper')}
            continue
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
            hit = (other_leg.get(name) or [None, None])[0 if end == 'lower' else 1]
            first = hit is not None and (hit * DEG > stop if end == 'lower' else hit * DEG < stop)
            note = ('with the other leg on the rig (standing at zero) its foot is hit at %+.1f deg, before this stop '
                    '(%+.1f): the span check then rejects the zero' % (hit, stop / DEG)) if first else ''
            if hit is not None and not first and abs(hit * DEG - stop) < 2 * DEG:
                note = ('the other leg\'s foot (standing at zero) is only %.1f deg past this stop: keep it clear'
                        % abs(hit - stop / DEG))
            ends[end] = {'stop': stop, 'cap': cap, 'gravity': worst, 'feasible': ok, 'note': note,
                         'why': '' if ok else 'needs %.1f Nm (gravity %.1f + margin %.1f), the drive cap allows %.1f'
                         % (worst + margin_nm, worst, margin_nm, limit)}
        out[name] = ends
    return out


def drive_caps(hw, motors):
    """{motor: Nm} the drive's own torque cap (max_torque_permille x torque per mille) from a HardwareConfig."""
    joints = {j.name: j for j in hw.joints}
    return {m: joints[m].max_torque_permille * float(joints[m].model['effort_nm_per_permille']) for m in motors}


def controller_limits(hw, motors):
    """{'max_kp': {motor: Nm/rad}, 'max_command': {motor: Nm}}: the mit_controller clamps, from the same generator the
    launch writes its parameters with (HardwareConfig.controller_parameters)."""
    p = hw.controller_parameters()
    names = p['joints']
    out = {'max_kp': {}, 'max_command': {}}
    for key in out:
        out[key] = {n: float(v) for n, v in zip(names, p[key]) if n in motors}
    return out


def reference_calibration(table, side, start, previous=None, searched=None):
    """The relative calibration the powered search runs under: windows around `start` ({motor: rad, current
    coordinates}): searched joints +/- (table span + WINDOW_EXTRA), every other motor +/- HELD_WINDOW. hang_rad: where
    the leg hung, in this file's coordinates (leg_autocal.at_reference)."""
    searched = searched or ['%s_%s' % (side, j) for j in ORDER]
    soft = {}
    for m, q in start.items():
        travel = table.travel(m) if m in searched else None
        if travel is not None:
            w = (travel[1] - travel[0]) + WINDOW_EXTRA
        else:
            w = HELD_WINDOW
        soft[m] = [float(q - w), float(q + w)]
    prev = previous or {}
    return {'robot': 'wisco_v1_legs', 'coordinate_frame': 'relative',
            'zero_offsets_rad': dict(prev.get('zero_offsets_rad') or {}),
            'soft_limits_rad': soft,
            'hang_rad': {m: float(q) for m, q in start.items()},
            'commissioning': {'method': 'leg_stop_search', 'relative_motion': True,
                              'start_rad': {m: float(q) for m, q in start.items()}, 'searched': list(searched)}}


# --------------------------------------------------------------------------- the search

class Searcher:
    """Drives one leg through its stop searches. backend: read() -> {motor: MotorState}, command(targets, kp, kd),
    wait(), release(), dt. All angles are in the coordinates the backend reports (relative before zeroing)."""

    def __init__(self, backend, motors, models, log=print, speed=SPEED, limits=None):
        """limits: the mit_controller's own clamps, {'max_kp': {motor: Nm/rad}, 'max_command': {motor: Nm}}
        (controller_limits()): SafeCommandController clamps every kp and feedforward to them, so the push is planned
        inside them."""
        self.b, self.motors, self.log, self.speed = backend, list(motors), log, speed
        limits = limits or {}
        self.max_kp = dict(limits.get('max_kp') or {})
        self.max_ff = dict(limits.get('max_command') or {})
        st = backend.read()
        self.hold = {m: st[m].q for m in self.motors}
        self.kp = {m: min(HOLD_KP.get(models.get(m, ''), 20.0), self.max_kp.get(m, math.inf)) for m in self.motors}
        self.kd = {m: HOLD_KD for m in self.motors}
        self.ff = {m: 0.0 for m in self.motors}

    def _check(self, st, joint, cap):
        bad = [m for m in self.motors if st[m].fault or not st[m].enabled]
        if bad:
            raise SearchAborted('%s faulted or left operation enabled' % ', '.join(bad))
        if abs(st[joint].tau) > 1.15 * cap:
            raise SearchAborted('%s torque %.1f Nm above 1.15 x the %.1f Nm cap' % (joint, st[joint].tau, cap))

    def _step(self, joint, target, kp, ff=0.0):
        targets = dict(self.hold)
        targets[joint] = target
        kps = dict(self.kp)
        kps[joint] = kp
        ffs = dict(self.ff)
        ffs[joint] = ff
        self.b.command(targets, kps, self.kd, ffs)
        self.b.wait()
        return self.b.read()

    def push_gains(self, joint, cap):
        """(kp, ki, ff_max): kp at most the controller's max_kp; the rest of the push up to `cap` comes from a
        feedforward that ramps (rate ki x lead) while the joint lags, never above the controller's max_command or
        cap - kp x LAG_CONTACT. The total push is therefore at most `cap` (at LAG_CONTACT lead)."""
        kp = min(cap / LAG_CONTACT, self.max_kp.get(joint, math.inf))
        ff_max = max(0.0, min(cap - kp * LAG_CONTACT, self.max_ff.get(joint, math.inf)))
        ki = cap / (LAG_CONTACT * RAMP_S)
        return kp, ki, ff_max

    def _drive(self, joint, direction, target, q, ff, ki, ff_max, kp):
        """One feedforward update: ramp while lagging, unwind when ahead, within [-ff_max, ff_max] (direction frame)."""
        lead = direction * (target - q)
        ff = min(max(ff + ki * lead * self.b.dt, -ff_max), ff_max)
        return ff

    def move(self, joint, goal, cap, speed=None, timeout_s=None):
        """Slowly to `goal`, pushing at most `cap` (stiffness within max_kp plus the ramped feedforward), then hold
        there. Aborts if the joint stops following (no progress for NO_PROGRESS_S while the target leads)."""
        speed = speed or self.speed
        kp, ki, ff_max = self.push_gains(joint, max(cap, 3.0))
        st = self.b.read()
        q = st[joint].q
        target, ff = q, 0.0
        step = speed * self.b.dt
        direction = 1.0 if goal >= q else -1.0
        last_q, still, at_target, elapsed = q, 0.0, 0.0, 0.0
        budget = abs(goal - q) / speed + MOVE_SLACK_S
        settle = int(0.5 / self.b.dt)
        while True:
            if abs(goal - target) > 1e-9:
                target += max(-step, min(step, goal - target))
            ff = self._drive(joint, direction, target, q, ff, ki, ff_max, kp)
            st = self._step(joint, target, kp, direction * ff)
            self._check(st, joint, max(cap, 3.0) / 0.87)
            q = st[joint].q
            elapsed += self.b.dt
            if abs(q - last_q) > 1.0 * DEG:
                last_q, still = q, 0.0
            else:
                still += self.b.dt
            if abs(goal - target) <= 1e-9:
                at_target += self.b.dt
                if abs(goal - q) < 1.0 * DEG:
                    settle -= 1
                    if settle <= 0:
                        break
                elif at_target > SETTLE_S:
                    if abs(goal - q) <= MOVE_TOL:
                        break                                     # held a little off (friction): close enough
                    raise SearchAborted('%s did not reach %.1f deg (stopped at %.1f): blocked, or friction / gravity '
                                        'beyond the %.1f Nm push' % (joint, goal / DEG, q / DEG, max(cap, 3.0)))
            elif still > NO_PROGRESS_S:
                raise SearchAborted('%s stopped following its move at %.1f deg (goal %.1f): blocked, or the push '
                                    'cannot overcome friction / gravity under the %.1f Nm cap' % (
                                        joint, q / DEG, goal / DEG, max(cap, 3.0)))
            if elapsed > budget:
                raise SearchAborted('%s move to %.1f deg took longer than %.0f s' % (joint, goal / DEG, budget))
        self.hold[joint] = goal
        self.ff[joint] = direction * ff
        return q

    def jog_check(self, joint, cap, amount=JOG):
        """A small commanded move that /joint_states must show, the right way, before any search: commands that are
        not applied (or a flipped direction) look exactly like a hold. Tries + then - (a stop may be on one side)."""
        st = self.b.read()
        q0 = st[joint].q
        kp, ki, ff_max = self.push_gains(joint, max(cap, 3.0))
        for direction in (+1.0, -1.0):
            target, ff, q, best = q0, 0.0, q0, 0.0
            for _ in range(int(JOG_TIMEOUT_S / self.b.dt)):
                if direction * (q0 + direction * amount - target) > 0:
                    target += direction * min(self.speed * self.b.dt, direction * (q0 + direction * amount - target))
                ff = self._drive(joint, direction, target, q, ff, ki, ff_max, kp)
                st = self._step(joint, target, kp, direction * ff)
                self._check(st, joint, max(cap, 3.0) / 0.87)
                q = st[joint].q
                best = max(best, direction * (q - q0))
                if direction * (q - q0) < -JOG_SEEN:
                    self.move(joint, q0, cap)
                    raise SearchAborted('%s moved %.2f deg for a %+.1f deg command: its direction is flipped'
                                        % (joint, (q - q0) / DEG, direction * amount / DEG))
                if best >= JOG_SEEN:
                    break
            self.move(joint, q0, cap)
            if best >= JOG_SEEN:
                return direction * best
        raise SearchAborted('%s did not move for a +/-%.1f deg command (pushing up to %.1f Nm): the commands are not '
                            'reaching the drive (controller, kp clamp) or friction is above the cap'
                            % (joint, amount / DEG, max(cap, 3.0)))

    def approach(self, joint, direction, limit, cap, speed=None, end_ok=False):
        """Toward `limit` until contact; returns the contact angle. Raises SearchAborted at the limit (end_ok: returns
        None there instead), or when the joint stops progressing while the push is still below the cap (commands not
        applied, kp clamp)."""
        speed = speed or self.speed
        kp, ki, ff_max = self.push_gains(joint, cap)
        st = self.b.read()
        q0 = st[joint].q
        q = q0
        target, ff = q0, 0.0
        step = speed * self.b.dt
        n = 0
        last_q, still, elapsed = q0, 0.0, 0.0
        budget = abs(limit - q0) / speed + APPROACH_SLACK_S
        while True:
            elapsed += self.b.dt
            if elapsed > budget:
                raise SearchAborted('%s search toward %.1f deg took longer than %.0f s' % (joint, limit / DEG, budget))
            if direction * (limit - target) > 0:
                target += direction * min(step, direction * (limit - target))
            if direction * (target - q) > LAG_CONTACT:                         # never more than LAG_CONTACT ahead:
                target = q + direction * LAG_CONTACT                           # the push on a stop is at most the cap
            if direction * (q - target) > 0:                                   # ahead (friction broke): no pull-back
                target = q
            ff = self._drive(joint, direction, target, q, ff, ki, ff_max, kp)
            st = self._step(joint, target, kp, direction * ff)
            self._check(st, joint, cap)
            s = st[joint]
            q = s.q
            if direction * (s.q - q0) < -3.0 * DEG:
                raise SearchAborted('%s moved %.1f deg the wrong way: its direction is flipped, or something pulls '
                                    'it' % (joint, (s.q - q0) / DEG))
            pushing = direction * s.tau >= 0.85 * cap
            if direction * (target - s.q) > 0.8 * LAG_CONTACT and abs(s.qd) < STALL_RAD_S and pushing:
                n += 1
                if n >= CONTACT_CYCLES:
                    return float(s.q)
            else:
                n = 0
            if direction * (s.q - last_q) > 1.0 * DEG:
                last_q, still = s.q, 0.0
            else:
                still += self.b.dt
            if still > NO_PROGRESS_S and not pushing:
                raise SearchAborted('%s moved less than 1 deg in %.0f s with the push at %.1f of %.1f Nm: the commands '
                                    'are not reaching the drive, or the controller clamps them (max_kp %s, '
                                    'max_command %s)' % (joint, NO_PROGRESS_S, direction * s.tau, cap,
                                                         self.max_kp.get(joint, '-'), self.max_ff.get(joint, '-')))
            if direction * (limit - target) <= 0 and direction * (target - s.q) < 0.5 * DEG:
                if end_ok:
                    self.hold[joint] = limit
                    self.ff[joint] = direction * ff
                    return None
                raise SearchAborted('%s reached its travel limit (%.1f deg from where the search started) with no '
                                    'stop: a missed stop or a flipped direction' % (joint, (limit - q0) / DEG))

    def sweep(self, joint, direction, end, cap):
        """Powered ROM: toward the soft limit `end`, pushing at most `cap` (within the controller's clamps).
        Returns ('soft_limit', angle) when it got there, ('blocked', angle) when something stopped it first. Holds
        where it ended."""
        q0 = self.b.read()[joint].q
        if direction * (end - q0) <= 0:
            return 'soft_limit', q0
        q = self.approach(joint, direction, end, cap, end_ok=True)
        if q is None:
            return 'soft_limit', self.b.read()[joint].q
        self.hold[joint] = q
        return 'blocked', q

    def return_all(self, start, joints, cap=RETURN_CAP_NM, log=print):
        """Every joint in `joints` slowly back to `start` (where it hung), hips before the knee: the way out of an
        abort with the leg posed. Each joint's failure is logged and the next one still tried. Returns the joints that
        did not get back."""
        stuck = []
        for joint in joints:
            if joint not in start:
                continue
            try:
                q = self.b.read()[joint].q
                if abs(q - start[joint]) > 1.0 * DEG:
                    log('  returning %s from %+.1f to %+.1f deg' % (joint, q / DEG, start[joint] / DEG))
                    self.move(joint, start[joint], cap)
                self.hold[joint] = start[joint]
            except Exception as e:  # noqa: BLE001 - keep going: the other joints still need to come back
                log('  %s could not return: %s' % (joint, e))
                stuck.append(joint)
        return stuck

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
        if confirm is not None:      # search_leg confirms every joint before anything moves and passes None
            confirm(joint, lo, hi)
        moved = self.jog_check(joint, min(lo['cap'], hi['cap']))
        self.log('  %s: jog check moved %+.2f deg as commanded' % (joint, moved / DEG))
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


def search_leg(searcher, side, plan_, start, table, confirm=None, joints=None, log=print):
    """The whole leg in ORDER (default: every joint with a reference stop in the table). After the knee, it is
    folded to KNEE_FOLD_DEG (absolute, from its fresh two-stop zero) and held there for the hips; at the end every
    joint returns to where it hung. Returns {joint: two_stop_zero}."""
    from .leg_zero_refine import two_stop_zero
    if joints is None:
        joints = [j for j in ORDER if table.has_stop_reference('%s_%s' % (side, j))]
    if any(j in joints for j in ('hip_roll', 'hip_pitch')) and 'knee' not in joints:
        raise SearchAborted('the hip pitch / roll stops are planned with the knee folded to %.0f deg, which needs the '
                            'knee searched first: include the knee' % KNEE_FOLD_DEG)
    todo = [j for j in ORDER if j in joints]
    # every plan checked, and every joint confirmed, BEFORE anything moves: no prompt ever waits with the leg posed
    bad = ['%s_%s %s: %s' % (side, j, end, plan_['%s_%s' % (side, j)][end]['why']) for j in todo
           for end in ('lower', 'upper') if not plan_['%s_%s' % (side, j)][end]['feasible']]
    if bad:
        raise SearchAborted('not searchable under the caps, nothing moved: ' + '; '.join(bad))
    if confirm is not None:
        for j in todo:
            name = '%s_%s' % (side, j)
            confirm(name, plan_[name]['lower'], plan_[name]['upper'])
    back = ['%s_%s' % (side, j) for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee')]
    try:
        return _search_all(searcher, side, plan_, start, todo, log, two_stop_zero)
    except BaseException:
        log('\nThe search stopped: bringing the leg back to where it hung (hips first, then the knee).')
        stuck = searcher.return_all(start, back, log=log)
        if stuck:
            log('NOT back: %s. The last command is still held; support the leg before stopping the tool.'
                % ', '.join(stuck))
        raise


def _search_all(searcher, side, plan_, start, todo, log, two_stop_zero):
    out = {}
    for j in todo:
        name = '%s_%s' % (side, j)
        log('\n-- %s --' % name)
        found = searcher.search_joint(name, j, plan_[name], start[name])
        res = two_stop_zero(found['lower'][0], found['upper'][0], plan_[name]['lower']['stop'],
                            plan_[name]['upper']['stop'])
        res['contacts_deg'] = {e: [h / DEG for h in found[e][1]] for e in ('lower', 'upper')}
        out[name] = res
        log('  %s: zero %+.2f deg (lower end %+.2f, upper end %+.2f); span %.1f vs table %.1f%s' % (
            name, res['delta_rad'] / DEG, res['lower_estimate_deg'], res['upper_estimate_deg'],
            res['range_measured_deg'], res['range_cad_deg'], '' if res['range_ok'] else '  SPAN OFF'))
        if j == 'knee' and any(h in todo for h in ('hip_roll', 'hip_pitch')):
            fold = KNEE_FOLD_DEG * DEG + res['delta_rad']             # absolute 150 deg in these coordinates
            searcher.move(name, fold, plan_[name]['upper']['cap'])     # only when the hips that need it follow
        elif j == 'knee':
            searcher.move(name, start[name], plan_[name]['upper']['cap'])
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
            soft[m] = [float(q - HELD_WINDOW), float(q + HELD_WINDOW)]
    # where the leg hung, in the new coordinates: q = direction * raw - zero, so a zero that grows by d moves it by -d
    hang = {m: float(q - (zeros.get(m, 0.0) - prev_zeros.get(m, 0.0))) for m, q in start.items()}
    data = {'robot': 'wisco_v1_legs', 'coordinate_frame': 'urdf', 'zero_offsets_rad': zeros, 'hang_rad': hang,
            'zeroing': {'method': 'powered stop search (leg_autocal)',
                        'joints': {n: {k: v for k, v in r.items() if k != 'delta_rad'} | {'delta_deg': r['delta_rad'] / DEG}
                                   for n, r in results.items()}}}
    if soft:
        data['soft_limits_rad'] = soft
        data['zeroing']['held_uncalibrated'] = sorted(soft)
    return data
