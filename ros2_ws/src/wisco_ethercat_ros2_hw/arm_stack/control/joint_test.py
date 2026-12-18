"""`arm joint-test [JOINTS...] [--amp-deg A] [--speed V] [--yes]`: one joint at a time.

A smoke test before any whole-arm stage. From the pose the arm is holding, each
joint in turn jogs +A, -A and back (min-jerk, peak V rad/s) while every other
joint holds. Between joints it waits for Enter (holding), so you watch one
motor at a time; --yes runs straight through. It ends holding (no rest move).

It trips, holds where the arm is and stops the test when:
  - the jogged joint lags its target by more than TRACK_TRIP_DEG,
  - any other joint moves more than OTHERS_TRIP_DEG off its hold (the wrong
    motor moved, or the arm is shaking),
  - any joint goes faster than twice the planned peak speed (plus a margin).
On healthy drives the jog tracks within a few tenths of a degree (arm01, Nov 24:
0.3 deg on the gravity sweeps). JOINTS: names or J numbers (1-based); default all.
With a `gripper:` in the arm config the gripper is J8 (hardware only), jogged
through its own controller while the arm holds.
"""

from __future__ import annotations

import numpy as np

from ..calib.common import DEG, clear_of_keep_out
from ..hw.indicator_cube import hold_while
from .motion import Trace, hold_and_average, move_to

AMP_DEG = 5.0
SPEED = 0.2            # rad/s, the min-jerk peak
TRACK_TRIP_DEG = 2.0
OTHERS_TRIP_DEG = 1.0
VEL_MARGIN = 0.2       # rad/s on top of 2x the peak
SAFETY_DEG = 10.0      # --keep-going: the only position stop left (any joint this far off)
HELD_SAFETY_RAD_S = 3.5  # --keep-going: a held joint this fast stops it (a slip under load is noted below this)
# Speed stops use the speed the measured position shows over SPEED_WINDOW_S, not the
# drive's speed reading (0x606C). Under load a gearbox stick-slip clunk reads 2-5 rad/s
# for 4-28 ms while the position moves about 1 deg, sometimes the other way (arm01 J7,
# 3.4 kg, 2026-11-30); such a reading is only noted. A real runaway at 2.8 rad/s shows
# ~5 deg of position in the window, and the 10 deg position stops still apply.
SPEED_WINDOW_S = 0.03
LIMIT_MARGIN_DEG = 3.0


def parse_joints(names, tokens):
    if not tokens:
        return list(range(len(names)))
    out = []
    for t in tokens:
        t = t.strip()
        if t in names:
            out.append(names.index(t))
        elif t.upper().startswith('J') and t[1:].isdigit() and 1 <= int(t[1:]) <= len(names):
            out.append(int(t[1:]) - 1)
        elif t.isdigit() and 1 <= int(t) <= len(names):
            out.append(int(t) - 1)
        else:
            raise ValueError('unknown joint %r (names, J1..J%d or 1..%d)' % (t, len(names), len(names)))
    return out


def jog_targets(model, keep_out, base, j, amp, slide=False, side='both'):
    """+amp, -amp, back: each side clipped inside the soft limits, dropped if it would
    enter a keep-out zone. slide (--rom-frac): a side cut short by a limit gives what it
    lost to the other side, so the stroke stays 2 x amp where the range allows.
    side 'pos' / 'neg': only that side (+amp and back, or -amp and back)."""
    lo_lim = model.lower[j] + LIMIT_MARGIN_DEG * DEG
    hi_lim = model.upper[j] - LIMIT_MARGIN_DEG * DEG
    hi, lo = base[j] + amp, base[j] - amp
    if slide:
        hi, lo = hi + max(0.0, lo_lim - lo), lo - max(0.0, hi - hi_lim)
    out = []
    sides = [s for s, keep in ((min(hi, hi_lim), side != 'neg'), (max(lo, lo_lim), side != 'pos')) if keep]
    for t in sides:
        q = base.copy()
        q[j] = t
        if not clear_of_keep_out(keep_out, q, margin=0.0):
            # shorten the side to the keep-out edge (less 1 deg) instead of dropping it
            near, far = base[j], t
            for _ in range(30):
                mid = 0.5 * (near + far)
                q[j] = mid
                near, far = (mid, far) if clear_of_keep_out(keep_out, q, margin=0.0) else (near, mid)
            t = near - np.sign(t - base[j]) * DEG if abs(near - base[j]) > DEG else base[j]
            q[j] = t
        if abs(t - base[j]) > 0.2 * DEG and clear_of_keep_out(keep_out, q, margin=0.0):
            out.append(q)
    if out:
        out.append(base.copy())
    return out


def test_joint(client, model, keep_out, j, amp, speed, slide=False, track_trip=TRACK_TRIP_DEG,
               others_trip=OTHERS_TRIP_DEG, keep_going=False, side='both', trip_clamp=None):
    """Jog joint j; returns (passed, metrics dict, trip reason or None).
    keep_going: a trip is only noted (metrics['notes'], first time each) and the jog goes
    on; it stops only past SAFETY_DEG (tracking or another joint) or the speed trip."""
    base = client.state().q.copy()
    targets = jog_targets(model, keep_out, base, j, amp, slide, side)
    if not targets:
        return None, {}, 'no room to move from this pose (limits / keep-out)'
    vel_trip = 2.0 * speed + VEL_MARGIN
    others = np.arange(len(base)) != j
    trace = Trace()
    trip = {}
    notes = {}

    def note(kind, text):
        if kind not in notes:
            notes[kind] = 't+%.1f s: %s' % (s_t(), text)

    t0 = client.state().t
    s_t = lambda: client.state().t - t0
    hist = []       # (t, q) for the last SPEED_WINDOW_S
    reading = {}    # joint -> peak |qd| reading over a limit that the position did not show

    def pos_speed(s):
        """|dq/dt| per joint from the measured position over SPEED_WINDOW_S (0 until filled)."""
        hist.append((s.t, s.q.copy()))
        while len(hist) > 2 and hist[1][0] <= s.t - SPEED_WINDOW_S:
            hist.pop(0)
        t_old, q_old = hist[0]
        if s.t - t_old < SPEED_WINDOW_S:
            return np.zeros_like(s.q)
        return np.abs(s.q - q_old) / (s.t - t_old)

    def too_fast(s, v, i, limit):
        """Position speed of joint i over limit; a speed reading over it alone is noted."""
        if v[i] > limit:
            return True
        r = abs(s.qd[i])
        if r > limit:
            reading[i] = max(reading.get(i, 0.0), r)
        elif i in reading:
            note('spike%d' % (i + 1), 'J%d speed reading %.2f rad/s, position under %.2f (clunk, not a stop)'
                 % (i + 1, reading.pop(i), limit))
        return False

    def stop(s):
        if trip:            # the first reason stands
            return True
        v = pos_speed(s)
        if keep_going:
            cmd = trace.q_cmd[-1]
            err = abs(s.q[j] - cmd[j])
            dev = np.abs(s.q - base)[others]
            k = int(np.flatnonzero(others)[dev.argmax()]) if dev.size else j
            if err > track_trip * DEG:
                note('track', 'J%d %.2f deg behind' % (j + 1, err / DEG))
            if dev.size and dev.max() > others_trip * DEG:
                note('J%d' % (k + 1), 'J%d moved %.2f deg' % (k + 1, dev.max() / DEG))
            fast = [i for i in np.flatnonzero(others) if abs(s.qd[i]) > 0.25]
            for i in fast:
                note('qd%d' % (i + 1), 'J%d at %.2f rad/s while held' % (i + 1, abs(s.qd[i])))
            if err > SAFETY_DEG * DEG:
                trip['why'] = 'SAFETY: tracking error %.2f deg (stop %.0f)' % (err / DEG, SAFETY_DEG)
            elif dev.size and dev.max() > SAFETY_DEG * DEG:
                trip['why'] = 'SAFETY: J%d moved %.2f deg (stop %.0f)' % (k + 1, dev.max() / DEG, SAFETY_DEG)
            elif too_fast(s, v, j, vel_trip):
                trip['why'] = 'SAFETY: J%d at %.2f rad/s (stop %.2f)' % (j + 1, v[j], vel_trip)
            else:
                held = [i for i in np.flatnonzero(others) if too_fast(s, v, i, HELD_SAFETY_RAD_S)]
                if held:
                    i = int(held[0])
                    trip['why'] = 'SAFETY: held J%d at %.2f rad/s (stop %.1f)' % (i + 1, v[i], HELD_SAFETY_RAD_S)
            return bool(trip)
        cmd = trace.q_cmd[-1]
        err = abs(s.q[j] - cmd[j])
        dev = np.abs(s.q - base)[others]
        if err > track_trip * DEG:
            trip['why'] = 'tracking error %.2f deg (trip %.1f)' % (err / DEG, track_trip)
        elif dev.size and dev.max() > others_trip * DEG:
            k = int(np.flatnonzero(others)[dev.argmax()])
            trip['why'] = 'J%d moved %.2f deg while only J%d was jogged (trip %.1f)' % (
                k + 1, dev.max() / DEG, j + 1, others_trip)
        else:
            fast = [i for i in range(len(s.qd)) if too_fast(s, v, i, vel_trip)]
            if fast:
                k = int(fast[0])
                trip['why'] = 'J%d at %.2f rad/s (trip %.2f)' % (k + 1, v[k], vel_trip)
        return bool(trip)

    start = None    # each leg carries on from the last leg's goal, not the measured angle
    for q in targets:
        move_to(client, q, max_speed=speed, settle=0.3, trace=trace, stop=stop, q_start=start)
        start = q
        if trip:
            break
    if trip:
        # hold where it tripped with the RT clamps (trip_clamp), not the procedure ones: a
        # loaded joint that tripped on its clamp would otherwise keep falling (2026-12-01:
        # J1 with 5 lb at the 12 Nm procedure clamp fell from 61 to 40 deg after its trip)
        hold_and_average(client, 0.5, q_hold=client.state().q, torque_clamp=trip_clamp)
    a = trace.arrays()
    m = {}
    if len(a['t']):
        dev = np.abs(a['q'] - base)
        dev[:, j] = 0.0
        k = int(dev.max(axis=0).argmax())
        m = {
            'others_joint': k + 1,
            'others_peak_qd': float(np.abs(a['qd'][:, others]).max()) if others.any() else 0.0,
            'notes': list(notes.values()),
            'track_max_deg': float(np.abs(a['q'][:, j] - a['q_cmd'][:, j]).max() / DEG),
            'others_max_deg': float(np.abs(a['q'] - base)[:, others].max() / DEG) if others.any() else 0.0,
            'peak_qd_rad_s': float(np.abs(a['qd'][:, j]).max()),
            'peak_tau_nm': float(np.abs(a['tau'][:, j]).max()),
            'stroke_deg': float((a['q'][:, j].max() - a['q'][:, j].min()) / DEG),
        }
    return not trip, m, trip.get('why')


def test_gripper(client, args, name, amp, speed):
    """J8: the gripper drive, through its own controller (hw/gripper_jog.py) while the
    arm holds. (None, {}, why) when it cannot run (the sim, no controller)."""
    if args.sim:
        return None, {}, 'the sim has no gripper'
    from ..hw.gripper_jog import GripperJog, jog
    g = GripperJog(name)
    try:
        why = g.ready()
        if why:
            return None, {}, why
        q_hold = client.state().q.copy()
        return hold_while(client, q_hold, lambda: jog(g, amp, speed, TRACK_TRIP_DEG * DEG,
                                                      2.0 * speed + VEL_MARGIN))
    finally:
        g.close()


def cli_run(args, arm, model, client, recorder=None) -> int:
    # ends holding where it is: no automatic rest move (after a trip it would drive the
    # faulty joint; after a pass the arm is back where it started anyway)
    args.no_rest = True
    gripper = (arm.raw.get('gripper') or {}).get('name')
    names = list(arm.names) + ([gripper] if gripper else [])    # the gripper is J8
    try:
        joints = parse_joints(names, args.paths)
    except ValueError as e:
        print('joint-test: %s' % e)
        return 2
    frac = getattr(args, 'rom_frac', None)
    amp = (args.amp_deg if args.amp_deg is not None else AMP_DEG) * DEG
    amps = [amp] * len(names)
    if frac:    # stroke = frac x the soft-limit range (the gripper keeps --amp-deg)
        for j in range(arm.n):
            amps[j] = 0.5 * frac * (model.upper[j] - model.lower[j])
    speed = args.speed or SPEED
    trip_deg = getattr(args, 'trip_deg', None)
    keep_going = bool(getattr(args, 'keep_going', False))
    side = getattr(args, 'side', None) or 'both'
    track_trip, others_trip = (trip_deg, trip_deg) if trip_deg else (TRACK_TRIP_DEG, OTHERS_TRIP_DEG)
    print('joint-test: %s, %s at %.2f rad/s peak; trips: tracking %.1f deg, other joints %.1f deg, '
          'speed %.2f rad/s' % (', '.join('J%d %s' % (j + 1, names[j]) for j in joints),
                                ('%.0f%% of each range (%s deg strokes)' % (100 * frac, ', '.join(
                                    'J%d %.0f' % (j + 1, 2 * amps[j] / DEG) for j in joints)))
                                if frac else '+-%.1f deg' % (amp / DEG), speed,
                                track_trip, others_trip, 2 * speed + VEL_MARGIN))
    if side != 'both':
        print('joint-test: %s side only (out from the pose and back)' % ('positive' if side == 'pos' else 'negative'))
    hold_and_average(client, 1.0)   # take over the hold first (the controller's start-up blend)
    rows = []
    for j in joints:
        if not args.yes:
            q_hold = client.state().q.copy()
            ans = hold_while(client, q_hold, lambda: input(
                'J%d %s: Enter to jog, s to skip, q to stop: ' % (j + 1, names[j]))).strip().lower()
            if ans == 'q':
                break
            if ans == 's':
                rows.append((j, None, {}, 'skipped'))
                continue
        if j >= arm.n:
            ok, m, why = test_gripper(client, args, names[j], amps[j], speed)
            if ok is None:
                print('J%d %-15s skipped (%s)' % (j + 1, names[j], why))
                rows.append((j, None, {}, why))
                continue
        else:
            # the verdict is printed when the jog is over: say which joint is moving now
            print('J%d %-15s jogging...' % (j + 1, names[j]), end='\r', flush=True)
            ok, m, why = test_joint(client, model, arm.keep_out, j, amps[j], speed, slide=bool(frac),
                                    track_trip=track_trip, others_trip=others_trip, keep_going=keep_going,
                                    side=side,
                                    trip_clamp=np.array([jt.rt_max_torque_nm for jt in arm.joints], float))
            if ok is None:   # it never moved: not a pass
                print('J%d %-15s NOT TESTED (%s)' % (j + 1, names[j], why))
                rows.append((j, None, {}, why))
                continue
        rows.append((j, ok, m, why))
        line = 'J%d %-15s %s' % (j + 1, names[j], ('NOTED' if m.get('notes') else 'PASS') if ok else 'TRIP')
        if m:
            line += '  track %.2f deg, others %.2f deg (J%d, peak %.2f rad/s), stroke %.1f deg, peak %.2f rad/s, ' \
                    '%.2f Nm' % (m['track_max_deg'], m['others_max_deg'], m.get('others_joint', 0),
                                 m.get('others_peak_qd', 0.0), m['stroke_deg'], m['peak_qd_rad_s'], m['peak_tau_nm'])
        if why:
            line += '  (%s)' % why
        print(line)
        for n in m.get('notes', []):
            print('    note %s' % n)
        if not ok:
            print('joint-test stopped: holding where the arm is. Fix J%d before running anything else.' % (j + 1))
            break
    tested = [r for r in rows if r[1] is not None]
    passed = bool(tested) and all(r[1] for r in tested) and len(rows) == len(joints)
    noted = [r for r in tested if r[2].get('notes')]
    untested = [r[0] for r in rows if r[1] is None]
    print('joint-test %s (%d tested, %d not tested%s%s)' % (
        'PASS' if passed else 'NOT PASSED', len(tested), len(rows) - len(tested),
        ': ' + ' '.join('J%d' % (j + 1) for j in untested) if untested else '',
        ', %d with notes' % len(noted) if noted else ''))
    if passed and untested:
        print('  the PASS covers the tested joints only')
    return 0 if passed else 1
